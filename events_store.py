"""raw_events.parquet: which matches to (re)fetch and how fetched events are
merged into the stored file. Pure pandas / pyarrow, no network, so the rules
are tested on small frames (tests/test_events_store.py).

REFETCH. Wyscout revises a match's events for days after it is played
(late tags, corrected xG, added events). Until 2026-12 the file was
append-only: a match fetched the morning after kept that first version for
ever. `refetch_match_ids` lists the stored matches played in the last
`REFETCH_DAYS` days; process_data.py fetches them again with the new ones.

MERGE. `merge_events` replaces a match's stored rows by the fetched ones
BY matchId (a match that was not fetched again, whose fetch failed, or
whose fetched events equal the stored ones keeps its stored rows; nothing
new or changed = no write), and casts SAFELY: until 2026-12 both tables were
cast with safe=False, which turns a value the stored type cannot hold into
another value without a word (3.7 -> 3, a large id wrapped round). A column
whose fetched values do not fit the stored type now stops the run and names
the column; the stored file is left as it was.
"""
import os

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

REFETCH_DAYS = int(os.environ.get('ACP_EVENTS_REFETCH_DAYS', 14))


def refetch_match_ids(played_matches, stored_ids, days=None, today=None):
    """matchIds of ``played_matches`` (matchId, dateutc) that are already
    stored and were played within the last ``days`` days. 0 days = none."""
    days = REFETCH_DAYS if days is None else int(days)
    if days <= 0 or played_matches is None or len(played_matches) == 0:
        return []
    today = pd.Timestamp.now(tz='UTC') if today is None else pd.Timestamp(today)
    today = today.tz_localize('UTC') if today.tzinfo is None else today.tz_convert('UTC')
    when = pd.to_datetime(played_matches['dateutc'], errors='coerce', utc=True)
    recent = played_matches.loc[(when >= today - pd.Timedelta(days=days)) & (when <= today), 'matchId']
    stored = set(stored_ids)
    return [m for m in recent.dropna().unique() if m in stored]


class EventsSchemaError(RuntimeError):
    """A fetched column does not fit the stored column's type."""


def _unified(stored, new):
    """Both tables with the same columns, in the stored order (new-only
    columns last, as nulls in the stored table), and the target schema."""
    fields = {f.name: f for f in stored.schema}
    for f in new.schema:
        # a stored column that is all-null has type 'null': take the new type
        if f.name not in fields or pa.types.is_null(fields[f.name].type):
            fields[f.name] = f
    target = pa.schema(list(fields.values()))
    for f in target:
        if f.name not in stored.schema.names:
            stored = stored.append_column(f, pa.nulls(stored.num_rows, type=f.type))
        if f.name not in new.schema.names:
            new = new.append_column(f, pa.nulls(new.num_rows, type=f.type))
    return stored.select(target.names), new.select(target.names), target


def _cast_safely(table, target, what):
    cols = []
    for f in target:
        col = table.column(f.name)
        if col.type != f.type:
            try:
                col = col.cast(f.type, safe=True)
            except (pa.ArrowInvalid, pa.ArrowNotImplementedError) as e:
                raise EventsSchemaError(
                    f"events column '{f.name}': the {what} values ({col.type}) do not fit the stored type "
                    f"({f.type}): {e}. raw_events.parquet was left unchanged.") from e
        cols.append(col)
    return pa.table(cols, schema=target)


# Not part of "did Wyscout change this match": columns the pipeline derives
# (the fetch stamp differs on every fetch; the dribble flags and the season
# ids are functions of the other columns and of the match list).
COMPARE_IGNORE = ('matchTimestamp', 'is_dribble_attempt', 'is_custom_dribble_success',
                  'seasonId', 'competitionId')


def _same_rows(a, b):
    """True when two tables of one match hold the same events (row order
    and COMPARE_IGNORE aside). Compared through pandas, where a missing
    value equals a missing value."""
    if a.num_rows != b.num_rows:
        return False
    keep = [c for c in a.schema.names if c not in COMPARE_IGNORE]
    a, b = a.select(keep), b.select(keep)
    keys = [k for k in ('id', 'minute', 'second') if k in a.schema.names]
    da = a.sort_by([(k, 'ascending') for k in keys]).to_pandas().reset_index(drop=True)
    db = b.sort_by([(k, 'ascending') for k in keys]).to_pandas().reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(da, db, check_exact=True)
        return True
    except AssertionError:
        return False


def merge_events(stored_path, new_path, out_path=None):
    """Write stored + new events to ``out_path`` (default: over the stored
    file), the new rows REPLACING the stored rows of the same matchId.

    A fetched match whose events equal the stored ones is left where it is,
    and when nothing is new or changed NO file is written: the stored file's
    bytes (and its hash, which the engine rebuild's skip check reads) change
    only when its content does. Fetched matches are appended in matchId
    order. Written to a temporary file first and moved into place, so a
    failure never leaves a half-written events file. Returns a dict of
    counts, 'replaced_ids' (matches whose stored rows were replaced) and
    'written'."""
    out_path = out_path or stored_path
    stored_schema = pq.read_schema(stored_path)
    total = pq.ParquetFile(stored_path).metadata.num_rows
    new = pq.read_table(new_path)
    id_type = stored_schema.field('matchId').type
    try:
        fetched_ids = pc.unique(new.column('matchId')).drop_null().cast(id_type, safe=True)
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError) as e:
        raise EventsSchemaError(f"events column 'matchId': the fetched values do not fit the stored type "
                                f"({id_type}): {e}. raw_events.parquet was left unchanged.") from e
    id_list = fetched_ids.to_pylist()

    # the stored rows of the fetched matches only (a few thousand rows)
    old = pq.read_table(stored_path, filters=[('matchId', 'in', id_list)]) if id_list else None
    old_u, new_u, target = _unified(old if old is not None else stored_schema.empty_table(), new)
    new_u = _cast_safely(new_u, target, 'fetched')
    old_u = _cast_safely(old_u, target, 'stored')

    stored_ids = set(pc.unique(old_u.column('matchId')).to_pylist())
    replaced, unchanged = [], []
    for mid in sorted(stored_ids):
        a = old_u.filter(pc.equal(old_u.column('matchId'), mid))
        b = new_u.filter(pc.equal(new_u.column('matchId'), mid))
        (unchanged if _same_rows(a, b) else replaced).append(mid)
    if unchanged:
        keep = pc.invert(pc.is_in(new_u.column('matchId'), value_set=pa.array(unchanged, type=id_type)))
        new_u = new_u.filter(pc.fill_null(keep, True))
    new_u = new_u.sort_by([('matchId', 'ascending')])
    added = [m for m in id_list if m not in stored_ids]
    info = {'stored_rows': total, 'replaced_matches': len(replaced), 'unchanged_matches': len(unchanged),
            'new_matches': len(added), 'new_rows': new_u.num_rows, 'replaced_ids': replaced,
            'replaced_rows': 0, 'rows': total, 'written': False}
    if new_u.num_rows == 0:
        return info

    # every stored row except the replaced matches', read once
    if replaced:
        stored = pq.read_table(stored_path, filters=[('matchId', 'not in', replaced)])
        gone = sum(old_u.filter(pc.equal(old_u.column('matchId'), m)).num_rows for m in replaced)
        if stored.num_rows + gone != total:      # rows with no matchId are not returned by the filter
            raise RuntimeError(f"events merge: {total - stored.num_rows - gone} stored rows have no matchId; "
                               f"raw_events.parquet was left unchanged.")
        info['replaced_rows'] = gone
    else:
        stored = pq.read_table(stored_path)
    stored, new_u, target = _unified(stored, new_u)
    stored = _cast_safely(stored, target, 'stored')
    new_u = _cast_safely(new_u, target, 'fetched')
    merged = pa.concat_tables([stored, new_u])
    del stored, new_u
    info['rows'] = merged.num_rows
    tmp = out_path + '.merging'
    pq.write_table(merged, tmp, compression='zstd')
    os.replace(tmp, out_path)
    info['written'] = True
    return info


REVISION_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'events_revision.json')


def note_revision(season_ids, path=REVISION_FILE, token=None):
    """Record that stored events of these seasons were REPLACED by a
    refetch. The app's season caches that are stamped with counts only
    (cumulative team stats, expanded team stats) add `revision(season)` to
    their stamp, so a corrected xG reaches them even when no row count
    moved."""
    import json
    seasons = sorted({str(int(s)) for s in season_ids if pd.notna(s)})
    if not seasons:
        return {}
    data = read_revisions(path)
    token = token or pd.Timestamp.now(tz='UTC').strftime('%Y-%m-%dT%H:%M:%SZ')
    for s in seasons:
        data[s] = token
    with open(path, 'w') as f:
        json.dump(data, f, indent=1, sort_keys=True)
    return data


def read_revisions(path=REVISION_FILE):
    import json
    try:
        with open(path) as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def revision(season_id, path=REVISION_FILE):
    """The season's revision token, or None when its events were never replaced."""
    try:
        return read_revisions(path).get(str(int(season_id)))
    except (TypeError, ValueError):
        return None
