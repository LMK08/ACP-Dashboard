"""events_store: the refetch window and the replace-by-match, safe-cast merge."""
import os
import sys

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import events_store as es  # noqa: E402


def _write(path, df):
    df.to_parquet(path, index=False)
    return str(path)


def _events(match_id, n, xg=0.1, extra=None):
    d = {'matchId': [match_id] * n, 'id': list(range(match_id * 1000, match_id * 1000 + n)),
         'shot.xg': [xg] * n, 'type.primary': ['pass'] * n}
    d.update(extra or {})
    return pd.DataFrame(d)


def test_refetch_lists_only_stored_matches_inside_the_window():
    played = pd.DataFrame({'matchId': [1, 2, 3, 4, 5],
                           'dateutc': ['2026-12-01 15:00:00', '2026-12-10 15:00:00', '2026-12-13 15:00:00',
                                       '2026-12-20 15:00:00', None]})
    today = pd.Timestamp('2026-12-18 05:00:00')
    assert es.refetch_match_ids(played, {1, 2, 3, 4, 5}, days=14, today=today) == [2, 3]   # 1 too old, 4 ahead
    assert es.refetch_match_ids(played, {1, 3}, days=14, today=today) == [3]                # 2 is not stored: new
    assert es.refetch_match_ids(played, {1, 2, 3}, days=0, today=today) == []
    assert es.refetch_match_ids(played.iloc[:0], {1}, days=14, today=today) == []
    # a timezone-aware "today" works too
    assert es.refetch_match_ids(played, {2}, days=14, today=pd.Timestamp('2026-12-18', tz='UTC')) == [2]


def test_merge_replaces_a_refetched_match_and_keeps_the_others(tmp_path):
    stored = _write(tmp_path / 's.parquet', pd.concat([_events(1, 5), _events(2, 4), _events(3, 3)]))
    new = _write(tmp_path / 'n.parquet', pd.concat([_events(2, 6, xg=0.9), _events(4, 2)]))   # 2 revised, 4 new
    info = es.merge_events(stored, new)
    out = pd.read_parquet(stored)
    assert out.groupby('matchId').size().to_dict() == {1: 5, 2: 6, 3: 3, 4: 2}
    assert list(out['matchId'].drop_duplicates()) == [1, 3, 2, 4]          # fetched matches last, by id
    assert (out.loc[out['matchId'] == 2, 'shot.xg'] == 0.9).all()          # the fetched version won
    assert (out.loc[out['matchId'] == 1, 'shot.xg'] == 0.1).all()
    assert out['id'].is_unique
    assert (info['stored_rows'], info['replaced_matches'], info['replaced_rows'], info['new_matches'],
            info['unchanged_matches'], info['rows'], info['replaced_ids'], info['written']) \
        == (12, 1, 4, 1, 0, 16, [2], True)
    assert not os.path.exists(stored + '.merging')


def test_merge_handles_columns_only_one_side_has(tmp_path):
    stored = _write(tmp_path / 's.parquet', _events(1, 2, extra={'old.only': ['a', 'b']}))
    new = _write(tmp_path / 'n.parquet', _events(2, 2, extra={'new.only': [1.5, 2.5]}))
    es.merge_events(stored, new)
    out = pd.read_parquet(stored).sort_values('id')
    assert list(out['old.only'].iloc[:2]) == ['a', 'b'] and out['old.only'].iloc[2:].isna().all()
    assert out['new.only'].iloc[:2].isna().all() and list(out['new.only'].iloc[2:]) == [1.5, 2.5]


def test_an_all_null_stored_column_takes_the_fetched_type(tmp_path):
    s = pa.table({'matchId': pa.array([1, 1]), 'note': pa.nulls(2)})
    pq.write_table(s, str(tmp_path / 's.parquet'))
    new = _write(tmp_path / 'n.parquet', pd.DataFrame({'matchId': [2], 'note': ['x']}))
    es.merge_events(str(tmp_path / 's.parquet'), new)
    out = pd.read_parquet(tmp_path / 's.parquet')
    assert list(out['note'].fillna('')) == ['', '', 'x']


def test_safe_widening_is_allowed_and_a_lossy_cast_stops_the_merge(tmp_path):
    stored = _write(tmp_path / 's.parquet', pd.DataFrame({'matchId': [1], 'minute': [10.0]}))
    ok = _write(tmp_path / 'ok.parquet', pd.DataFrame({'matchId': [2], 'minute': [7]}))       # int -> float: exact
    es.merge_events(stored, ok)
    assert list(pd.read_parquet(stored)['minute']) == [10.0, 7.0]

    stored_int = _write(tmp_path / 'si.parquet', pd.DataFrame({'matchId': [1], 'minute': [10]}))
    before = open(stored_int, 'rb').read()
    lossy = _write(tmp_path / 'bad.parquet', pd.DataFrame({'matchId': [2], 'minute': [3.7]}))  # would become 3
    with pytest.raises(es.EventsSchemaError, match="minute"):
        es.merge_events(stored_int, lossy)
    assert open(stored_int, 'rb').read() == before                         # the stored file is untouched
    text = _write(tmp_path / 'txt.parquet', pd.DataFrame({'matchId': [2], 'minute': ['abc']}))
    with pytest.raises(es.EventsSchemaError, match="minute"):
        es.merge_events(stored_int, text)
    assert open(stored_int, 'rb').read() == before


def test_merge_to_another_path_leaves_the_stored_file(tmp_path):
    stored = _write(tmp_path / 's.parquet', _events(1, 3))
    new = _write(tmp_path / 'n.parquet', _events(1, 2))
    out = str(tmp_path / 'o.parquet')
    es.merge_events(stored, new, out)
    assert len(pd.read_parquet(stored)) == 3 and len(pd.read_parquet(out)) == 2


def test_an_unchanged_refetch_writes_nothing(tmp_path):
    stored = _write(tmp_path / 's.parquet', pd.concat([_events(1, 5), _events(2, 4, extra={'tags': [['a', 'b']] * 4,
                                                                                         'gap': [None, 1.5, None, 2.0]})]))
    before = open(stored, 'rb').read()
    same = pd.concat([_events(2, 4, extra={'tags': [['a', 'b']] * 4, 'gap': [None, 1.5, None, 2.0]})]).iloc[::-1]
    info = es.merge_events(stored, _write(tmp_path / 'n.parquet', same))          # same events, other row order
    assert info['written'] is False and info['unchanged_matches'] == 1 and info['replaced_ids'] == []
    assert open(stored, 'rb').read() == before
    # one changed value in a list column is a revision
    changed = _events(2, 4, extra={'tags': [['a', 'b']] * 3 + [['a', 'c']], 'gap': [None, 1.5, None, 2.0]})
    info = es.merge_events(stored, _write(tmp_path / 'n2.parquet', changed))
    assert info['written'] is True and info['replaced_ids'] == [2]
    out = pd.read_parquet(stored)
    assert len(out) == 9 and list(out.loc[out['id'] == 2003, 'tags'].iloc[0]) == ['a', 'c']


def test_unchanged_and_new_together_keep_the_stored_match_in_place(tmp_path):
    stored = _write(tmp_path / 's.parquet', pd.concat([_events(1, 2), _events(2, 2), _events(3, 2)]))
    new = _write(tmp_path / 'n.parquet', pd.concat([_events(9, 1), _events(2, 2), _events(5, 1)]))
    info = es.merge_events(stored, new)
    out = pd.read_parquet(stored)
    assert list(out['matchId'].drop_duplicates()) == [1, 2, 3, 5, 9]
    assert info['new_matches'] == 2 and info['unchanged_matches'] == 1 and info['replaced_rows'] == 0
    # the same fetch again changes nothing more
    b = open(stored, 'rb').read()
    assert es.merge_events(stored, new)['written'] is False and open(stored, 'rb').read() == b


def test_revision_tokens(tmp_path):
    f = str(tmp_path / 'rev.json')
    assert es.revision(192831, f) is None
    es.note_revision([192831, 192831.0, float('nan')], f, token='t1')
    es.note_revision([191782], f, token='t2')
    assert es.revision(192831, f) == 't1' and es.revision('191782', f) == 't2' and es.revision(1, f) is None
    assert es.note_revision([], f) == {} and es.revision(None, f) is None


def test_a_new_fetch_stamp_alone_is_not_a_revision(tmp_path):
    old = _events(2, 3, extra={'matchTimestamp': pd.Timestamp('2026-11-09'), 'is_dribble_attempt': [None, True, None]})
    new = _events(2, 3, extra={'matchTimestamp': pd.Timestamp('2026-12-18'), 'is_dribble_attempt': [False, True, False]})
    stored = _write(tmp_path / 's.parquet', old)
    assert es.merge_events(stored, _write(tmp_path / 'n.parquet', new))['written'] is False
    new['shot.xg'] = [0.1, 0.1, 0.35]                                       # a corrected xG is
    assert es.merge_events(stored, _write(tmp_path / 'n2.parquet', new))['replaced_ids'] == [2]
