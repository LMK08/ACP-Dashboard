"""Refuse to ship an events file that lost matches.

raw_events.parquet lives only on the Space, and every data deploy replaces
the previous copy for good (single-commit force-push, then the orphaned LFS
blobs are deleted). A truncated file that still boots the app could not be
rolled back. This is the gate before that push:

    python scripts/events_guard.py snapshot   # before process_data.py
    python scripts/events_guard.py check      # before the deploy

`check` exits 1 when the file now holds FEWER matches than at `snapshot`,
or lost more than ROW_TOLERANCE of its rows (a refetch may revise a match's
events, so a small row change is normal; a lost match never is).
"""
import json
import os
import sys

import pyarrow.parquet as pq

EVENTS = 'raw_events.parquet'
SNAPSHOT = os.environ.get('EVENTS_GUARD_SNAPSHOT', '.events_guard.json')
ROW_TOLERANCE = 0.01


def measure(path=EVENTS):
    """{'matches': distinct matchIds, 'rows': events} of an events file."""
    col = pq.read_table(path, columns=['matchId']).column('matchId')
    return {'matches': int(len(col.unique())), 'rows': int(len(col))}


def problems(before, after, row_tolerance=ROW_TOLERANCE):
    """Reasons `after` must not replace `before` (empty list = fine)."""
    out = []
    if after['matches'] < before['matches']:
        out.append(f"matches fell from {before['matches']:,} to {after['matches']:,}")
    if after['rows'] < before['rows'] * (1 - row_tolerance):
        out.append(f"events fell from {before['rows']:,} to {after['rows']:,} "
                   f"(more than {row_tolerance:.0%})")
    return out


def main(argv):
    mode = argv[1] if len(argv) > 1 else ''
    if mode == 'snapshot':
        m = measure()
        with open(SNAPSHOT, 'w') as f:
            json.dump(m, f)
        print(f"events guard: before = {m['matches']:,} matches, {m['rows']:,} events")
        return 0
    if mode == 'check':
        with open(SNAPSHOT) as f:
            before = json.load(f)
        after = measure()
        print(f"events guard: before = {before['matches']:,} matches / {before['rows']:,} events, "
              f"after = {after['matches']:,} / {after['rows']:,}")
        bad = problems(before, after)
        for b in bad:
            print(f"::error::raw_events.parquet {b}: not deploying (the Space keeps its copy).")
        return 1 if bad else 0
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv))
