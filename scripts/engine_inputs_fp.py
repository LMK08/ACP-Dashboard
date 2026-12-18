"""Fingerprint of everything the engine rebuild reads that the daily data
refresh can change: the HF Space's raw_events.parquet (LFS sha256 — no
download) plus the committed per-match minutes, lineups, schedule and
transfer records (the engine value's join/leave windows).

    python scripts/engine_inputs_fp.py            # print the fingerprint
    python scripts/engine_inputs_fp.py --changed  # 'true'/'false' vs the
                                                  # stored models/ratings/engine_inputs.sha

Since 2026-12 it also covers the CODE the rebuild runs: every tracked
.py under models/, config.yaml and league_config.py (`code=`), and the
commit of the GPA-Model-Engine repo (`gpa=`, from $GPA_SHA or the checkout
beside the workspace). Before, a changed builder or a new GPA commit left
the engine as it was until the next match was played.

engine_rebuild.yml skips a scheduled rebuild when nothing changed (the
2026-10 refreshes logged "No new events fetched" five runs in a row and
each still ran a 30-60 min rebuild). Run from the Dashboard dir.
"""
import hashlib
import os
import sys

STORED = os.path.join('models', 'ratings', 'engine_inputs.sha')
FILES = ['match_player_minutes.parquet', 'match_lineups.pkl', 'matches_summary.parquet',
         'models/value/transfers.parquet']


def _content_hash(f):
    """Hash of the CONTENT that matters, not the file bytes: the refresh
    rewrites these files every run (parquet metadata, pickle ordering), so a
    byte hash changed daily and triggered a full rebuild with no new data
    (first live test, 2026-10-21)."""
    import pandas as pd
    if not os.path.exists(f):
        return 'missing'
    if f == 'matches_summary.parquet':
        d = pd.read_parquet(f, columns=['matchId', 'status', 'score'])
        d = d[d['status'] == 'Played'].astype(str).sort_values(['matchId']).to_csv(index=False)
    elif f == 'match_player_minutes.parquet':
        d = pd.read_parquet(f).astype(str).sort_values(['matchId', 'playerId']).to_csv(index=False)
    elif f == 'match_lineups.pkl':
        import pickle
        with open(f, 'rb') as fh:
            lu = pickle.load(fh)
        d = repr(sorted((int(k), bool(v)) for k, v in lu.items()))
    elif f == 'models/value/transfers.parquet':
        # the moves, not when or how they were fetched (fetched_at / source
        # change on every refresh)
        cols = ['playerId', 'startDate', 'fromTeamId', 'toTeamId', 'type']
        d = pd.read_parquet(f, columns=cols).astype(str).sort_values(cols).to_csv(index=False)
    else:
        return hashlib.sha256(open(f, 'rb').read()).hexdigest()
    return hashlib.sha256(d.encode()).hexdigest()


CODE_GLOBS = ['models/*.py', 'models/**/*.py', 'config.yaml', 'league_config.py']
GPA_CHECKOUT = os.path.join('..', '..', 'GPA Model Project v2')


def code_hash(root='.'):
    """One hash over the engine's code: the tracked files matching
    CODE_GLOBS, by path and content (line endings normalised)."""
    import subprocess
    out = subprocess.run(['git', 'ls-files', '--'] + CODE_GLOBS, cwd=root, capture_output=True,
                         text=True, check=True).stdout
    files = sorted(set(f for f in out.splitlines() if f))
    if not files:
        raise RuntimeError('no engine code files found (not a git checkout?)')
    h = hashlib.sha256()
    for f in files:
        with open(os.path.join(root, f), 'rb') as fh:
            h.update(f.encode() + b'\0' + hashlib.sha256(fh.read().replace(b'\r\n', b'\n')).digest())
    return h.hexdigest()


def gpa_sha():
    """Commit of the GPA engine code: $GPA_SHA (the check job reads the
    remote's HEAD) or the checkout the rebuild job made. Raises when neither
    is there: the check then fails open and rebuilds."""
    import subprocess
    sha = (os.environ.get('GPA_SHA') or '').strip()
    if sha:
        return sha
    if os.path.isdir(os.path.join(GPA_CHECKOUT, '.git')):
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=GPA_CHECKOUT, capture_output=True,
                              text=True, check=True).stdout.strip()
    raise RuntimeError('GPA commit unknown: set GPA_SHA or check the GPA repo out beside the workspace')


def fingerprint():
    from huggingface_hub import HfApi
    info = HfApi(token=os.environ.get('HF_TOKEN') or None).get_paths_info(
        'ACP-Analytics/ACP-Dashboard', ['raw_events.parquet'], repo_type='space')
    parts = [f"raw_events={info[0].lfs.sha256 if info and info[0].lfs else 'missing'}"]
    for f in FILES:
        parts.append(f"{f}={_content_hash(f)}")
    parts.append(f"code={code_hash()}")
    parts.append(f"gpa={gpa_sha()}")
    return '\n'.join(parts) + '\n'


if __name__ == '__main__':
    fp = fingerprint()
    if '--changed' in sys.argv:
        old = open(STORED).read() if os.path.exists(STORED) else ''
        print('false' if old == fp else 'true')
    elif '--write' in sys.argv:
        open(STORED, 'w').write(fp)
        print(f'wrote {STORED}')
    else:
        print(fp, end='')
