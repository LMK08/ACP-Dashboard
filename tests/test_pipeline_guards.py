"""The refresh pipeline's own alarms: a refused Wyscout login is an error
(never 'no new matches'), the age of the newest played match is reported,
and an events file that lost matches is not deployed."""
import os
import sys

import pandas as pd
import pytest
import requests

DASHBOARD_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, DASHBOARD_DIR)
sys.path.insert(0, os.path.join(DASHBOARD_DIR, 'scripts'))

import events_guard  # noqa: E402


@pytest.fixture
def process_data(monkeypatch):
    """process_data, where python-dotenv may be missing (only the nightly job
    installs it; the deploy check does not), with pandas' chained-assignment
    setting put back afterwards (the import switches it off process-wide)."""
    import types
    try:
        import dotenv  # noqa: F401
    except ModuleNotFoundError:
        monkeypatch.setitem(sys.modules, 'dotenv',
                            types.SimpleNamespace(load_dotenv=lambda *a, **k: False))
    _chained = pd.get_option('mode.chained_assignment')
    import process_data as module
    yield module
    pd.set_option('mode.chained_assignment', _chained)


class _Resp:
    def __init__(self, status, body=None):
        self.status_code, self._body, self.text = status, body, ''

    def json(self):
        if self._body is None:
            raise ValueError('no json')
        return self._body

    def raise_for_status(self):
        raise requests.HTTPError(f'{self.status_code}', response=self)


@pytest.mark.parametrize('resp', [_Resp(401), _Resp(403),
                                  _Resp(400, {'error': {'code': 403}})])
def test_refused_login_raises(process_data, monkeypatch, resp):
    monkeypatch.setattr(process_data.requests, 'get', lambda *a, **k: resp)
    with pytest.raises(process_data.WyscoutAuthError):
        process_data.fetch_match_schedule('u', 'p', 43324, 1)


@pytest.mark.parametrize('resp', [_Resp(500), _Resp(400, {'error': {'code': 404}})])
def test_other_failures_still_return_empty(process_data, monkeypatch, resp):
    monkeypatch.setattr(process_data.requests, 'get', lambda *a, **k: resp)
    assert process_data.fetch_match_schedule('u', 'p', 43324, 1).empty


def test_network_error_returns_empty(process_data, monkeypatch):
    def boom(*a, **k):
        raise requests.ConnectionError('down')
    monkeypatch.setattr(process_data.requests, 'get', boom)
    assert process_data.fetch_match_schedule('u', 'p', 43324, 1).empty


def test_stale_days_counts_played_matches_of_active_current_seasons(process_data):
    comps = {1: {'name': 'A', 'current_season': 10, 'active': True},
             2: {'name': 'B', 'current_season': 20, 'active': False},
             3: {'name': 'C', 'current_season': 30}}
    m = pd.DataFrame({
        'seasonId': [10, 10, 10, 9, 20],
        'status': ['Played', 'Played', 'Fixture', 'Played', 'Played'],
        'dateutc': ['2026-12-01', '2026-12-08', '2026-12-17', '2026-12-16', '2026-12-16'],
    })
    assert process_data.stale_days(m, comps, today='2026-12-18') == {'A': 10, 'C': None}
    m['dateutc'] = pd.to_datetime(m['dateutc']).dt.tz_localize('UTC')
    assert process_data.stale_days(m, comps, today='2026-12-18') == {'A': 10, 'C': None}


def test_events_guard_blocks_a_lost_match_and_a_large_row_loss():
    before = {'matches': 3000, 'rows': 4_800_000}
    assert events_guard.problems(before, {'matches': 3009, 'rows': 4_815_000}) == []
    assert events_guard.problems(before, {'matches': 3000, 'rows': 4_790_000}) == []
    assert events_guard.problems(before, {'matches': 2999, 'rows': 4_800_000})
    assert events_guard.problems(before, {'matches': 3000, 'rows': 4_000_000})


def test_events_guard_measures_a_file(tmp_path):
    f = tmp_path / 'ev.parquet'
    pd.DataFrame({'matchId': [1, 1, 2, 3], 'x': [0, 1, 2, 3]}).to_parquet(f)
    assert events_guard.measure(str(f)) == {'matches': 3, 'rows': 4}
