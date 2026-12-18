"""card_scope.card_row picks 'latest' by FOOTBALL YEAR, never by seasonId:
ids are not chronological across leagues (Campeonato 23/24 = 190230 is
larger than Liga 3 24/25 = 190090)."""
import os
import sys

import numpy as np
import pandas as pd

DASHBOARD_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, DASHBOARD_DIR)

from league_config import SEASON_YEAR  # noqa: E402
from models.ratings import card_scope  # noqa: E402

CAMP_2324, L3_2425 = 190230, 190090


def _engine():
    assert SEASON_YEAR[CAMP_2324] < SEASON_YEAR[L3_2425] and CAMP_2324 > L3_2425
    return pd.DataFrame({
        'playerId': [1, 1],
        'seasonId': [CAMP_2324, L3_2425],
        'mins_played': [2500.0, 900.0],
        'acp_rating': [60.0, 50.0],
        'acp_rating_career': [np.nan, np.nan],
        'projection': [41.0, 52.0],
        'projection_abs': [41.0, 52.0],
        'band_sd': [9.0, 8.0],
        'proj_delta': [0.0, 2.0],
        'seasons_ago': [1, 0],
        'age': [24.0, 25.0],
        'career_asof': [58.0, 55.0],
        'league': ['CAMP', 'L3'],
        'acp_rating_abs': [53.0, 50.0],
    })


def test_all_seasons_projection_and_age_come_from_the_latest_football_year():
    e = card_scope.card_row(_engine(), 1, None)['e']
    assert e['projection'] == 52.0     # the 2024/25 row, not the larger id
    assert e['projection_l3_equiv'] is False   # a Liga 3 row: nothing converted
    assert e['age'] == 25.0
    assert e['career_asof'] == 55.0     # latest row is Liga 3: no gap to remove


def test_stale_fallback_is_the_latest_football_year():
    out = card_scope.card_row(_engine(), 1, [999999])   # a scope he has no row in
    assert out['stale']
    assert out['escope']['seasonId'].tolist() == [L3_2425]


def test_a_season_without_a_known_year_is_never_the_latest():
    eng = _engine()
    extra = eng.iloc[[0]].assign(seasonId=999001, projection=10.0, age=40.0)
    e = card_scope.card_row(pd.concat([eng, extra], ignore_index=True), 1, None)['e']
    assert e['projection'] == 52.0 and e['age'] == 25.0


def test_all_seasons_rating_is_the_liga3_equivalent_career():
    """Each season converted first, then the career weights (minutes x
    0.5^years back): (53 x 2500 x 0.5 + 50 x 900) / (1250 + 900)."""
    e = card_scope.card_row(_engine(), 1, None)['e']
    want = (53.0 * 1250 + 50.0 * 900) / 2150
    assert abs(e['acp_rating'] - want) < 1e-9
    assert e['acp_rating_abs'] == e['acp_rating']
    assert e['rating_l3_equiv'] is True


def test_a_single_season_keeps_its_own_league_scale():
    e = card_scope.card_row(_engine(), 1, [CAMP_2324])['e']
    assert e['acp_rating'] == 60.0 and e['acp_rating_abs'] == 53.0
    assert 'rating_l3_equiv' not in e.index


def test_all_seasons_with_one_campeonato_season_is_converted_too():
    eng = _engine().iloc[[0]]
    out = card_scope.card_row(eng, 1, None)
    e = out['e']
    assert not out['career_view']
    assert e['acp_rating'] == 53.0 and e['rating_l3_equiv'] is True
    assert e['career_asof'] == 58.0 - 7.0      # his own Campeonato gap removed
    assert eng['acp_rating'].iloc[0] == 60.0   # the engine frame is not written to


def test_career_decay_equals_the_engine_constant():
    import re
    src = open(os.path.join(DASHBOARD_DIR, 'models', 'ratings', 'build_rating.py')).read()
    assert float(re.search(r'^CAREER_DECAY\s*=\s*([0-9.]+)', src, re.M).group(1)) == card_scope.CAREER_DECAY


def test_liga3_only_careers_keep_the_engine_career_rating():
    """No Campeonato season = nothing to convert: the card equals the
    engine's own career rating on the shipped table."""
    path = os.path.join(DASHBOARD_DIR, 'models', 'ratings', 'player_engine.parquet')
    if not os.path.exists(path):
        import pytest
        pytest.skip('engine table not present')
    eng = pd.read_parquet(path)
    only_l3 = eng.groupby('playerId')['league'].agg(lambda s: set(s) == {'L3'})
    multi = eng.groupby('playerId').size()
    pids = [p for p in only_l3[only_l3].index if multi[p] > 1][:40]
    assert pids
    for pid in pids:
        e = card_scope.card_row(eng, pid, None)['e']
        want = eng.loc[eng['playerId'] == pid, 'acp_rating_career'].iloc[0]
        assert abs(e['acp_rating'] - want) < 1e-6, pid
        assert e['rating_l3_equiv'] is False


def test_all_seasons_projection_is_the_liga3_equivalent():
    eng = _engine().iloc[[0]].assign(projection_abs=33.0)   # Campeonato row
    e = card_scope.card_row(eng, 1, None)['e']
    assert e['projection'] == 33.0 and e['projection_l3_equiv'] is True
    one = card_scope.card_row(eng, 1, [CAMP_2324])['e']     # a single season: own scale
    assert one['projection'] == 41.0 and 'projection_l3_equiv' not in one.index
