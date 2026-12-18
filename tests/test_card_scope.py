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
    })


def test_all_seasons_projection_and_age_come_from_the_latest_football_year():
    e = card_scope.card_row(_engine(), 1, None)['e']
    assert e['projection'] == 52.0     # the 2024/25 row, not the larger id
    assert e['age'] == 25.0
    assert e['career_asof'] == 55.0


def test_stale_fallback_is_the_latest_football_year():
    out = card_scope.card_row(_engine(), 1, [999999])   # a scope he has no row in
    assert out['stale']
    assert out['escope']['seasonId'].tolist() == [L3_2425]


def test_a_season_without_a_known_year_is_never_the_latest():
    eng = _engine()
    extra = eng.iloc[[0]].assign(seasonId=999001, projection=10.0, age=40.0)
    e = card_scope.card_row(pd.concat([eng, extra], ignore_index=True), 1, None)['e']
    assert e['projection'] == 52.0 and e['age'] == 25.0
