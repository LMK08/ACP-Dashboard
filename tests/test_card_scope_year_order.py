"""card_row picks the latest season by football year, not by seasonId.

seasonId is not chronological across leagues: Campeonato 2023/24 is 190230,
above Liga 3 2024/25 at 190090. Sorting by seasonId showed the older
Campeonato season's projection on the card.
"""
import pandas as pd

from models.ratings.card_scope import card_row

CAMP_2324 = 190230
L3_2425 = 190090


def _rows():
    return pd.DataFrame([
        dict(playerId=7, seasonId=CAMP_2324, mins_played=2000, acp_rating=60.0,
             projection=55.0, projection_abs=55.0, band_sd=4.0, proj_delta=-1.0,
             seasons_ago=1, age=22),
        dict(playerId=7, seasonId=L3_2425, mins_played=900, acp_rating=62.0,
             projection=64.0, projection_abs=64.0, band_sd=3.0, proj_delta=2.0,
             seasons_ago=0, age=23),
    ])


def test_projection_comes_from_the_latest_football_year():
    out = card_row(_rows(), 7, None)
    assert out['e']['projection'] == 64.0


def test_career_view_takes_age_from_the_latest_football_year():
    out = card_row(_rows(), 7, None)
    assert out['career_view']
    assert out['e']['age'] == 23
