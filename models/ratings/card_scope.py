"""Which engine row the ACP Index card shows for a player in a scope.

Pure pandas — no streamlit. The Player Profile's ACP Index card and the
Player Comparison page both read it, so the two pages can never show a
player with different ratings for the same scope (it was inline in
views/player_profile.py until 2026-10).
"""
import numpy as np
import pandas as pd

# Columns the All-Seasons career view aggregates minutes-weighted.
CAREER_WEIGHTED_COLS = ['off_pct', 'qual_pct', 'rapm_pct', 'defr_pct',
                        'datt_pct', 'setpiece_pct', 'aerial_grade_pct',
                        'ground_grade_pct', 'Shooting_pct', 'Creating_pct',
                        'Linking_pct', 'Receiving_pct', 'Dribbling_pct',
                        'career_asof', 'w_evidence']
# build_rating.CAREER_DECAY: a season's weight in the career rating is its
# minutes x 0.5^(football years before his latest). Kept equal by
# tests/test_card_scope.py (build_rating is a script, not importable).
CAREER_DECAY = 0.5
PROJECTION_COLS = ('projection', 'projection_abs', 'band_sd', 'proj_delta', 'seasons_ago')


def season_id_list(active_season_ids):
    """active_season_ids can be None (All Seasons), an int, or a list."""
    if isinstance(active_season_ids, (list, tuple, set)):
        return [int(s) for s in active_season_ids if s is not None]
    if active_season_ids is not None:
        return [int(active_season_ids)]
    return None


def _latest_by_year(rows):
    """The player's row of the latest football year (most minutes within it)."""
    from league_config import SEASON_YEAR
    y = rows['seasonId'].map(lambda s: SEASON_YEAR.get(int(s)) if pd.notna(s) else None)
    # a season with no known year sorts FIRST (NaN would sort last = 'latest')
    return rows.assign(_y=pd.to_numeric(y, errors='coerce').fillna(-1)).sort_values(
        ['_y', 'mins_played'], kind='stable').iloc[-1]


def _year(rows):
    from league_config import SEASON_YEAR
    return pd.to_numeric(rows['seasonId'].map(
        lambda s: SEASON_YEAR.get(int(s)) if pd.notna(s) else None), errors='coerce')


def career_rating_l3(rows):
    """The career ACP Rating on the LIGA 3 scale: every season's rating first
    converted to its Liga 3 equivalent (`acp_rating_abs`), then averaged with
    the career weights (minutes x CAREER_DECAY^years before the latest).
    None when no row carries a converted rating.

    The engine's `acp_rating_career` averages the within-league ratings as
    they are, so a Campeonato 60 counted as a Liga 3 60 (366 players with
    both leagues, off by -7 to +5 points, 2026-12)."""
    if rows is None or rows.empty or 'acp_rating_abs' not in rows.columns:
        return None
    v = pd.to_numeric(rows['acp_rating_abs'], errors='coerce').to_numpy(dtype=float)
    mins = pd.to_numeric(rows['mins_played'], errors='coerce').fillna(0.0).to_numpy(dtype=float)
    yr = _year(rows).to_numpy(dtype=float)
    ok = ~np.isnan(v) & ~np.isnan(yr)
    if not ok.any():
        return None
    w = np.where(ok, mins * CAREER_DECAY ** (np.nanmax(yr[ok]) - yr), 0.0)
    if w.sum() <= 0:
        return None
    return float(np.nansum(np.where(ok, v, 0.0) * w) / w.sum())


def card_row(eng_df, player_id, active_season_ids):
    """Resolve the card's engine row for ``player_id`` in a scope.

    Returns a dict:
      erows       — every engine row of the player (all seasons, leagues)
      escope      — the rows the scope covers (falls back to the last rated
                    season when the scope has none — ``stale``)
      e           — the card row (Series) or None when the player is unrated
      e_sids      — the scope's season ids (None = All Seasons)
      career_view — All Seasons with more than one rated season: rating and
                    every percentile / grade minutes-weighted across them;
                    mins_played = the career total
      stale       — not rated in the scope; showing the last rated season

    All Seasons: `e['acp_rating']` and `e['career_asof']` are Liga 3
    equivalents (career_rating_l3); `e['rating_l3_equiv']` is True when a
    Campeonato season went into them. `e['projection']` is `projection_abs`
    there; `e['projection_l3_equiv']` is True when that changed the number.

    Row pick: the scope's highest-minutes row. The projection is a single
    player-level forward look anchored to the player's most recent season,
    and seasonId is NOT chronological across leagues (Camp 23/24 = 190230 >
    L3 24/25 = 190090) — so it is always taken from the row that actually
    carries one (Lucas 2026-06-24).
    """
    erows = (eng_df[eng_df['playerId'] == int(player_id)]
             if eng_df is not None and not eng_df.empty else pd.DataFrame())
    # 'Career (as-of)' on EVERY row (2026-11-12): the engine's career_asof sits
    # only on projection rows (blank for the live season and for older seasons
    # of players who kept playing); asof_career — build_projection's as-of
    # career, identical wherever both exist — fills the rest
    if not erows.empty and 'asof_career' in erows.columns:
        erows = erows.assign(career_asof=pd.to_numeric(erows['career_asof'], errors='coerce')
                             .fillna(pd.to_numeric(erows['asof_career'], errors='coerce')))
    e_sids = season_id_list(active_season_ids)
    career_view = False
    if erows.empty:
        escope = erows
    elif e_sids:
        escope = erows[erows['seasonId'].isin(e_sids)]
    else:   # All Seasons → CAREER view: aggregate every rated season
        escope = erows
        career_view = len(erows) > 1
    stale = False
    if escope.empty and not erows.empty:
        # last rated season by FOOTBALL YEAR (seasonId is not chronological
        # across leagues — see the docstring)
        escope = erows[erows['seasonId'] == _latest_by_year(erows)['seasonId']]
        stale = True
    out = dict(erows=erows, escope=escope, e=None, e_sids=e_sids,
               career_view=career_view, stale=stale)
    if escope.empty:
        return out

    e = escope.sort_values('mins_played').iloc[-1]
    if career_view:
        # representative row = highest-minutes season (role / league /
        # shares); rating + every percentile / grade minutes-weighted
        e = e.copy()
        wts = pd.to_numeric(escope['mins_played'], errors='coerce').fillna(0.0).to_numpy()
        for c in CAREER_WEIGHTED_COLS:
            if c in escope.columns and wts.sum() > 0:
                v = pd.to_numeric(escope[c], errors='coerce').to_numpy()
                m = ~np.isnan(v)
                if m.any():
                    e[c] = float(np.average(v[m], weights=wts[m]))
        if pd.notna(e.get('acp_rating_career')):
            e['acp_rating'] = float(e['acp_rating_career'])
        e['mins_played'] = float(wts.sum())
        # projection = the LATEST season's forward look; lineup minutes =
        # career total (for the radar header)
        latest = _latest_by_year(escope)
        for c in ('projection', 'projection_abs', 'band_sd',
                  'proj_delta', 'seasons_ago', 'age'):
            if c in latest:
                e[c] = latest[c]
        if 'mins_lineup' in escope.columns:
            e['mins_lineup'] = float(pd.to_numeric(
                escope['mins_lineup'], errors='coerce').fillna(0.0).sum())
        # career (as-of) = through his LATEST season by football year (seasonId
        # is not chronological across leagues), never a minutes-weighted mean
        # of each season's career-to-date
        e['career_asof'] = _latest_by_year(escope).get('career_asof', e.get('career_asof'))
    # ALL SEASONS: the rating and the career (as-of) are shown on the Liga 3
    # scale for every player (Lucas 2026-12-18: "always Liga 3-equivalent"),
    # so two All Seasons cards compare directly whatever leagues they hold.
    # A single season keeps its own league's scale, with the 'abs' note.
    if e_sids is None:
        _l3 = career_rating_l3(escope)
        if _l3 is not None:
            if not career_view:
                e = e.copy()
            _last = _latest_by_year(escope)
            _gap = (pd.to_numeric(_last.get('acp_rating'), errors='coerce')
                    - pd.to_numeric(_last.get('acp_rating_abs'), errors='coerce'))
            if pd.notna(e.get('career_asof')) and pd.notna(_gap):
                e['career_asof'] = float(e['career_asof']) - float(_gap)
            e['acp_rating'] = e['acp_rating_abs'] = _l3
            # True when a Campeonato season was converted (the pages say so)
            e['rating_l3_equiv'] = bool((escope['league'] == 'CAMP').any()) \
                if 'league' in escope.columns else False
    proj_src = erows[erows['projection'].notna()]
    if not proj_src.empty:
        pr = _latest_by_year(proj_src)
        for c in PROJECTION_COLS:
            if c in pr.index:
                e[c] = pr[c]
    # Today's LIVE projection (2026-11-12, Lucas: "make the profile card use
    # the live projection"): once his club has played enough league matches
    # (projection_now_live, models/ratings/projection_now.attach — every row
    # of the player carries it), the card shows his 12-month forward
    # projection instead of the summer one, with its band (band_now: the
    # role's SD of past next-season forecast error) and the evidence behind
    # it (the live row's asof_w_evidence).
    e['projection_live'] = False
    if 'projection_now_live' in erows.columns and bool(erows['projection_now_live'].fillna(False).any()):
        now = erows.iloc[0]
        e['projection'] = float(now['projection_now'])
        e['projection_abs'] = float(now['projection_now_abs'])
        e['band_sd'] = float(now['band_now']) if pd.notna(now.get('band_now')) else np.nan
        e['seasons_ago'] = 0
        e['projection_live'] = True
        live = erows[erows['live_ok'].fillna(False).astype(bool) & erows['fwd_abs'].notna()] \
            if {'live_ok', 'fwd_abs'} <= set(erows.columns) else erows.iloc[0:0]
        if not live.empty:
            lr = live.sort_values('mins_played', kind='stable').iloc[-1]
            e['proj_delta'] = e['projection'] - float(lr['acp_rating'])
            if 'asof_w_evidence' in lr.index and pd.notna(lr['asof_w_evidence']):
                e['w_evidence'] = float(lr['asof_w_evidence'])
    # ALL SEASONS: the projection too is shown on the Liga 3 scale (Lucas
    # 2026-12-18, "Yes, convert it"): projection_abs, the engine's own Liga 3
    # figure for it (the recruit league gap, stricter than the rating's
    # descriptive gap — the two are the engine's, not re-derived here).
    if e.get('rating_l3_equiv') is not None and pd.notna(e.get('projection')) \
            and pd.notna(e.get('projection_abs')):
        # True when a Campeonato-scale projection was converted
        e['projection_l3_equiv'] = bool(
            abs(float(e['projection']) - float(e['projection_abs'])) > 1e-9)
        e['projection'] = float(e['projection_abs'])
    out['e'] = e
    return out
