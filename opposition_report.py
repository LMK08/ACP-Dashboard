# opposition_report.py
"""Opposition Report module for the ACP Dashboard.

Analyzes the next opponent and generates a comprehensive scouting report.
"""

import streamlit as st
import pandas as pd
import numpy as np
# Selects the Agg backend before pyplot is imported, and owns mpl_locked,
# which serialises all matplotlib work (see mpl_safety).
from mpl_safety import mpl_locked
import matplotlib.pyplot as plt
import datetime
import sys
import io
import pitch_visualizations as pv
import context_bar
import league_config
import page_sections
import team_interactive as ti
import fig_frame
import theme

# ---------------------------------------------------------------------------
# Helper: access functions defined in the main app module (app.py / __main__)
# ---------------------------------------------------------------------------
def _get_app():
    """Return the main app module so we can reuse its functions."""
    return sys.modules['__main__']


def _get_transferred_players():
    """Return the set of player names who transferred out of Liga 3."""
    app = _get_app()
    if hasattr(app, 'load_transferred_players'):
        return set(app.load_transferred_players())
    return set()


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
OUR_TEAM = 'Atlético CP'

OFFENSIVE_METRICS = [
    'Goals', 'xG', 'xG per Shot', 'Shots',
    'Actions in Box', 'Passes into Box', 'Crosses', 'Dribbles',
]
DISTRIBUTION_METRICS = [
    'Passes', 'Progressive Passes', 'Directness',
    'Ball Possession', 'Losses',
]
DEFENSIVE_METRICS_TEAM = [
    'Goals Against', 'xG Against', 'xG per Shot Against',
    'Shots Against', 'Aerial Duel Win %', 'Defensive Duel Win %',
    'Interceptions', 'Fouls', 'PPDA',
]
SET_PIECE_METRICS_RADAR = [
    'Corners', 'xG per Corner', 'Goals per Corner', 'Short Corner %',
    'Long Throws', 'Long Throw %', 'xG per Long Throw',
    'First Contact %', 'xG per FK Delivery', 'Penalties', 'Non-Pen SP Goals',
]


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------
def _fig_png(fig):
    """PNG bytes of one figure, then close it — shown on screen AND embedded
    in the PDF.

    dpi=200, no explicit facecolor: byte-for-byte what st.pyplot hands
    savefig (streamlit/elements/pyplot.py), so st.image() of it is
    pixel-identical to the st.pyplot() it replaces; the unset facecolor falls
    through to rcParams['savefig.facecolor'] ('auto' = the figure's own).
    Until 2026-10 the PDF got a second savefig at dpi=150 with that same
    facecolor passed explicitly — the same picture at lower resolution, paid
    on every cold page view (~2 s of the Opposition Report's) whether or not
    anyone generated a PDF.

    The close is in a finally so a savefig raise can't leak the figure.
    """
    try:
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=200, bbox_inches='tight')
        return buf.getvalue()
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------
# Cached figure rendering
# ---------------------------------------------------------------------------
# Same fix as app.py's Match/Team pages (d428284): build the figure once, cache
# the PNG bytes, st.image() them. This page is the biggest single surface —
# ~27 figures across ~20 sites, every one of them rebuilt from scratch on every
# rerun, including on an expander toggle or an opponent switch.
#
# CACHE-KEY CONTRACT — read before adding a `kind`:
#   * The hashed args must name EVERY input that changes the picture. A key
#     missing a component doesn't render slowly, it renders the WRONG TEAM'S
#     MAP under the right heading. Keys are documented per-kind below.
#   * Underscore-prefixed args are NOT hashed (Streamlit convention). They are
#     the render inputs; the scalars alongside them are the actual key and must
#     pin them down completely.
#   * FIGURE_CACHE_VERSION (from app.py) is in every key so a drawing-code
#     change invalidates it — the keys describe DATA, so nothing else would.
@st.cache_data(ttl=86400, show_spinner=False, max_entries=96)
# mpl_locked INSIDE cache_data: a cache hit returns the PNG without
# touching matplotlib or the lock; only an actual (re)build serialises.
# Every figure in this file is built inside this function (AST-verified),
# so this one decorator is the file's whole lock story.
@mpl_locked
def _render_opp_figure_png(kind, season_key, comp_key, team_name, extra, day_key,
                           fig_ver, _events_df, _matches_df, _payload):
    """One Opposition Report figure -> PNG bytes (screen and PDF). See _fig_png.

    KEY: (kind, season_key, comp_key, team_name, extra, day_key,
          FIGURE_CACHE_VERSION).

    season_key is selected_season_id; comp_key is the league selection. Both
    are needed even though a Wyscout seasonId belongs to exactly one
    competition: the frames here are
        get_season_events(filter_by_league(raw_events_df, comp_ids), season_id)
    and that league filter is applied in app.py BEFORE this module is called,
    so from in here it is invisible. Picking a league that doesn't contain
    season_key empties the frames — a real, if odd, distinct picture. comp_key
    is passed in from the call site for exactly that reason.

    team_name is the opponent, and is what separates one report from the next.
    It is None for the set-piece scatters, which draw the whole league and
    highlight nobody — the opponent genuinely does not change those pictures,
    so they are shared across opponents rather than duplicated per opponent.

    day_key is today's date. plot_radar_chart, plot_custom_scatter and
    plot_match_xg_history all stamp 'As of: {date}' into their titles, and
    _create_base_radar_chart (under create_radar_with_distributions) reads
    today for its age labels — so without this a figure built at 23:59 would
    serve yesterday's date for the rest of the 24 h TTL. It costs one rebuild
    a day on the figures that don't draw a date.

    `extra`, per kind:
      radar         (title_suffix, params, color, values_raw, values_pct,
                     league_label, season_label)
        The plotted values ride in the KEY, not just in the scope: ~11 numbers,
        and they make the radar a pure function of its key regardless of how
        calculate_all_team_radars_stats / calculate_set_piece_metrics key
        themselves. (values_raw may hold preformatted strings like '45%'.)
        league_label/season_label are drawn onto the image (Team Analysis
        passes them the same way) — without them every radar stamped the
        plotter's defaults ('Liga 3', '2025/26') even for Campeonato.
      formation     (formation, xi_key)
        xi_key is ((slot, name, id), ...) in dict order — the 11 players drawn
        and the slots they occupy, so the picture is pinned without trusting
        _get_projected_starting_xi to be a pure function of the scope.
      player_radar  (player_id, position, metrics, eligible_groups)
        The one kind that leans on the scope rather than on values: its
        distribution curves are drawn from the whole position-group
        population, which is far too big to key on. (season_key, comp_key)
        pins that population, player_id pins the player within it.
      corner_analysis (side,)
      sp_scatter    (x_metric, y_metric, title, values_key)
        values_key is app._plot_values_key of the two plotted columns — the
        same airtight trick League Analysis uses. `title` is the post-hoc
        set_title() the call site used to apply AFTER the plotter returned;
        it happens in here now, or it would be lost on a cache hit.
      avg_positions (xi_names,)
        The projected XI restricts which players are drawn, so it is a real
        picture input. Sorted: it is a set at the call site, and set iteration
        order is not the draw order.
      zone_heatmap  (tag,)

    xg_history is the one figure season_key does not move, and that is
    CORRECT rather than a stale key: its frame is the league-filtered,
    all-seasons opp_events (not season_events_df), so the chart is the team's
    history across every season in the league. season_key stays in the key
    anyway — it is one key for all 12 kinds, and an extra component can only
    cost a duplicate entry, never a wrong picture. What it genuinely depends
    on is comp_key, and the call site now passes a matching league scope_key
    to calculate_xg_history_data so the frame actually follows it.

    Returns the PNG bytes, or None when the plotter produced no figure.
    """
    app = _get_app()
    if kind == 'radar':
        (_title, _params, _color, _values_raw, _values_pct,
         _league, _season) = extra
        fig = app.plot_radar_chart(list(_params), list(_values_raw),
                                   list(_values_pct), team_name, _title, _color,
                                   league=_league, season=_season)
    elif kind == 'formation':
        _formation, _xi_key = extra
        fig = app.create_formation_graphic(_formation, _payload, team_name)
    elif kind == 'player_radar':
        _player_id, _position, _metrics, _eligible = extra
        _player_data, _all_position_data, _full_df = _payload
        fig = app.create_radar_with_distributions(
            _player_data, list(_metrics), _position, list(_eligible),
            _all_position_data, full_df_for_ranking=_full_df)
    elif kind == 'corner_analysis':
        _side, = extra
        fig = app.plot_corner_analysis(_events_df, team_name, _side)
    elif kind == 'sp_scatter':
        _x_metric, _y_metric, _title, _values_key = extra
        fig = app.plot_custom_scatter(_payload, _x_metric, _y_metric)
        fig_frame.title(fig.axes[0], _title, scale=1.5)   # replaces the scatter's own head, as set_title did
    elif kind == 'xg_history':
        fig = app.plot_match_xg_history(_payload, team_name)
    elif kind == 'season_shotmap_for':
        fig = app.create_season_shotmap(_events_df, team_name)
    elif kind == 'season_shotmap_against':
        fig = app.create_season_shots_against_shotmap(_events_df, _matches_df,
                                                      team_name)
    elif kind == 'avg_positions':
        _xi_names, = extra
        fig = pv.plot_average_positions(
            _events_df, team_name,
            player_names=set(_xi_names) if _xi_names else None)
    elif kind == 'defensive_structure':
        # league_events_df is the same scoped frame — the plotter derives the
        # league average from it, so it needs no key of its own.
        fig = pv.plot_defensive_structure(_events_df, team_name,
                                          league_events_df=_events_df)
    elif kind == 'zone_heatmap':
        _tag, = extra
        fig = pv.plot_zone_heatmap(_events_df, team_name, _tag,
                                   league_events_df=_events_df)
    elif kind == 'shot_assists':
        fig = pv.plot_shot_assists_and_dribbles(_events_df, team_name)
    elif kind == 'passing_network':
        # Mirrors Team Analysis's kind of the same name: payload carries the
        # season/comp/team-filtered OBV pass pairs; the network itself comes
        # from the scoped events frame, so the scope key pins it.
        _p = _payload if isinstance(_payload, dict) else {}
        fig = pv.plot_passing_network(_events_df, team_name,
                                      obv_pairs=_p.get('pairs'))
    elif kind == 'phase_profile':
        _p = _payload if isinstance(_payload, dict) else {}
        fig = app.obv_viz.plot_phase_profile(_p.get('profile'), team_name)
    elif kind == 'obv_categories':
        _p = _payload if isinstance(_payload, dict) else {}
        if _p.get('team_season') is None or _p.get('team_id') is None:
            return None
        fig = app.obv_viz.plot_team_obv_categories(
            _p['team_season'], _p['team_id'], team_name)
    else:
        raise ValueError(f"unknown opposition figure kind: {kind!r}")
    return _fig_png(fig) if fig is not None else None


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def _find_next_fixture(matches_df, season_id):
    """Next unplayed fixture for OUR_TEAM — shared with the Match Predictor
    defaults, so the logic lives in app.next_fixture_for_team."""
    return _get_app().next_fixture_for_team(matches_df, season_id, OUR_TEAM)


def _get_team_recent_form(matches_df, team_name, season_id, n=5):
    """Return last *n* played results for *team_name* in the given season."""
    season_matches = matches_df[matches_df['seasonId'] == season_id].copy()
    tm = season_matches[
        (season_matches['homeTeamName'] == team_name) |
        (season_matches['awayTeamName'] == team_name)
    ].copy()

    # No fixtures for this team in this scope: bail before the mask below.
    # .apply on an EMPTY column returns an empty OBJECT-dtype Series, which
    # pandas reads as a column list rather than a boolean mask — so tm[mask]
    # would select zero COLUMNS and the next line would KeyError on 'dateutc'.
    if tm.empty:
        return []

    def _is_played(score):
        if pd.isna(score):
            return False
        return '-' in str(score)

    tm = tm[tm['score'].apply(_is_played)].copy()
    tm['dateutc'] = pd.to_datetime(tm['dateutc'], errors='coerce')
    tm = tm.sort_values('dateutc', ascending=False).head(n)

    results = []
    for _, match in tm.iterrows():
        parts = str(match['score']).split('-')
        if len(parts) != 2:
            continue
        try:
            hg = int(parts[0].strip())
            ag = int(parts[1].strip())
        except ValueError:
            continue
        is_home = match['homeTeamName'] == team_name
        gf = hg if is_home else ag
        ga = ag if is_home else hg
        opp = match['awayTeamName'] if is_home else match['homeTeamName']

        if gf > ga:
            res = 'W'
        elif gf == ga:
            res = 'D'
        else:
            res = 'L'

        results.append({
            'date': match['dateutc'],
            'opponent': opp,
            'score': match['score'],
            'result': res,
            'home_away': 'H' if is_home else 'A',
            'goals_for': gf,
            'goals_against': ga,
        })
    return results


def _get_projected_starting_xi(events_df, matches_df, team_name, season_id):
    """Projected starting XI from the last 3 completed matches (recency-weighted)."""
    from collections import Counter

    season_matches = matches_df[matches_df['seasonId'] == season_id].copy()
    tm = season_matches[
        (season_matches['homeTeamName'] == team_name) |
        (season_matches['awayTeamName'] == team_name)
    ].copy()

    # Same empty-column-mask trap as _get_team_recent_form: guard before the
    # mask, not after it. This is the line that took the whole page down when
    # the opponent had no fixtures in the selected competition.
    if tm.empty:
        return '4-4-2', {}

    def _is_played(score):
        if pd.isna(score):
            return False
        return '-' in str(score)

    tm = tm[tm['score'].apply(_is_played)].copy()
    tm['dateutc'] = pd.to_datetime(tm['dateutc'], errors='coerce')
    tm = tm.sort_values('dateutc', ascending=False)

    if tm.empty:
        return '4-4-2', {}

    # Formation and line-up from OUR OWN read of touch locations
    # (own_formations.py): the three most recent matches that could be read
    # vote 3-2-1 (a match the coach tables do not have yet, or one too short
    # to read, is skipped rather than costing a vote), every match's eleven
    # is fitted to the winning formation's slots, and each slot takes its
    # strongest vote. No provider formation or position code is used.
    import own_formations
    te = events_df[events_df['team.name'] == team_name]
    tid = own_formations.team_id(te, team_name)
    recent = own_formations.read_matches(tid, tm['matchId'])[:3]
    weights = {m: w for m, w in zip(recent, [3, 2, 1])}
    formation, starting_xi = own_formations.line_up(
        tid, weights,
        own_formations.player_names(te, team_name), exclude=_get_transferred_players())
    if formation is None:
        return '4-4-2', {}
    return formation, starting_xi


def _get_projected_subs(events_df, player_minutes_df, team_name,
                        starting_xi_names, season_id):
    """Players with minutes that are NOT in the projected XI.

    Filters out GK and CB positions since they rarely come off the bench.
    """
    # Positions that almost never sub in
    _UNLIKELY_SUB_POSITIONS = {'GK', 'LCB', 'RCB', 'CB', 'LCB3', 'RCB3'}

    transferred = _get_transferred_players()

    team_mins = player_minutes_df[player_minutes_df['teamName'] == team_name].copy()
    team_mins['totalMinutes'] = pd.to_numeric(team_mins['totalMinutes'], errors='coerce')
    # Exclude transferred players and starting XI
    team_mins = team_mins[~team_mins['playerName'].isin(transferred)]
    subs = team_mins[~team_mins['playerName'].isin(starting_xi_names)].copy()
    subs = subs[subs['totalMinutes'] > 0].sort_values('totalMinutes', ascending=False)

    # Filter out unlikely sub positions
    if 'primaryPosition' in subs.columns:
        subs = subs[~subs['primaryPosition'].isin(_UNLIKELY_SUB_POSITIONS)]

    season_events = events_df[events_df['seasonId'] == season_id]
    te = season_events[season_events['team.name'] == team_name]
    if not te.empty and 'player.name' in te.columns:
        apps = te.groupby('player.name')['matchId'].nunique().reset_index()
        apps.columns = ['playerName', 'Appearances']
        subs = subs.merge(apps, on='playerName', how='left')
    else:
        subs['Appearances'] = 0

    subs['Appearances'] = subs['Appearances'].fillna(0).astype(int)
    cols = ['playerName', 'primaryPosition', 'totalMinutes', 'Appearances']
    available = [c for c in cols if c in subs.columns]
    return subs[available].head(10)


def _identify_key_players(player_stats_df, player_percentiles_df,
                          team_name, n=5):
    """Top *n* outfield key players by composite (minutes + position-relative role score)."""
    app = _get_app()

    transferred = _get_transferred_players()

    ts = player_stats_df[player_stats_df['teamName'] == team_name].copy()
    ts['totalMinutes'] = pd.to_numeric(ts['totalMinutes'], errors='coerce')

    # Exclude transferred players
    if transferred and 'playerName' in ts.columns:
        ts = ts[~ts['playerName'].isin(transferred)]

    # 200+ minutes, no GKs
    ts_filtered = ts[ts['totalMinutes'] >= 200]
    if 'primaryPosition' in ts_filtered.columns:
        ts_filtered = ts_filtered[ts_filtered['primaryPosition'] != 'GK']

    # Fallback to lower threshold
    if ts_filtered.empty:
        ts_filtered = ts[ts['totalMinutes'] >= 90]
        if 'primaryPosition' in ts_filtered.columns:
            ts_filtered = ts_filtered[ts_filtered['primaryPosition'] != 'GK']

    if ts_filtered.empty:
        return []

    # Build reverse mapping: Wyscout position -> list of eligible role names
    pos_to_roles = {}
    for role_name, positions in app.POSITION_GROUPS.items():
        for pos in positions:
            if pos not in pos_to_roles:
                pos_to_roles[pos] = []
            pos_to_roles[pos].append(role_name)

    score_cols = [c for c in ts_filtered.columns if c.endswith('_Score')]
    ts_filtered = ts_filtered.copy()

    if score_cols:
        # For each player, only consider _Score columns matching their position
        def _best_role_score(row):
            pri_pos = row.get('primaryPosition', '')
            eligible_roles = pos_to_roles.get(pri_pos, [])
            eligible_score_cols = [r + '_Score' for r in eligible_roles
                                   if r + '_Score' in score_cols]
            if eligible_score_cols:
                vals = [row[c] for c in eligible_score_cols
                        if pd.notna(row.get(c))]
                return max(vals) if vals else 0
            # Fallback: use max across all score columns
            return row[score_cols].max()

        ts_filtered['best_role_score'] = ts_filtered.apply(_best_role_score, axis=1)
    else:
        ts_filtered['best_role_score'] = 0

    # Assign coarse position buckets and normalize within each bucket
    def _pos_bucket(pos):
        if pos in ('GK',):
            return 'GK'
        if pos in ('LCB', 'RCB', 'CB', 'LCB3', 'RCB3', 'LB', 'RB',
                    'LB5', 'RB5', 'LWB', 'RWB'):
            return 'DEF'
        if pos in ('LCMF', 'RCMF', 'LCMF3', 'RCMF3', 'DMF', 'LDMF',
                    'RDMF', 'AMF', 'LAMF', 'RAMF'):
            return 'MID'
        return 'FWD'

    ts_filtered['_bucket'] = ts_filtered['primaryPosition'].apply(_pos_bucket)

    # Min-max normalize best_role_score within each bucket (0->1)
    def _normalize_within_bucket(group):
        mn = group['best_role_score'].min()
        mx = group['best_role_score'].max()
        if mx > mn:
            group['norm_score'] = (group['best_role_score'] - mn) / (mx - mn)
        else:
            group['norm_score'] = 1.0 if mx > 0 else 0.0
        return group

    ts_filtered = ts_filtered.groupby('_bucket', group_keys=False).apply(
        _normalize_within_bucket)

    mx_min = ts_filtered['totalMinutes'].max()
    ts_filtered['norm_min'] = ts_filtered['totalMinutes'] / mx_min if mx_min > 0 else 0

    # Weight toward attacking players: FWD/MID get a bonus, DEF only if standout
    # Bonus: FWD +0.20, MID +0.10, DEF +0.0 (but standout DEF with norm_score >= 0.9 gets +0.10)
    def _attack_bonus(row):
        bucket = row['_bucket']
        if bucket == 'FWD':
            return 0.20
        if bucket == 'MID':
            return 0.10
        # DEF: only boost if they're a standout (top of their bucket)
        if row.get('norm_score', 0) >= 0.9:
            return 0.10
        return 0.0

    ts_filtered['_atk_bonus'] = ts_filtered.apply(_attack_bonus, axis=1)
    ts_filtered['composite'] = (0.35 * ts_filtered['norm_min']
                                + 0.50 * ts_filtered['norm_score']
                                + 0.15 * 1.0  # base
                                + ts_filtered['_atk_bonus'])
    # Normalize composite to 0-1 for clean sorting
    c_min, c_max = ts_filtered['composite'].min(), ts_filtered['composite'].max()
    if c_max > c_min:
        ts_filtered['composite'] = (ts_filtered['composite'] - c_min) / (c_max - c_min)
    ts_filtered = ts_filtered.sort_values('composite', ascending=False)

    key_players = []
    for _, player in ts_filtered.head(n).iterrows():
        pid = player.get('playerId', None)
        if pd.isna(pid):
            continue
        pid = int(pid)

        pct_row = None
        if not player_percentiles_df.empty:
            if 'playerId' in player_percentiles_df.columns:
                pct_row = player_percentiles_df[player_percentiles_df['playerId'] == pid]
            elif player_percentiles_df.index.name == 'playerId':
                if pid in player_percentiles_df.index:
                    pct_row = player_percentiles_df.loc[[pid]]

        key_players.append({
            'player_id': pid,
            'name': player.get('playerName', 'Unknown'),
            'position': player.get('primaryPosition', '?'),
            'team': team_name,
            'minutes': player.get('totalMinutes', 0),
            'best_role_score': player.get('best_role_score', 0),
            'stats_row': player,
            'percentiles_row': pct_row,
        })
    return key_players


def _get_player_strengths_weaknesses(player_data, metrics_list):
    """Strengths (>=70th pct) and weaknesses (<=30th pct) for a player."""
    strengths, weaknesses = [], []
    for metric in metrics_list:
        pct_col = metric + '_percentile'
        if pct_col not in player_data.columns:
            continue
        pct_val = player_data[pct_col].values[0]
        if not isinstance(pct_val, (int, float)):
            continue
        pct_100 = pct_val * 100 if pct_val <= 1 else pct_val
        raw = player_data[metric].values[0] if metric in player_data.columns else None
        if pct_100 >= 70:
            strengths.append((metric, pct_100, raw))
        elif pct_100 <= 30:
            weaknesses.append((metric, pct_100, raw))

    strengths.sort(key=lambda x: x[1], reverse=True)
    weaknesses.sort(key=lambda x: x[1])
    return strengths, weaknesses


def _generate_team_synopsis(stats_pct_df, team_name):
    """Categorise each metric and detect tactical profile."""
    if team_name not in stats_pct_df.index:
        return [], [], []

    team_pct = stats_pct_df.loc[team_name]
    strengths, weaknesses, average = [], [], []

    for metric in team_pct.index:
        v = team_pct[metric]
        if v >= 65:
            strengths.append((metric, v))
        elif v <= 35:
            weaknesses.append((metric, v))
        else:
            average.append((metric, v))

    strengths.sort(key=lambda x: x[1], reverse=True)
    weaknesses.sort(key=lambda x: x[1])

    profiles = []
    poss = team_pct.get('Ball Possession', 50)
    passes = team_pct.get('Passes', 50)
    ppda = team_pct.get('PPDA', 50)
    ga = team_pct.get('Goals Against', 50)
    xga = team_pct.get('xG Against', 50)
    drib = team_pct.get('Dribbles', 50)

    if poss >= 65 and passes >= 60:
        profiles.append("Possession-based")
    if ppda >= 70:
        profiles.append("High-pressing")
    if ga >= 65 and xga >= 65:
        profiles.append("Defensively solid")
    if poss <= 40 and drib >= 60:
        profiles.append("Counter-attacking")
    if not profiles:
        profiles.append("Balanced")

    return strengths, weaknesses, profiles


def _season_opponents(season_matches_df, season_id, our_team=OUR_TEAM):
    """The clubs the Opponent picker offers for ONE season, sorted: every club
    with a match in that season's match list, plus the clubs of our own group
    in THAT season where league_config.SEASON_GROUPS has one. The match feed
    lists a fixture only once it is played, so early in a season the group's
    clubs that have not played yet would be missing without it.

    Never another season's group. Until 2026-11 a hard-coded copy of the
    2025/26 Série B was added to every Liga 3 season. In every season but
    2025/26 the picker then offered three to six clubs with no match in it
    (2026/27: 1º Dezembro, Amora, Académica), kept such a club across a
    season switch (it was "in the list") and drew an empty report for it."""
    clubs = set()
    for col in ('homeTeamName', 'awayTeamName'):
        if col in season_matches_df.columns:
            clubs |= set(season_matches_df[col].dropna().unique())
    clubs |= set(league_config.group_of(season_id, our_team))
    clubs.discard(our_team)
    return sorted(clubs)


def _club_has_match(season_matches_df, team):
    """True when `team` is in the season's match list at all, home or away."""
    for col in ('homeTeamName', 'awayTeamName'):
        if col in season_matches_df.columns and (season_matches_df[col] == team).any():
            return True
    return False


def _generate_key_takeaways(team_name, strengths, weaknesses, profiles,
                            form_results, key_players, set_piece_df,
                            stats_pct_df, has_matches=True):
    """5-8 auto-generated bullet points combining all analysis.

    has_matches=False: the club is not in the season's match list at all (a
    club of our own group that has not played yet; the Opponent list offers
    those). It gets a line that says so, not a rating: until 2026-11 it got
    "Offensive Threat: Average", a verdict on nothing. A club that is in the
    match list gets exactly the lines it always did."""
    takeaways = []

    # 1. Tactical profile
    if profiles:
        takeaways.append(
            f"**Tactical Profile:** {team_name} play a "
            f"{', '.join(profiles).lower()} style."
        )

    # 2. Offensive strengths
    off_str = [s for s in strengths if s[0] in OFFENSIVE_METRICS]
    if off_str:
        ms = ', '.join(f"{s[0]} ({s[1]:.0f}th pct)" for s in off_str[:3])
        takeaways.append(f"**Offensive Strengths:** Strong in {ms}.")
    elif has_matches:
        takeaways.append(
            "**Offensive Threat:** Average; no standout attacking "
            "metrics above 65th percentile."
        )
    else:
        takeaways.append(
            f"**No matches yet:** {str(team_name).strip()} has no match in this "
            "season's data, so there is nothing to rate."
        )

    # 3. Defensive vulnerabilities
    def_wk = [w for w in weaknesses if w[0] in DEFENSIVE_METRICS_TEAM]
    if def_wk:
        ms = ', '.join(f"{w[0]} ({w[1]:.0f}th pct)" for w in def_wk[:3])
        takeaways.append(
            f"**Defensive Vulnerabilities:** Weak in {ms} — areas to exploit."
        )

    # 4. Distribution weaknesses
    dist_wk = [w for w in weaknesses if w[0] in DISTRIBUTION_METRICS]
    if dist_wk:
        ms = ', '.join(f"{w[0]} ({w[1]:.0f}th pct)" for w in dist_wk[:2])
        takeaways.append(f"**Distribution Weaknesses:** {ms}.")

    # 5. Form trend
    if form_results:
        form_str = ''.join(r['result'] for r in form_results)
        wins = sum(1 for r in form_results if r['result'] == 'W')
        draws = sum(1 for r in form_results if r['result'] == 'D')
        losses = sum(1 for r in form_results if r['result'] == 'L')
        takeaways.append(
            f"**Form:** {form_str} — {wins}W {draws}D {losses}L "
            f"in the last {len(form_results)} matches."
        )

    # 6. Set piece threat (league-relative using percentile rank)
    if set_piece_df is not None and team_name in set_piece_df.index:
        sp = set_piece_df.loc[team_name]
        sp_xg = sp.get('xG from Set Pieces', 0)
        sp_goals = sp.get('Goals from Set Pieces', 0)
        sp_conceded = sp.get('xG Conceded Set Pieces', 0)

        # Compute percentile rank within the league
        n_teams = len(set_piece_df)
        if n_teams > 1 and 'xG from Set Pieces' in set_piece_df.columns:
            xg_rank = (set_piece_df['xG from Set Pieces'] <= sp_xg).sum()
            sp_xg_pct = 100 * xg_rank / n_teams
        else:
            sp_xg_pct = 50

        if n_teams > 1 and 'xG Conceded Set Pieces' in set_piece_df.columns:
            conc_rank = (set_piece_df['xG Conceded Set Pieces'] <= sp_conceded).sum()
            sp_conc_pct = 100 * conc_rank / n_teams
        else:
            sp_conc_pct = 50

        if sp_xg_pct >= 65:
            takeaways.append(
                f"**Set Piece Threat:** {sp_xg:.1f} xG and "
                f"{int(sp_goals)} goals from set pieces "
                f"({sp_xg_pct:.0f}th pct in league)."
            )
        if sp_conc_pct >= 65:
            takeaways.append(
                f"**Set Piece Vulnerability:** Conceded {sp_conceded:.1f} xG "
                f"from set pieces ({sp_conc_pct:.0f}th pct in league)."
            )

    # 7. Key players
    if key_players:
        strs = [
            f"{kp['name']} ({kp['position']}, {kp['minutes']:.0f} mins)"
            for kp in key_players[:3]
        ]
        takeaways.append(f"**Key Players:** {'; '.join(strs)}.")

    return takeaways


# ===========================================================================
# MAIN RENDER FUNCTION
# ===========================================================================
def render_opposition_report(raw_events_df, matches_summary_df,
                             all_match_data, season_team_stats,
                             player_minutes_data,
                             current_season_id, season_id_map,
                             comp_ids=None):
    """Entry point called from app.py.

    comp_ids is the league selection. It does not filter anything in here —
    app.py already applied it to the frames it hands us — but the figure cache
    has to key on it, and it is not recoverable from the frames. See
    _render_opp_figure_png.
    """
    app = _get_app()

    # --- Season selector ---
    # comp_ids scopes the season list to the selected league, and it is what
    # makes this page work for Campeonato at all. Without it season_selector
    # falls back to the flat SEASON_ID_MAP, which merges Liga 3 first and
    # dedupes display labels — so its label->id reverse lookup returned Liga 3's
    # id for EVERY shared label. Picking Campeonato therefore asked for a Liga 3
    # season, got empty frames, and took the page down. Same call shape League
    # Analysis already uses.
    selected_season_id = app.season_selector("opposition_report", comp_ids=comp_ids)

    # --- Season data ---
    # The season's events come from the shared cached frame every page uses
    # (app.get_filtered_events, keyed on (season, league) — the same entry
    # Team Analysis reads), not from a per-run copy. raw_events_df here is
    # already the league's frame, so the rows are those of the old
    # get_season_events(raw_events_df, season). READ-ONLY: never assign into
    # season_events_df or raw_events_df in this file; .copy() first (every
    # helper below already does).
    season_events_df = app.get_filtered_events(raw_events_df, selected_season_id, comp_ids)
    season_matches_df = app.get_season_matches(matches_summary_df, selected_season_id)
    season_player_minutes = app.get_season_player_minutes(
        player_minutes_data, selected_season_id
    )

    # ===================================================================
    # Opponent selection
    # ===================================================================
    st.subheader("Select Opponent")

    next_fixture = _find_next_fixture(matches_summary_df, selected_season_id)

    # The season's clubs, plus our own group of THIS season where one is
    # defined (see _season_opponents). A group is keyed by season, and a
    # Wyscout season belongs to one competition, so a Campeonato season never
    # gets Liga 3 clubs and an older Liga 3 season never gets today's group.
    all_opponents = _season_opponents(season_matches_df, selected_season_id)

    if not all_opponents:
        st.warning("No opponent teams found for this season.")
        return

    default_idx = 0
    if next_fixture and next_fixture['opponent'] in all_opponents:
        default_idx = all_opponents.index(next_fixture['opponent'])
    else:
        # The fixture list only fills in as matches are played, so there is
        # often no "next" fixture in the data: open on the most recent
        # opponent instead of whichever club sorts first alphabetically.
        _last = _get_app().last_fixture_for_team(matches_summary_df, selected_season_id, OUR_TEAM)
        if _last and _last['opponent'] in all_opponents:
            default_idx = all_opponents.index(_last['opponent'])

    # Default (next / last fixture), deep links from Home and a click on a
    # team's dot in the season report all go through session state BEFORE the
    # widget exists; the widget takes no index=, so its parameters never
    # change between runs (a keyed widget with changing params is a NEW
    # widget to Streamlit 1.41, which reset it to the first option).
    _nav_opp = st.session_state.pop('nav_opponent', None)
    if _nav_opp in all_opponents:
        st.session_state['opposition_report_team'] = _nav_opp
    if st.session_state.get('opposition_report_team') not in all_opponents:
        st.session_state['opposition_report_team'] = all_opponents[default_idx]
    selected_opponent = st.selectbox(
        "Opponent", all_opponents, key="opposition_report_team",
    )

    fixture_info = None
    if next_fixture and next_fixture['opponent'] == selected_opponent:
        date_str = (next_fixture['date'].strftime('%d %b %Y')
                    if pd.notna(next_fixture['date']) else '?')
        st.info(
            f"**Next Fixture:** {OUR_TEAM} vs {selected_opponent} | "
            f"GW {next_fixture['gameweek']} | {date_str} | "
            f"{next_fixture['home_away']}"
        )
        fixture_info = next_fixture
    else:
        st.info(f"Analysing: **{str(selected_opponent).strip()}**")

    st.divider()

    # ONE section is drawn at a time (2026-11; the page was 17 screens of every
    # visual). The row is page_sections.OPP_SECTIONS: "Summary" (page-specific)
    # then the five sections Team Analysis has too (parity rule). Every block
    # below still RUNS, in its old order, inside `sections.block(<name>)`:
    # the takeaways read key_players, set_piece_df and form_results from the
    # blocks in between, and the PDF needs every block's tables and figures.
    # A closed block writes into a hidden container; there _show_opp_png
    # queues its figure for the PDF instead of building it, and the Plotly
    # charts are skipped (`sections.drawing`). No number or PDF input changes.
    sections = page_sections.Sections(page_sections.OPP_SECTIONS, key="opposition_report_section",
                                      label="Report section", side=True)
    _pdf_col = sections.side       # the PDF button: on the page whatever the section

    # Summary = answer first: the takeaways, the strengths and weaknesses and
    # the likely line-up, in that order. Their code runs further down (see
    # above), so each writes into a container created here. The note is
    # cleared when the takeaways land (the last thing the page computes).
    with sections.body:
        _summary_loading = st.empty()
        if sections.is_open('Summary'):
            _summary_loading.caption(
                "Loading the summary: key takeaways, strengths and weaknesses, likely line-up…")
        _takeaways_slot = st.container()
        _synopsis_slot = st.container()
        _lineup_slot = st.container()

    # Collections for PDF
    pdf_figures = {}   # key -> PNG bytes
    pdf_texts = {}

    # --- Cached-PNG figure plumbing for this page ---------------------------
    # Every figure below goes through _show_opp_png -> _render_opp_figure_png,
    # which caches one PNG on the key documented there. The bytes are
    # st.image()'d and go straight into pdf_figures, so a cache hit costs
    # neither the build nor the savefig. Figures the screen shows as Plotly
    # are matplotlib for the PDF only: _pdf_png queues them and they are
    # built when 'Generate PDF Report' is clicked, not on every page view.
    #
    # width="stretch" on every st.image is deliberate and NOT
    # cosmetic: st.pyplot defaults to width="stretch" whereas st.image
    # defaults to width="content", so the sites that called st.pyplot(fig)
    # with no flag still need it here to render at the size they always have.
    _fig_season_key = selected_season_id
    _fig_comp_key = tuple(sorted(int(c) for c in (comp_ids or [])))
    _fig_day_key = datetime.date.today().isoformat()

    # (kind, pdf_key, extra, payload, team) — figures this run did not build:
    # the matplotlib twins of the Plotly charts (_pdf_png) and every figure of
    # a closed section (_show_opp_png). The PDF button builds them, with the
    # very arguments the screen would have used.
    _pdf_only = []

    def _show_opp_png(kind, pdf_key=None, extra=(), payload=None,
                      team=None, _team_set=False):
        _team = team if _team_set else selected_opponent
        if not sections.drawing:
            # closed section: nothing to show; the PDF builds it on demand
            if pdf_key:
                _pdf_only.append((kind, pdf_key, extra, payload, _team))
            return
        _png = _render_opp_figure_png(
            kind, _fig_season_key, _fig_comp_key, _team,
            extra, _fig_day_key, app.FIGURE_CACHE_VERSION,
            season_events_df, season_matches_df, payload)
        if not _png:
            return
        st.image(_png, width="stretch")
        if pdf_key:
            pdf_figures[pdf_key] = _png

    def _pdf_png(kind, pdf_key, payload=None):
        """Queue the matplotlib PNG the PDF needs for a figure the screen
        shows as Plotly; it is built (and cached) only when the PDF is."""
        _pdf_only.append((kind, pdf_key, (), payload, selected_opponent))

    def _build_pdf_only_figures():
        for _kind, _key, _extra, _payload, _team in _pdf_only:
            try:
                _png = _render_opp_figure_png(
                    _kind, _fig_season_key, _fig_comp_key, _team,
                    _extra, _fig_day_key, app.FIGURE_CACHE_VERSION,
                    season_events_df, season_matches_df, _payload)
            except Exception as e:
                # one figure the PDF can't draw is left out, as before
                st.caption(f"Could not render {_key} for the PDF: {e}")
                continue
            if _png:
                pdf_figures[_key] = _png

    def _open_team(team):
        st.session_state['nav_opponent'] = team
        st.rerun()

    _league_label = app.get_league_label(comp_ids)
    _season_label = season_id_map.get(selected_season_id, "Unknown")

    def _show_opp_radar(pdf_key, title, params, values_raw, values_pct, color):
        # The plotted values go in `extra` (hashed), not in `payload`
        # (unhashed) — that is what makes the radar a pure function of its key
        # rather than a bet on the upstream stat cache. league/season labels
        # are drawn onto the image, so they ride in the key too.
        _show_opp_png('radar', pdf_key=pdf_key,
                      extra=(title, tuple(params), color,
                             tuple(values_raw), tuple(values_pct),
                             _league_label, _season_label))

    # Initialise variables used across sections
    strengths, weaknesses, profiles = [], [], []
    key_players = []
    set_piece_df = pd.DataFrame()
    form_results = []
    stats_df_pct = pd.DataFrame()

    # ===================================================================
    # Step 3: Team Overview — Three Radar Charts
    # ===================================================================
    # section "Overview": the four radars, the season report, on-ball value & phases
    with sections.block('Overview'):
        st.subheader(f"{selected_opponent} — Team Overview")

        stats_df_raw, stats_df_pct = app.calculate_all_team_radars_stats(
            season_events_df, season_matches_df, season_id=selected_season_id,
        )

        # Compute set piece radar data
        sp_df_raw = None
        sp_df_pct = None
        try:
            sp_df_raw = app.calculate_set_piece_metrics(season_events_df, season_id=selected_season_id)
            if sp_df_raw is not None and not sp_df_raw.empty:
                sp_df_pct = sp_df_raw.copy()
                for col in sp_df_pct.columns:
                    sp_df_pct[col] = sp_df_pct[col].rank(pct=True) * 100
        except Exception:
            pass

        if selected_opponent in stats_df_pct.index:
            team_raw = stats_df_raw.loc[selected_opponent]
            team_pct = stats_df_pct.loc[selected_opponent]

            # Row 1: Offensive + Distribution
            col1, col2 = st.columns(2)

            # Offensive — title/colour match Team Analysis exactly (parity rule:
            # these four radars are the same visual on both pages).
            off_m = [m for m in OFFENSIVE_METRICS if m in team_pct.index]
            if off_m:
                with col1:
                    _show_opp_radar('radar_offensive', "Offensive Radar", off_m,
                                    [team_raw[m] for m in off_m],
                                    [team_pct[m] for m in off_m], theme.RADAR_OFFENSIVE)

            # Distribution — Ball Possession formatted as % like Team Analysis
            dist_m = [m for m in DISTRIBUTION_METRICS if m in team_pct.index]
            if dist_m:
                with col2:
                    raw_dist_values = [team_raw[m] for m in dist_m]
                    try:
                        _poss_idx = dist_m.index('Ball Possession')
                        raw_dist_values[_poss_idx] = f"{raw_dist_values[_poss_idx]:.0f}%"
                    except ValueError:
                        pass
                    _show_opp_radar('radar_distribution', "Distribution Radar", dist_m,
                                    raw_dist_values,
                                    [team_pct[m] for m in dist_m], theme.RADAR_DISTRIBUTION)

            # Row 2: Defensive + Set Piece
            col3, col4 = st.columns(2)

            # Defensive — duel win %s formatted like Team Analysis
            def_m = [m for m in DEFENSIVE_METRICS_TEAM if m in team_pct.index]
            if def_m:
                with col3:
                    raw_def_values = [team_raw[m] for m in def_m]
                    for _pct_name in ['Aerial Duel Win %', 'Defensive Duel Win %']:
                        try:
                            _idx = def_m.index(_pct_name)
                            raw_def_values[_idx] = f"{raw_def_values[_idx]:.0f}%"
                        except ValueError:
                            pass
                    _show_opp_radar('radar_defensive', "Defensive Radar", def_m,
                                    raw_def_values,
                                    [team_pct[m] for m in def_m], theme.RADAR_DEFENSIVE)

            # Set Piece
            if sp_df_raw is not None and not sp_df_raw.empty and selected_opponent in sp_df_raw.index:
                sp_team_raw = sp_df_raw.loc[selected_opponent]
                sp_team_pct = sp_df_pct.loc[selected_opponent]
                sp_m = [m for m in SET_PIECE_METRICS_RADAR if m in sp_team_raw.index]
                if sp_m:
                    raw_sp_values = [sp_team_raw[m] for m in sp_m]
                    for _pct_name in ['Short Corner %', 'Long Throw %', 'First Contact %']:
                        try:
                            _idx = sp_m.index(_pct_name)
                            raw_sp_values[_idx] = f"{raw_sp_values[_idx]:.0f}%"
                        except ValueError:
                            pass
                    with col4:
                        _show_opp_radar('radar_set_piece', "Set Piece Radar", sp_m,
                                        raw_sp_values,
                                        [sp_team_pct[m] for m in sp_m], theme.RADAR_SET_PIECE)
        else:
            st.warning(f"No radar data available for {selected_opponent}.")

        st.divider()

        # ===================================================================
        # Step 3b: Season Report (parity with Team Analysis)
        # ===================================================================
        if sections.drawing:
            with st.expander("📊 Season Report — performance across 7 dimensions",
                             expanded=False):
                st.caption(
                    "Each row shows every other team in the current league as a grey dot, "
                    f"with **{str(selected_opponent).strip()}** as the green hexagon. "
                    "Values are the team's raw per-match / per-90 numbers."
                )
                # Same cache-key format as Team Analysis (stage 'all'), so the same
                # league+season selection shares one computed entry across both pages.
                _sr_cache_key = app.season_report_cache_key(comp_ids, selected_season_id)
                app.render_season_report_section(
                    season_events_df, season_matches_df, selected_opponent,
                    season_ids=selected_season_id,
                    stage=None,
                    cache_key=_sr_cache_key,
                    on_team_select=_open_team,
                )

        # ===================================================================
        # Step 3c: On-Ball Value & Phases (parity with Team Analysis)
        # ===================================================================
        st.subheader(f"{selected_opponent} — On-Ball Value & Phases")
        _obv_all = app.load_obv_viz_data()
        _opp_obv_id = None
        _prof_full = _obv_all.get('phase_profile')
        if _prof_full is not None:
            _tid_rows = _prof_full.loc[
                _prof_full['teamName'] == selected_opponent, 'teamId'].dropna()
            if len(_tid_rows):
                _opp_obv_id = int(_tid_rows.iloc[0])
        _prof = _prof_full
        if _prof is not None:
            _prof = _prof[(_prof['seasonId'] == selected_season_id)
                          & (_prof['competitionId'].isin(_fig_comp_key))]
        _tseason = _obv_all.get('team_season')
        if _tseason is not None:
            _tseason = _tseason[(_tseason['seasonId'] == selected_season_id)
                                & (_tseason['competitionId'].isin(_fig_comp_key))]

        if _tseason is not None and not _tseason.empty and _opp_obv_id is not None:
            _show_opp_png('obv_categories', pdf_key='obv_categories',
                          payload={'team_season': _tseason,
                                   'team_id': _opp_obv_id})
        else:
            st.caption("Team OBV for this season appears after the next engine rebuild.")

        if _prof is not None and not _prof.empty:
            _show_opp_png('phase_profile', pdf_key='phase_profile',
                          payload={'profile': _prof})
            with st.expander("How phases are defined (v1)"):
                st.markdown(
                    "- **Buildup / Progression / Finishing** — organized-possession "
                    "segments by pitch third; success = advancing a third "
                    "(finishing: shot or box entry)\n"
                    "- **Fast break** — Wyscout counterattack possessions; "
                    "success = shot or box entry\n"
                    "- **Set piece** — corner / free-kick / penalty possessions; "
                    "success = shot or box entry\n"
                    "- Uncontrolled possessions (≤2 events, no shot) are excluded.\n"
                    "- **OBV per phase** — engine action values summed over the phase.")
        else:
            st.caption("Phase profile for this season appears after the next engine rebuild.")

        st.divider()

    # ===================================================================
    # Step 4: Projected Lineup & Formation
    # ===================================================================
    # section "Summary", third (see _lineup_slot above)
    with sections.block('Summary', into=_lineup_slot):
        st.subheader(f"{selected_opponent} — Projected Lineup")

        formation, starting_xi = _get_projected_starting_xi(
            season_events_df, season_matches_df, selected_opponent,
            selected_season_id,
        )
        xi_names = set()  # will be populated with exactly 11 names below

        if starting_xi:
            # Map to exactly 11 formation slots (dedup + constrain)
            from pitch_visualizations import FORMATION_COORDS
            _fkey = formation if formation in FORMATION_COORDS else '4-4-2'
            _fslots = FORMATION_COORDS[_fkey]['positions']
            _mapped_xi = app.map_players_to_formation(starting_xi, _fslots)
            xi_names = {v['name'] for v in _mapped_xi.values()
                        if 'name' in v and v.get('id') is not None}

            col_form, col_subs = st.columns([2, 1])

            with col_form:
                # xi_key pins the 11 players and their slots into the key, in the
                # dict order create_formation_graphic draws them.
                _xi_key = tuple(
                    (str(_pos), str(_info.get('name')), _info.get('id'))
                    for _pos, _info in starting_xi.items()
                )
                _show_opp_png('formation', pdf_key='formation',
                              extra=(formation, _xi_key), payload=starting_xi)

                st.caption("Formation and slots are our own read of where the starters touched the ball in the "
                           "last three matches (most recent counts most): the shape with the ball, so a side "
                           "with a full-back who plays high reads as three at the back.")

            with col_subs:
                st.markdown("**Projected Substitutes**")
                if season_player_minutes is not None and not season_player_minutes.empty:
                    subs_df = _get_projected_subs(
                        season_events_df, season_player_minutes,
                        selected_opponent, xi_names, selected_season_id,
                    )
                    if not subs_df.empty:
                        rename_map = {
                            'playerName': 'Player', 'primaryPosition': 'Position',
                            'totalMinutes': 'Minutes', 'Appearances': 'Apps',
                        }
                        rm = {k: v for k, v in rename_map.items() if k in subs_df.columns}
                        st.dataframe(
                            subs_df.rename(columns=rm),
                            width="stretch", hide_index=True,
                        )
                        pdf_texts['subs'] = subs_df.rename(columns=rm)
                    else:
                        st.caption("No substitute data available.")
                else:
                    st.caption("Player minutes data not available.")
        else:
            st.warning(f"No lineup data available for {selected_opponent}.")

        st.divider()

    # ===================================================================
    # Step 5: Key Players Deep Dive
    # ===================================================================
    # section "Players": the key players
    with sections.block('Players'):
        st.subheader(f"{selected_opponent} — Key Players")

        if season_player_minutes is not None and not season_player_minutes.empty:
            player_stats_df = app.calculate_all_player_stats(
                season_events_df, season_player_minutes,
                season_id=selected_season_id,
            )

            if not player_stats_df.empty:
                player_percentiles_df = app.calculate_player_percentiles_and_scores(
                    player_stats_df, app.POSITION_GROUPS, app.WEIGHTS,
                    app.INVERT_METRICS, min_minutes=90,
                    season_id=selected_season_id,
                )

                key_players = _identify_key_players(
                    player_stats_df, player_percentiles_df,
                    selected_opponent, n=5,
                )

                if key_players:
                    for i, kp in enumerate(key_players):
                        with st.expander(
                            f"**{i+1}. {kp['name']}** — {kp['position']} | "
                            f"{kp['minutes']:.0f} mins",
                            expanded=(i == 0),
                        ):
                            player_pos = kp['position']
                            eligible_groups = [
                                g for g, positions in app.POSITION_GROUPS.items()
                                if player_pos in positions
                            ]

                            if (kp['percentiles_row'] is not None
                                    and not kp['percentiles_row'].empty
                                    and eligible_groups):
                                player_data = kp['percentiles_row']

                                # Find best role
                                best_group = eligible_groups[0]
                                scores = {}
                                for g in eligible_groups:
                                    sc = g + '_Score'
                                    if sc in player_data.columns:
                                        scores[g] = player_data[sc].values[0]
                                if scores:
                                    best_group = max(scores, key=scores.get)

                                metrics = list(
                                    app.WEIGHTS.get(best_group, {}).keys()
                                )
                                metrics = [
                                    m for m in metrics if m in player_data.columns
                                ]

                                if metrics:
                                    col_r, col_a = st.columns([2, 1])

                                    with col_r:
                                        try:
                                            pos_grp = app.POSITION_GROUPS.get(
                                                best_group, [player_pos]
                                            )
                                            all_pos = player_percentiles_df[
                                                player_percentiles_df[
                                                    'primaryPosition'
                                                ].isin(pos_grp)
                                            ]
                                            _show_opp_png(
                                                'player_radar',
                                                pdf_key=f'player_{i}',
                                                extra=(kp['player_id'], player_pos,
                                                       tuple(metrics),
                                                       tuple(eligible_groups)),
                                                payload=(player_data, all_pos,
                                                         player_percentiles_df),
                                            )
                                        except Exception as e:
                                            st.caption(
                                                f"Could not render radar: {e}"
                                            )

                                    with col_a:
                                        st.markdown(f"**Best Role:** {best_group}")

                                        s, w = _get_player_strengths_weaknesses(
                                            player_data, metrics,
                                        )
                                        # Store for PDF
                                        kp['strengths_lines'] = [
                                            f"{m}: {p:.0f}th pct ({r:.2f} p90)"
                                            if r is not None else f"{m}: {p:.0f}th pct"
                                            for m, p, r in s[:5]
                                        ]
                                        kp['weaknesses_lines'] = [
                                            f"{m}: {p:.0f}th pct ({r:.2f} p90)"
                                            if r is not None else f"{m}: {p:.0f}th pct"
                                            for m, p, r in w[:5]
                                        ]
                                        if s:
                                            st.markdown("**Strengths:**")
                                            for met, pct, raw in s[:5]:
                                                rs = (f" ({raw:.2f} p90)"
                                                      if raw is not None else "")
                                                st.markdown(
                                                    f"- :green[{met}] — "
                                                    f"{pct:.0f}th pct{rs}"
                                                )
                                        if w:
                                            st.markdown("**Weaknesses:**")
                                            for met, pct, raw in w[:5]:
                                                rs = (f" ({raw:.2f} p90)"
                                                      if raw is not None else "")
                                                st.markdown(
                                                    f"- :red[{met}] — "
                                                    f"{pct:.0f}th pct{rs}"
                                                )

                                        st.markdown("**Key Stats (per 90):**")
                                        stat_names = [
                                            'Goals', 'npxG', 'Assists',
                                            'xAOP', 'Passes', 'Interceptions',
                                        ]
                                        rows = []
                                        for sn in stat_names:
                                            if sn in player_data.columns:
                                                v = player_data[sn].values[0]
                                                rows.append({
                                                    'Metric': sn,
                                                    'Value': f"{v:.2f}",
                                                })
                                        if rows:
                                            st.dataframe(
                                                pd.DataFrame(rows),
                                                hide_index=True,
                                                width="stretch",
                                            )
                                else:
                                    st.caption(
                                        "No metrics available for this "
                                        "player's position."
                                    )
                            else:
                                st.caption(
                                    "Percentile data not available "
                                    "for this player."
                                )

                    pdf_texts['key_players'] = key_players
                else:
                    st.info("Not enough data to identify key players.")
            else:
                st.warning("Player stats could not be calculated.")
        else:
            st.warning("Player minutes data not available for this season.")

        st.divider()

    # ===================================================================
    # Step 6: Strengths & Weaknesses Synopsis
    # ===================================================================
    # section "Summary", second (see _synopsis_slot above)
    with sections.block('Summary', into=_synopsis_slot):
        st.subheader(f"{selected_opponent} — Strengths & Weaknesses")

        if selected_opponent in stats_df_pct.index:
            strengths, weaknesses, profiles = _generate_team_synopsis(
                stats_df_pct, selected_opponent,
            )

            if profiles:
                st.markdown(f"**Tactical Profile:** {', '.join(profiles)}")

            col_s, col_w = st.columns(2)

            with col_s:
                st.markdown("**Strengths** (65th+ percentile)")
                if strengths:
                    for met, val in strengths:
                        tier = "Elite" if val >= 80 else "Above Average"
                        st.markdown(
                            f"- :green[{met}] — {val:.0f}th pct ({tier})"
                        )
                else:
                    st.caption("No standout strengths identified.")

            with col_w:
                st.markdown("**Weaknesses** (35th- percentile)")
                if weaknesses:
                    for met, val in weaknesses:
                        tier = "Poor" if val <= 20 else "Below Average"
                        st.markdown(
                            f"- :red[{met}] — {val:.0f}th pct ({tier})"
                        )
                else:
                    st.caption("No clear weaknesses identified.")

            pdf_texts['strengths'] = strengths
            pdf_texts['weaknesses'] = weaknesses
            pdf_texts['profiles'] = profiles
        else:
            st.warning("No percentile data available for synopsis.")

        st.divider()

    # ===================================================================
    # Step 7: Set Piece Analysis
    # ===================================================================
    # section "Set pieces"
    with sections.block('Set pieces'):
        st.subheader(f"{selected_opponent} — Set Piece Analysis")

        try:
            set_piece_df = app.calculate_set_piece_metrics(
                season_events_df, season_id=selected_season_id,
            )
        except Exception:
            set_piece_df = pd.DataFrame()

        if not set_piece_df.empty and selected_opponent in set_piece_df.index:
            sp = set_piece_df.loc[selected_opponent]

            sp_data = {
                'Category': [
                    'Corners', 'Free Kicks (Att 3rd)',
                    'Throw-ins (Att 3rd)', 'Total Set Pieces',
                ],
                'xG For': [
                    sp.get('xG from Corners', 0),
                    sp.get('xG from Free Kicks', 0),
                    sp.get('xG from Att Throw-ins', 0),
                    sp.get('xG from Set Pieces', 0),
                ],
                'Goals For': [
                    int(sp.get('Goals from Corners', 0)),
                    int(sp.get('Goals from Free Kicks', 0)),
                    int(sp.get('Goals from Att Throw-ins', 0)),
                    int(sp.get('Goals from Set Pieces', 0)),
                ],
                'xG Conceded': [
                    sp.get('xG Conceded Corners', 0),
                    sp.get('xG Conceded Free Kicks', 0),
                    sp.get('xG Conceded Att Throw-ins', 0),
                    sp.get('xG Conceded Set Pieces', 0),
                ],
                'Goals Conceded': [
                    int(sp.get('Goals Conceded Corners', 0)),
                    int(sp.get('Goals Conceded Free Kicks', 0)),
                    int(sp.get('Goals Conceded Att Throw-ins', 0)),
                    int(sp.get('Goals Conceded Set Pieces', 0)),
                ],
            }
            sp_table = pd.DataFrame(sp_data)
            for c in ['xG For', 'xG Conceded']:
                sp_table[c] = sp_table[c].round(2)
            st.dataframe(sp_table, width="stretch", hide_index=True)
            pdf_texts['set_piece_table'] = sp_table

            col_l, col_r = st.columns(2)
            with col_l:
                try:
                    _show_opp_png('corner_analysis', pdf_key='corner_left',
                                  extra=('left',))
                except Exception as e:
                    st.caption(f"Could not render left corner analysis: {e}")

            with col_r:
                try:
                    _show_opp_png('corner_analysis', pdf_key='corner_right',
                                  extra=('right',))
                except Exception as e:
                    st.caption(f"Could not render right corner analysis: {e}")

            # Set piece scatter plots (league context)
            st.markdown("**Set Piece Efficiency vs League**")

            scatter_pairs = [
                ('xG per Corner', 'Goals per Corner',
                 'Corner Attacking Efficiency'),
                ('xG Conceded per Corner', 'Goals Conceded per Corner',
                 'Corner Defensive Vulnerability'),
                ('xG from Att Throw-ins', 'Goals from Att Throw-ins',
                 'Attacking 3rd Throw-in Efficiency'),
                ('Long Throws', 'xG from Att Throw-ins',
                 'Long Throws vs Throw-in xG'),
            ]

            for pair_idx in range(0, len(scatter_pairs), 2):
                cols = st.columns(2)
                for ci, col in enumerate(cols):
                    si = pair_idx + ci
                    if si >= len(scatter_pairs):
                        break
                    x_met, y_met, scatter_title = scatter_pairs[si]
                    with col:
                        try:
                            # team=None: this scatter plots the whole league and
                            # highlights nobody, so the opponent is not one of its
                            # inputs — keying on it would just duplicate the entry
                            # per opponent. The numbers ride in the key instead.
                            _show_opp_png(
                                'sp_scatter', pdf_key=f'sp_scatter_{si}',
                                extra=(x_met, y_met, scatter_title,
                                       app._plot_values_key(set_piece_df,
                                                            (x_met, y_met))),
                                payload=set_piece_df, team=None, _team_set=True)
                        except Exception as e:
                            st.caption(f"Could not render {scatter_title}: {e}")

        else:
            st.info("No set piece data available.")

        st.divider()

    # ===================================================================
    # Step 8: Season Form & Shot Maps
    # ===================================================================
    # section "Form & shots"
    with sections.block('Form & shots'):
        st.subheader(f"{selected_opponent} — Season Form & Shot Maps")

        form_results = _get_team_recent_form(
            season_matches_df, selected_opponent, selected_season_id, n=5,
        )

        if form_results:
            form_str = ' '.join(
                f":{'green' if r['result'] == 'W' else 'red' if r['result'] == 'L' else 'gray'}[{r['result']}]"
                for r in form_results
            )
            st.markdown(f"**Last {len(form_results)} results:** {form_str}")

            ft = pd.DataFrame(form_results)[
                ['date', 'opponent', 'score', 'result', 'home_away']
            ]
            ft.columns = ['Date', 'Opponent', 'Score', 'Result', 'H/A']
            ft['Date'] = pd.to_datetime(ft['Date']).dt.strftime('%d %b %Y')
            st.dataframe(ft, width="stretch", hide_index=True)
            pdf_texts['form_results'] = form_results

        # xG history
        try:
            # Both frames are underscore-prefixed inside, so scope_key is the only
            # thing that makes this cache follow the scope — without it the first
            # league to render wins and every later one is served ITS xG history.
            #
            # The key is the LEAGUE only, not the (season, comp, stage) triple
            # Team Analysis passes: what arrives here is filter_by_league(...) with
            # no season or stage filter (see app.py's opp_events/opp_matches), so
            # this frame spans every season of the selected league. Keying it by
            # season would split one frame across N identical entries and imply a
            # season-sensitivity the data does not have.
            xg_hist = app.calculate_xg_history_data(
                raw_events_df, matches_summary_df,
                scope_key=('opposition_all_seasons', _fig_comp_key),
            )
            if not xg_hist.empty:
                _pdf_png('xg_history', 'xg_history', payload=xg_hist)
                if sections.drawing:
                    _ev = st.plotly_chart(ti.plotly_rolling_xg(xg_hist, selected_opponent, matches_summary_df),
                                          use_container_width=True, key='opp_rolling_xg', on_select='rerun',
                                          selection_mode='points', config=app._PLOTLY_CFG, theme=None)
                    app.open_match_from_selection(_ev)
        except Exception as e:
            st.caption(f"Could not render xG history: {e}")

        # Shot maps
        # Full width, stacked (parity with Team Analysis): the half-pitch locks its
        # aspect, so in a half-width column it rendered a few hundred px tall.
        if True:
            st.markdown("**Shots For**")
            try:
                _pdf_png('season_shotmap_for', 'shotmap_for')
                if sections.drawing:
                    _ev = st.plotly_chart(ti.plotly_season_shot_map(season_events_df, season_matches_df, selected_opponent, 'for', height=context_bar.pitch_height()),
                                          use_container_width=True, key='opp_shots_for', on_select='rerun',
                                          selection_mode='points', config=app._PLOTLY_CFG, theme=None)
                    app.open_match_from_selection(_ev)
            except Exception as e:
                st.caption(f"Could not render shot map: {e}")

        if True:
            st.markdown("**Shots Conceded**")
            try:
                _pdf_png('season_shotmap_against', 'shotmap_against')
                if sections.drawing:
                    _ev = st.plotly_chart(ti.plotly_season_shot_map(season_events_df, season_matches_df, selected_opponent, 'against', height=context_bar.pitch_height()),
                                          use_container_width=True, key='opp_shots_against', on_select='rerun',
                                          selection_mode='points', config=app._PLOTLY_CFG, theme=None)
                    app.open_match_from_selection(_ev)
            except Exception as e:
                st.caption(f"Could not render shots against map: {e}")

        st.divider()

    # ===================================================================
    # Step 8b: Tactical Zone Analysis (Wyscout-style)
    # ===================================================================
    # section "Tactics"
    with sections.block('Tactics'):
        st.subheader(f"{selected_opponent} — Tactical Zone Analysis")

        # Average Player Positions (season) — restricted to projected XI (exactly 11)
        st.markdown("**Average Player Positions (Season)**")
        try:
            _show_opp_png('avg_positions', pdf_key='avg_positions',
                          extra=(tuple(sorted(xi_names)) if xi_names else None,))
        except Exception as e:
            st.caption(f"Could not render average positions: {e}")

        # Defensive Structure
        st.markdown("**Defensive Structure**")
        try:
            _show_opp_png('defensive_structure', pdf_key='defensive_structure')
        except Exception as e:
            st.caption(f"Could not render defensive structure: {e}")

        # Recovery / Loss zone heatmaps side by side
        col_rz, col_lz = st.columns(2)
        with col_rz:
            st.markdown("**Recovery Zones vs League**")
            try:
                _show_opp_png('zone_heatmap', pdf_key='zone_recovery',
                              extra=('recovery',))
            except Exception as e:
                st.caption(f"Could not render: {e}")

        with col_lz:
            st.markdown("**Loss Zones vs League**")
            try:
                _show_opp_png('zone_heatmap', pdf_key='zone_loss',
                              extra=('loss',))
            except Exception as e:
                st.caption(f"Could not render: {e}")

        # Passing Network (Season) — parity with Team Analysis
        st.markdown("**Passing Network (Season)**")
        try:
            _np_payload = None
            _np_pairs = _obv_all.get('pairs')
            if _np_pairs is not None and _opp_obv_id is not None:
                _np_pairs = _np_pairs[
                    (_np_pairs['seasonId'] == selected_season_id)
                    & (_np_pairs['competitionId'].isin(_fig_comp_key))
                    & (_np_pairs['teamId'] == _opp_obv_id)]
                if not _np_pairs.empty:
                    _np_payload = {'pairs': _np_pairs}
            _pdf_png('passing_network', 'passing_network', payload=_np_payload)
            if sections.drawing:
                _net = app.cached_passing_network(_fig_season_key, _fig_comp_key, '', selected_opponent,
                                                  app.FIGURE_CACHE_VERSION, season_events_df,
                                                  _np_payload['pairs'] if _np_payload else None)
                _ev = st.plotly_chart(ti.plotly_passing_network(_net, selected_opponent, height=context_bar.pitch_height()), use_container_width=True,
                                      key='opp_passnet', on_select='rerun', selection_mode='points', config=app._PLOTLY_CFG, theme=None)
                app.open_profile_from_selection(_ev, selected_season_id)
        except Exception as e:
            st.caption(f"Could not render passing network: {e}")

        # Shot Assists + Dribbles in Final Third
        st.markdown("**Shot Assists & Dribbles in Final Third**")
        try:
            _show_opp_png('shot_assists', pdf_key='shot_assists_dribbles')
        except Exception as e:
            st.caption(f"Could not render shot assists & dribbles: {e}")

        st.divider()

    # ===================================================================
    # Step 9: Key Takeaways
    # ===================================================================
    # section "Summary", first (see _takeaways_slot above)
    with sections.block('Summary', into=_takeaways_slot):
        st.subheader("Key Takeaways")

        takeaways = _generate_key_takeaways(
            selected_opponent, strengths, weaknesses, profiles,
            form_results, key_players, set_piece_df if not set_piece_df.empty else None,
            stats_df_pct,
            has_matches=_club_has_match(season_matches_df, selected_opponent),
        )

        for t in takeaways:
            st.markdown(f"- {t}")

        pdf_texts['takeaways'] = takeaways

        st.divider()

    # The PDF button sits beside the section row, so the report can be built
    # from any section. It builds every figure this run did not (_pdf_only).
    with _pdf_col:
        # ===================================================================
        # Step 10: PDF Download
        # ===================================================================
        gw = fixture_info['gameweek'] if fixture_info else '?'
        m_date = (
            fixture_info['date'].strftime('%d %b %Y')
            if fixture_info and pd.notna(fixture_info.get('date'))
            else datetime.date.today().strftime('%d %b %Y')
        )

        if st.button("Generate PDF Report", type="primary", width="stretch"):
            try:
                from generate_pdf import generate_opposition_report_pdf

                with st.spinner("Generating PDF..."):
                    _build_pdf_only_figures()
                    pdf_bytes = generate_opposition_report_pdf(
                        opponent_name=selected_opponent,
                        match_date=m_date,
                        gameweek=gw,
                        figures=pdf_figures,
                        texts=pdf_texts,
                    )

                fname = (
                    f"Opposition_Report_"
                    f"{selected_opponent.replace(' ', '_')}_GW{gw}.pdf"
                )
                st.download_button(
                    label="Download PDF Report",
                    data=pdf_bytes,
                    file_name=fname,
                    mime="application/pdf",
                    width="stretch",
                )
            except ImportError:
                st.warning("PDF generation not available (fpdf2 not installed).")
            except Exception as e:
                st.error(f"PDF generation failed: {e}")
    _summary_loading.empty()
