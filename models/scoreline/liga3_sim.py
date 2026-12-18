"""Liga 3's season format, simulated: the table rules and the chained phases.

Pure numpy / dicts (no pandas, no files), so the nightly simulation
(simulate_season.py) and the backtest (build_promotion_backtest.py) run the
SAME code on today's season and on a past one.

TABLE RULES (`rank_teams`). Clubs level on points are separated, in order, by
  1. points in the matches between them,
  2. goal difference in the matches between them,
  3. overall goal difference, 4. matches won, 5. goals scored,
then by lot. Source: the classification note on the FPF results tables as
quoted by Wikipedia's season pages (the FPF regulation PDF refuses automated
download; 2026-12). The head-to-head figures are computed ONCE over all the
level clubs, not re-computed among those still level. Until 2026-12 every
simulated table was sorted by points, goal difference, goals scored, and an
exact tie fell to the order of the club list.

FORMAT (two séries of ten since 2023/24). First phase: double round robin in
each série. Top 4 of each -> promotion series (8 clubs, points from zero):
1st and 2nd go up, 3rd plays a play-off against Liga 2's 16th. Bottom 6 of
each série -> its maintenance series, starting on the FPF bonus points; the
bottom 2 of each go down.
Checked 2026-12-18 against the FPF's own format notice ("LIGA 3 FORMATO
ÉPOCA 2024/2025", points 7-19): the phases, the places, the play-off (3rd
against the II Liga's antepenultimate club) and the bonus table with its
three exceptions all agree with this file. That notice does NOT list the
tiebreak criteria (point 3 refers to the competition regulation), so the
TABLE RULES above still rest on the secondary source.

The play-off itself is NOT simulated: we have no Liga 2 data to rate the
opponent. The 3rd place is reported as "play-off place", separate from the
two direct promotion places.

STRENGTH UNCERTAINTY. `samplers` is a list of ScorelineSampler, one per
parameter draw (season_sim.parameter_draws). Simulated season i uses ONE of
them for every fixture, so a club that the matches so far have flattered is
weaker in a share of the seasons rather than in none. One sampler = the old
behaviour (every season from the point estimate).
"""
from itertools import product

import numpy as np

from .season_sim import sample_scores

PROMO_FROM_SERIE = 4        # top 4 of each série reach the promotion series
PROMOTED_DIRECT = 2         # 1st and 2nd of the promotion series
PLAYOFF_PLACE = 3           # 3rd: play-off against Liga 2's 16th
RELEGATED_PER_MAINT = 2     # bottom 2 of each maintenance series


def empty_table(teams):
    """(pts, gd, gf, wins) dicts at zero."""
    return ({t: 0 for t in teams}, {t: 0 for t in teams},
            {t: 0 for t in teams}, {t: 0 for t in teams})


def add_result(home, away, hg, ag, pts, gd, gf, wins, results):
    """One result into the table dicts and the head-to-head record."""
    gf[home] += hg
    gf[away] += ag
    gd[home] += hg - ag
    gd[away] += ag - hg
    if hg > ag:
        pts[home] += 3
        wins[home] += 1
    elif hg < ag:
        pts[away] += 3
        wins[away] += 1
    else:
        pts[home] += 1
        pts[away] += 1
    results[(home, away)] = (hg, ag)


def table_from_results(teams, results):
    """(pts, gd, gf, wins) of ``teams`` from {(home, away): (hg, ag)}."""
    pts, gd, gf, wins = empty_table(teams)
    seen = {}
    for (h, a), (x, y) in results.items():
        if h in pts and a in pts:
            add_result(h, a, int(x), int(y), pts, gd, gf, wins, seen)
    return pts, gd, gf, wins


def rank_teams(teams, pts, gd, gf, wins, results, rng=None):
    """``teams`` in table order under the rules in the module docstring.
    ``results``: {(home, away): (home goals, away goals)} of the matches
    played in THIS table. ``rng``: draws the lot for clubs level on every
    criterion; None keeps their order in ``teams`` (a deterministic table
    for display)."""
    by_pts = {}
    for t in teams:
        by_pts.setdefault(pts[t], []).append(t)
    out = []
    for p in sorted(by_pts, reverse=True):
        level = by_pts[p]
        if len(level) > 1:
            hp = {t: 0 for t in level}
            hd = {t: 0 for t in level}
            for a in level:
                for b in level:
                    if a == b:
                        continue
                    r = results.get((a, b))      # a at home to b
                    if r is None:
                        continue
                    x, y = r
                    hd[a] += x - y
                    hd[b] += y - x
                    if x > y:
                        hp[a] += 3
                    elif x < y:
                        hp[b] += 3
                    else:
                        hp[a] += 1
                        hp[b] += 1
            lot = {t: (rng.random() if rng is not None else 0.0) for t in level}
            level = sorted(level, key=lambda t: (hp[t], hd[t], gd[t], wins[t], gf[t], lot[t]),
                           reverse=True)
        out.extend(level)
    return out


def rank_by_goal_difference(teams, pts, gd, gf, wins=None, results=None, rng=None):
    """The table order used until 2026-12 (points, goal difference, goals
    scored, then list order). Kept for the backtest's before / after."""
    return sorted(teams, key=lambda t: (pts[t], gd[t], gf[t]), reverse=True)


def _play(fixtures, cum_rows, rng, pts, gd, gf, wins, results):
    if not fixtures:
        return
    hg, ag = sample_scores(cum_rows, rng.random(len(fixtures)))
    for (h, a), x, y in zip(fixtures, hg.tolist(), ag.tolist()):
        add_result(h, a, x, y, pts, gd, gf, wins, results)


def double_round_robin(teams):
    return [(h, a) for h, a in product(teams, teams) if h != a]


def sampler_for(samplers, i, n_sims):
    """The parameter draw simulated season ``i`` of ``n_sims`` uses: the
    seasons are split into equal runs, one per draw."""
    return samplers[min(i * len(samplers) // max(n_sims, 1), len(samplers) - 1)]


def maintenance_bonus(pos, pts):
    """FPF bonus a club carries into the maintenance series from its
    first-phase position (5-10) and points."""
    by_pos = {5: 6, 6: 5, 7: 4, 8: 3, 9: 2, 10: 1}
    if pos < 5 or pts < 10:
        return 0
    if pts <= 14:
        return by_pos.get(pos, 0)
    for limit, bonus in ((15, 0), (20, 1), (25, 2), (30, 3)):
        if pts < limit:
            return by_pos.get(pos, 0) + bonus
    return by_pos.get(pos, 0) + 4


def simulate_group(teams, played, start_pts, samplers, n_sims, seed=42, rank=rank_teams):
    """One group already under way (a second-phase series): draw its
    remaining fixtures ``n_sims`` times. ``played``: {(home, away): (hg, ag)}
    of this group's matches so far; ``start_pts``: bonus points per club
    (added to the points, not part of any head-to-head). Returns
    {'pos': {team: counts per place}, 'pts_sum': {team: total points},
    'remaining': fixtures}."""
    teams = list(teams)
    remaining = [f for f in double_round_robin(teams) if f not in played]
    pts0, gd0, gf0, w0 = table_from_results(teams, played)
    for t in teams:
        pts0[t] += int(start_pts.get(t, 0))
    rows = {}
    pos = {t: np.zeros(len(teams), dtype=int) for t in teams}
    pts_sum = {t: 0 for t in teams}
    rng = np.random.default_rng(seed)
    for i in range(n_sims):
        sm = sampler_for(samplers, i, n_sims)
        cum = rows.get(id(sm))
        if cum is None:
            cum = rows[id(sm)] = sm.rows(remaining)
        pts, gd, gf, wins, res = dict(pts0), dict(gd0), dict(gf0), dict(w0), dict(played)
        _play(remaining, cum, rng, pts, gd, gf, wins, res)
        for place, t in enumerate(rank(teams, pts, gd, gf, wins, res, rng)):
            pos[t][place] += 1
        for t in teams:
            pts_sum[t] += pts[t]
    return {'pos': pos, 'pts_sum': pts_sum, 'remaining': remaining}


def simulate_first_phase(series, played, samplers, n_sims, seed=42, rank=rank_teams,
                         keep_points=False):
    """The whole season from inside the first phase.

    ``series``: {name: [10 clubs]}; ``played``: {name: {(home, away):
    (hg, ag)}} of the first-phase matches so far. Per simulated season: the
    remaining série fixtures, then the promotion series and both maintenance
    series, each ranked by ``rank``. Returns, per club, counts over the
    ``n_sims`` seasons:
      pos[name][team]  first-phase place counts
      reach_promo      reached the promotion series
      promoted         1st or 2nd of the promotion series
      playoff_place    3rd of the promotion series
      relegated        bottom 2 of a maintenance series
      pts_sum          first-phase points, summed
      points[team]     (keep_points) the first-phase points of every season
    """
    names = list(series)
    all_teams = [t for n in names for t in series[n]]
    start, remaining, rows = {}, {}, {}
    for n in names:
        start[n] = table_from_results(series[n], played.get(n, {}))
        remaining[n] = [f for f in double_round_robin(series[n]) if f not in played.get(n, {})]
    out = {
        'pos': {n: {t: np.zeros(len(series[n]), dtype=int) for t in series[n]} for n in names},
        'reach_promo': {t: 0 for t in all_teams}, 'promoted': {t: 0 for t in all_teams},
        'playoff_place': {t: 0 for t in all_teams}, 'relegated': {t: 0 for t in all_teams},
        'pts_sum': {t: 0 for t in all_teams}, 'remaining': remaining,
    }
    if keep_points:
        out['points'] = {t: np.zeros(n_sims, dtype=int) for t in all_teams}
    rng = np.random.default_rng(seed)
    for i in range(n_sims):
        sm = sampler_for(samplers, i, n_sims)
        final, final_pts = {}, {}
        for n in names:
            key = (id(sm), n)
            cum = rows.get(key)
            if cum is None:
                cum = rows[key] = sm.rows(remaining[n])
            pts, gd, gf, wins = (dict(d) for d in start[n])
            res = dict(played.get(n, {}))
            _play(remaining[n], cum, rng, pts, gd, gf, wins, res)
            order = rank(series[n], pts, gd, gf, wins, res, rng)
            for place, t in enumerate(order):
                out['pos'][n][t][place] += 1
                out['pts_sum'][t] += pts[t]
                if keep_points:
                    out['points'][t][i] = pts[t]
            final[n], final_pts[n] = order, pts

        # promotion series: top 4 of each série, points from zero
        promo = [t for n in names for t in final[n][:PROMO_FROM_SERIE]]
        for t in promo:
            out['reach_promo'][t] += 1
        fx = double_round_robin(promo)
        pts, gd, gf, wins = empty_table(promo)
        res = {}
        _play(fx, sm.rows(fx), rng, pts, gd, gf, wins, res)
        order = rank(promo, pts, gd, gf, wins, res, rng)
        for t in order[:PROMOTED_DIRECT]:
            out['promoted'][t] += 1
        out['playoff_place'][order[PLAYOFF_PLACE - 1]] += 1

        # maintenance series: the other six of each série, on their bonus
        for n in names:
            maint = final[n][PROMO_FROM_SERIE:]
            fx = double_round_robin(maint)
            pts, gd, gf, wins = empty_table(maint)
            for place, t in enumerate(maint, start=PROMO_FROM_SERIE + 1):
                pts[t] = maintenance_bonus(place, final_pts[n][t])
            res = {}
            _play(fx, sm.rows(fx), rng, pts, gd, gf, wins, res)
            for t in rank(maint, pts, gd, gf, wins, res, rng)[-RELEGATED_PER_MAINT:]:
                out['relegated'][t] += 1
    return out
