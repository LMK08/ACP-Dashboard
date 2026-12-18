"""Backtest of the Liga 3 season simulation on past seasons.

    python models/scoreline/build_promotion_backtest.py [--sims 2000] [--draws 200]

For every past season played in today's format (two séries of ten: 2023/24
on) and at four points of its first phase (before the first match, and after
a quarter, a half and three quarters of the série matches), the model is
fitted only on matches played on an EARLIER DAY than that point and the rest of the season is
simulated three ways:

  old        one fit, tables by points / goal difference / goals scored
             (the simulation as it ran until 2026-12)
  tiebreak   one fit, the regulation's head-to-head order (liga3_sim.rank_teams)
  draws      the same order, team strengths re-drawn per simulated season
             (season_sim.parameter_draws)

and scored against what happened: who reached the promotion series, who
finished in its top two, who finished third, who went down, and each club's
final first-phase points. Writes promotion_backtest.json next to this file.

Honest limits, printed in the file: three seasons (60 club-seasons, 6
promotions, 12 relegations); the four points of one season are not
independent, so the interval of a difference resamples whole club-seasons;
the model's settings (time decay, shrinkage, goals / xG blend) were tuned by
build_dc.py on all seasons, these included (the same for all three ways).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DASH = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, DASH)

from league_config import SEASON_YEAR  # noqa: E402
from models.scoreline import liga3_sim, season_sim  # noqa: E402
from models.scoreline.dixon_coles import DixonColes, attach_xg, matches_from_summary  # noqa: E402
from models.scoreline.season_sim import ScorelineSampler  # noqa: E402

LIGA3 = 43324
FRACTIONS = (0.0, 0.25, 0.5, 0.75)
OUTCOMES = ('reach_promo', 'promoted', 'playoff_place', 'relegated')
OUT = os.path.join(HERE, 'promotion_backtest.json')


def _components(pairs):
    """Groups of clubs that played each other."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in pairs:
        parent[find(a)] = find(b)
    groups = {}
    for x in list(parent):
        groups.setdefault(find(x), []).append(x)
    return [sorted(g) for g in sorted(groups.values(), key=lambda g: sorted(g)[0])]


def _results(df):
    return {(h, a): (int(x), int(y)) for h, a, x, y in zip(df['home'], df['away'], df['hg'], df['ag'])}


def season_truth(season):
    """What happened in one finished season, by the format's own rules.
    ``season``: the season's matches (home, away, hg, ag, date, round)."""
    rounds = season.groupby('round').size().sort_values(ascending=False)
    if len(rounds) != 3:
        return None
    first = season[season['round'] == rounds.index[0]]
    series = _components(zip(first['home'], first['away']))
    if [len(s) for s in series] != [10, 10] or len(first) != 180:
        return None
    second = season[season['round'] != rounds.index[0]]
    groups = _components(zip(second['home'], second['away']))
    promo = next((g for g in groups if len(g) == 8), None)
    maint = [g for g in groups if len(g) == 6]
    if promo is None or len(maint) != 2:
        return None
    if len(second) != 56 + 2 * 30:      # the second phase must be finished too
        return None
    truth = {t: dict.fromkeys(OUTCOMES, 0) for s in series for t in s}
    first_pos, first_pts = {}, {}
    for s in series:
        res = _results(first)
        tab = liga3_sim.table_from_results(s, res)
        for place, t in enumerate(liga3_sim.rank_teams(s, *tab, res), start=1):
            first_pos[t], first_pts[t] = place, tab[0][t]
    for t in promo:
        truth[t]['reach_promo'] = 1
    res = _results(second)
    tab = liga3_sim.table_from_results(promo, res)
    order = liga3_sim.rank_teams(promo, *tab, res)
    for t in order[:2]:
        truth[t]['promoted'] = 1
    truth[order[2]]['playoff_place'] = 1
    for g in maint:
        pts, gd, gf, wins = liga3_sim.table_from_results(g, res)
        for t in g:
            pts[t] += liga3_sim.maintenance_bonus(first_pos[t], first_pts[t])
        for t in liga3_sim.rank_teams(g, pts, gd, gf, wins, res)[-2:]:
            truth[t]['relegated'] = 1
    return {'series': {f'Série {i + 1}': s for i, s in enumerate(series)},
            'first': first.sort_values('date'), 'truth': truth, 'first_pts': first_pts,
            'promo_order': order}


def _probs(sim, n_sims):
    return {k: {t: sim[k][t] / n_sims for t in sim[k]} for k in OUTCOMES}


def run(sims=2000, draws=200, seed=7):
    ms = pd.read_parquet(os.path.join(DASH, 'matches_summary.parquet'))
    matches = matches_from_summary(ms)
    ev = os.path.join(DASH, 'raw_events.parquet')
    if os.path.exists(ev):
        matches = attach_xg(matches, ev)
    rounds = ms.set_index('matchId')['roundId']
    matches = matches.assign(round=matches['match_id'].map(rounds))
    committed = DixonColes.load(season_sim.PARAMS_PATH)
    rows = []
    seasons = []
    for sid in sorted(matches.loc[matches['league'] == LIGA3, 'season_id'].unique(),
                      key=lambda s: SEASON_YEAR.get(int(s), 0)):
        season = matches[matches['season_id'] == sid]
        truth = season_truth(season)
        if truth is None:
            continue
        label = f"{SEASON_YEAR[int(sid)]}/{str(SEASON_YEAR[int(sid)] + 1)[2:]}"
        seasons.append(label)
        first = truth['first']
        for frac in FRACTIONS:
            n_played = int(round(frac * len(first)))
            # known = everything played on an EARLIER DAY than the next
            # first-phase match (a 15:00 result never informs a 17:00 match)
            asof = pd.Timestamp(first['date'].iloc[n_played]).normalize()
            known = first[first['date'] < asof]
            played = {name: _results(known[known['home'].isin(s)]) for name, s in truth['series'].items()}
            fit_kw = dict(asof=asof, xi=committed.xi, l2=committed.l2, mix=committed.mix, prior=committed.prior)
            point = [ScorelineSampler(DixonColes.fit(matches, **fit_kw), LIGA3)]
            rng = np.random.default_rng(seed)
            many = [ScorelineSampler(DixonColes.fit(matches, weight_mult=rng.exponential(1.0, len(matches)),
                                                    **fit_kw), LIGA3) for _ in range(draws)]
            ways = {
                'old': (point, liga3_sim.rank_by_goal_difference),
                'tiebreak': (point, liga3_sim.rank_teams),
                'draws': (many, liga3_sim.rank_teams),
            }
            for way, (samplers, rank) in ways.items():
                sim = liga3_sim.simulate_first_phase(truth['series'], played, samplers, sims, seed=42,
                                                     rank=rank, keep_points=True)
                p = _probs(sim, sims)
                for t in truth['truth']:
                    pts = np.sort(sim['points'][t])
                    actual = truth['first_pts'][t]
                    row = {'season': label, 'frac': frac, 'way': way, 'team': t,
                           'pts_actual': actual, 'pts_mean': float(pts.mean()), 'pts_sd': float(pts.std())}
                    for lvl in (50, 80, 90):
                        lo, hi = np.quantile(pts, [(100 - lvl) / 200, 1 - (100 - lvl) / 200])
                        row[f'in{lvl}'] = int(lo <= actual <= hi)
                    for k in OUTCOMES:
                        row[f'p_{k}'] = p[k][t]
                        row[f'y_{k}'] = truth['truth'][t][k]
                    rows.append(row)
            print(f"  {label} after {len(known):3d} matches (as of {pd.Timestamp(asof).date()}) done", flush=True)
    return pd.DataFrame(rows), seasons


def score(df, sims):
    """Brier and log loss per way x outcome, points-interval coverage, and
    the draws - tiebreak Brier difference with a club-season bootstrap."""
    eps = 0.5 / sims
    out = {'by_way': {}, 'difference_draws_minus_tiebreak': {}}
    for way, g in df.groupby('way'):
        d = {'n': int(len(g))}
        for k in OUTCOMES:
            p, y = g[f'p_{k}'].to_numpy(), g[f'y_{k}'].to_numpy()
            pc = np.clip(p, eps, 1 - eps)
            d[k] = {'brier': float(np.mean((p - y) ** 2)),
                    'log_loss': float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))),
                    'events': int(y.sum()),
                    'sure_and_wrong': int(((p < 0.02) & (y == 1)).sum() + ((p > 0.98) & (y == 0)).sum()),
                    'sure': int(((p < 0.02) | (p > 0.98)).sum())}
        d['points'] = {f'in{l}': float(g[f'in{l}'].mean()) for l in (50, 80, 90)}
        d['points']['mae'] = float((g['pts_mean'] - g['pts_actual']).abs().mean())
        d['points']['sd_mean'] = float(g['pts_sd'].mean())
        out['by_way'][way] = d
    a = df[df['way'] == 'draws'].set_index(['season', 'frac', 'team'])
    b = df[df['way'] == 'tiebreak'].set_index(['season', 'frac', 'team']).loc[a.index]
    units = a.index.droplevel('frac').unique()
    unit_of = a.index.droplevel('frac')
    rng = np.random.default_rng(1)
    for k in OUTCOMES:
        diff = pd.Series(((a[f'p_{k}'] - a[f'y_{k}']) ** 2 - (b[f'p_{k}'] - b[f'y_{k}']) ** 2).to_numpy(),
                         index=unit_of)
        per_unit = diff.groupby(level=[0, 1]).sum()
        n_rows = len(diff)
        boots = [per_unit.iloc[rng.integers(0, len(per_unit), len(per_unit))].sum() / n_rows
                 for _ in range(4000)]
        out['difference_draws_minus_tiebreak'][k] = {
            'brier_diff': float(diff.mean()),
            'ci95': [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
            'club_seasons': int(len(units))}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--sims', type=int, default=2000)
    ap.add_argument('--draws', type=int, default=200)
    ap.add_argument('--out', default=OUT)
    args = ap.parse_args(argv)
    df, seasons = run(sims=args.sims, draws=args.draws)
    res = score(df, args.sims)
    res.update({'seasons': seasons, 'fractions': list(FRACTIONS), 'sims': args.sims, 'draws': args.draws,
                'limits': ('three seasons; the four points of a season are not independent; the model '
                           'settings were tuned on all seasons, these included')})
    with open(args.out, 'w') as f:
        json.dump(res, f, indent=1)
    df.to_parquet(os.path.splitext(args.out)[0] + '_rows.parquet', index=False)
    for way in ('old', 'tiebreak', 'draws'):
        d = res['by_way'][way]
        print(f"\n{way}: points in 50/80/90% interval = {d['points']['in50']:.2f}/{d['points']['in80']:.2f}/"
              f"{d['points']['in90']:.2f}, mean sd {d['points']['sd_mean']:.2f}, MAE {d['points']['mae']:.2f}")
        for k in OUTCOMES:
            print(f"   {k:14s} Brier {d[k]['brier']:.4f}  log loss {d[k]['log_loss']:.4f}  "
                  f"sure {d[k]['sure']:3d} (wrong {d[k]['sure_and_wrong']})  events {d[k]['events']}")
    print("\ndraws - tiebreak (negative = draws better):")
    for k, v in res['difference_draws_minus_tiebreak'].items():
        print(f"   {k:14s} {v['brier_diff']:+.4f}  95% [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")
    return res


if __name__ == '__main__':
    main()
