"""Liga 3 table rules and chained season simulation (models/scoreline/liga3_sim.py)."""
import os
import sys

import numpy as np
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.scoreline import liga3_sim as L  # noqa: E402
from models.scoreline import season_sim  # noqa: E402
from models.scoreline.dixon_coles import DixonColes  # noqa: E402
from models.scoreline.season_sim import ScorelineSampler  # noqa: E402


def _rank(teams, results, rng=None, bonus=None):
    pts, gd, gf, wins = L.table_from_results(teams, results)
    for t, b in (bonus or {}).items():
        pts[t] += b
    return L.rank_teams(teams, pts, gd, gf, wins, results, rng)


def test_head_to_head_beats_goal_difference():
    # A and B level on 6 points; B has the far better goal difference,
    # A won the one match between them.
    res = {('A', 'B'): (1, 0), ('B', 'C'): (6, 0), ('A', 'C'): (1, 0), ('B', 'D'): (5, 0), ('D', 'A'): (2, 0)}
    teams = ['A', 'B', 'C', 'D']
    pts, gd, gf, wins = L.table_from_results(teams, res)
    assert pts['A'] == pts['B'] == 6 and gd['B'] > gd['A']
    assert _rank(teams, res)[:2] == ['A', 'B']
    assert L.rank_by_goal_difference(teams, pts, gd, gf)[:2] == ['B', 'A']


def test_head_to_head_goal_difference_then_overall():
    # two legs, a win each: 2-0 and 0-1 -> A ahead on head-to-head goals
    res = {('A', 'B'): (2, 0), ('B', 'A'): (1, 0), ('B', 'C'): (9, 0), ('A', 'C'): (1, 0)}
    assert _rank(['B', 'A', 'C'], res)[:2] == ['A', 'B']
    # level in the matches between them too -> overall goal difference
    res = {('A', 'B'): (1, 0), ('B', 'A'): (1, 0), ('B', 'C'): (9, 0), ('A', 'C'): (1, 0)}
    assert _rank(['A', 'B', 'C'], res)[:2] == ['B', 'A']


def test_three_level_clubs_use_the_matches_among_the_three():
    # A, B, C level on 6. Among the three: A 6 points, B 3, C 0.
    # C has by far the best overall goal difference.
    res = {('A', 'B'): (1, 0), ('A', 'C'): (1, 0), ('B', 'C'): (1, 0),
           ('B', 'D'): (1, 0), ('C', 'D'): (9, 0), ('C', 'E'): (9, 0)}
    pts, gd, gf, wins = L.table_from_results(['A', 'B', 'C', 'D', 'E'], res)
    assert pts['A'] == pts['B'] == pts['C'] == 6 and gd['C'] > gd['A']
    assert L.rank_teams(['C', 'B', 'A', 'D', 'E'], pts, gd, gf, wins, res)[:3] == ['A', 'B', 'C']
    assert L.rank_by_goal_difference(['C', 'B', 'A', 'D', 'E'], pts, gd, gf)[0] == 'C'


def test_bonus_points_count_for_the_order_but_not_for_head_to_head():
    res = {('A', 'B'): (0, 1)}
    assert _rank(['A', 'B'], res) == ['B', 'A']
    assert _rank(['A', 'B'], res, bonus={'A': 3}) == ['B', 'A']     # level on 3: B won the match
    assert _rank(['A', 'B'], res, bonus={'A': 4}) == ['A', 'B']


def test_full_tie_is_list_order_without_rng_and_a_fair_lot_with_one():
    teams = ['A', 'B']
    res = {('A', 'B'): (1, 1), ('B', 'A'): (1, 1)}
    assert _rank(teams, res) == ['A', 'B']
    rng = np.random.default_rng(0)
    first = [_rank(teams, res, rng)[0] for _ in range(2000)]
    assert 0.45 < first.count('A') / 2000 < 0.55


def test_maintenance_bonus_matches_the_fpf_table():
    # Wikipedia's 2025/26 list: 5th 9 / 8, 6th 8 / 7, 7th 6, 8th 5 / 4, 9th 3 / 2, 10th 1
    assert [L.maintenance_bonus(p, q) for p, q in
            ((5, 27), (5, 22), (6, 26), (6, 21), (7, 20), (8, 20), (8, 16), (9, 15), (9, 12), (10, 11))] \
        == [9, 8, 8, 7, 6, 5, 4, 3, 2, 1]
    assert L.maintenance_bonus(7, 9) == 0 and L.maintenance_bonus(4, 30) == 0
    assert L.maintenance_bonus(5, 31) == 10


def _toy_model(teams, seed=0):
    rng = np.random.default_rng(seed)
    n = len(teams)
    return DixonColes(teams=list(teams), leagues=[43324], att=rng.normal(0, 0.3, n), dfn=rng.normal(0, 0.3, n),
                      base=np.array([0.1]), home_adv=0.2, rho=-0.05, asof='2026-01-01', n_matches=100)


def _series():
    return {'N': [f'N{i}' for i in range(10)], 'S': [f'S{i}' for i in range(10)]}


def test_first_phase_fills_the_formats_slots_and_is_seeded():
    series = _series()
    teams = series['N'] + series['S']
    sm = [ScorelineSampler(_toy_model(teams), 43324)]
    played = {'N': {('N0', 'N1'): (2, 0), ('N1', 'N0'): (0, 0)}, 'S': {}}
    a = L.simulate_first_phase(series, played, sm, 200, seed=3)
    assert len(a['remaining']['N']) == 88 and len(a['remaining']['S']) == 90
    for key, n in (('reach_promo', 8), ('promoted', 2), ('playoff_place', 1), ('relegated', 4)):
        assert sum(a[key].values()) == n * 200
    for t in teams:
        assert a['promoted'][t] + a['playoff_place'][t] <= a['reach_promo'][t]
        assert a['relegated'][t] <= 200 - a['reach_promo'][t]
    for n in series:
        assert all(int(c.sum()) == 200 for c in a['pos'][n].values())
    b = L.simulate_first_phase(series, played, sm, 200, seed=3)
    assert a['promoted'] == b['promoted'] and a['relegated'] == b['relegated']
    # the result already played is kept: N0 has at least 4 points in every season
    c = L.simulate_first_phase(series, played, sm, 50, seed=3, keep_points=True)
    assert c['points']['N0'].min() >= 4


def test_each_simulated_season_uses_one_strength_draw():
    series = _series()
    teams = series['N'] + series['S']
    weak, strong = _toy_model(teams), _toy_model(teams)
    weak.att = weak.att.copy(); strong.att = strong.att.copy()
    i = teams.index('N0')
    weak.att[i], strong.att[i] = -3.0, 3.0
    sm = [ScorelineSampler(weak, 43324), ScorelineSampler(strong, 43324)]
    assert L.sampler_for(sm, 0, 100) is sm[0] and L.sampler_for(sm, 49, 100) is sm[0]
    assert L.sampler_for(sm, 50, 100) is sm[1] and L.sampler_for(sm, 99, 100) is sm[1]
    out = L.simulate_first_phase(series, {}, sm, 100, seed=1, keep_points=True)
    pts = out['points']['N0']
    assert pts[:50].mean() + 15 < pts[50:].mean()      # first half weak, second half strong


def test_simulate_group_counts_played_results_and_bonus():
    teams = ['A', 'B', 'C', 'D', 'E', 'F']
    sm = [ScorelineSampler(_toy_model(teams), 43324)]
    played = {f: (1, 0) for f in L.double_round_robin(teams)}          # everything played
    out = L.simulate_group(teams, played, {'F': 40}, sm, 20, seed=0)
    assert out['remaining'] == []
    assert out['pos']['F'][0] == 20                                    # 15 points + 40 bonus
    assert out['pts_sum']['F'] == 20 * 55


def test_simulate_group_draws_the_remaining_fixtures_only():
    teams = ['A', 'B', 'C', 'D', 'E', 'F']
    sm = [ScorelineSampler(_toy_model(teams), 43324)]
    played = {('A', 'B'): (3, 0), ('B', 'A'): (0, 3)}                  # A 6 points already
    out = L.simulate_group(teams, played, {'F': 2}, sm, 300, seed=5)
    assert len(out['remaining']) == 28 and not set(played) & set(out['remaining'])
    assert all(int(c.sum()) == 300 for c in out['pos'].values())
    assert sum(out['pts_sum'].values()) >= 300 * (6 + 2 + 2 * 28)      # 2 or 3 points a match + start
    assert out['pts_sum']['A'] >= 300 * 6 and out['pts_sum']['B'] <= 300 * 3 * 8
    again = L.simulate_group(teams, played, {'F': 2}, sm, 300, seed=5)
    assert all((out['pos'][t] == again['pos'][t]).all() for t in teams)
    assert played == {('A', 'B'): (3, 0), ('B', 'A'): (0, 3)}          # the input is not written to


def test_parameter_draws_are_refits_on_reweighted_matches(tmp_path):
    rng = np.random.default_rng(0)
    teams = [f'T{i}' for i in range(8)]
    rows = []
    for d in range(6):
        for h in teams:
            for a in teams:
                if h != a and rng.random() < 0.5:
                    hg, ag = rng.poisson(1.4), rng.poisson(1.1)
                    rows.append({'matchId': len(rows), 'homeTeamName': h, 'awayTeamName': a,
                                 'score': f'{hg}-{ag}', 'status': 'Played', 'competitionId': 43324,
                                 'seasonId': 1, 'dateutc': pd.Timestamp('2026-01-01') + pd.Timedelta(days=7 * d)})
    ms = pd.DataFrame(rows)
    from models.scoreline.dixon_coles import matches_from_summary
    m = matches_from_summary(ms)
    base = DixonColes.fit(m, xi=0.004, l2=1.0, prior='league_mean')
    p = tmp_path / 'dc.json'
    base.save(str(p))
    draws = season_sim.parameter_draws(ms, 5, params_path=str(p), seed=1)
    again = season_sim.parameter_draws(ms, 5, params_path=str(p), seed=1)
    assert len(draws) == 5
    assert all(d.teams == base.teams and d.asof == base.asof for d in draws)
    assert np.allclose(draws[0].att, again[0].att)                      # seeded
    assert not np.allclose(draws[0].att, draws[1].att)                  # they differ
    assert not np.allclose(draws[0].att, base.att)
    # weights of one reproduce the plain fit
    same = DixonColes.fit(m, xi=0.004, l2=1.0, prior='league_mean', weight_mult=np.ones(len(m)))
    assert np.allclose(same.att, base.att) and np.allclose(same.dfn, base.dfn)


def test_regulation_table_orders_by_head_to_head():
    import simulate_season as ss
    ms = pd.DataFrame([
        {'homeTeamName': 'A', 'awayTeamName': 'B', 'score': '1-0'},
        {'homeTeamName': 'B', 'awayTeamName': 'C', 'score': '1-0'},
        {'homeTeamName': 'A', 'awayTeamName': 'C', 'score': '1-0'},
        {'homeTeamName': 'C', 'awayTeamName': 'A', 'score': '5-0'},
        {'homeTeamName': 'C', 'awayTeamName': 'B', 'score': None},      # a fixture, not a result
    ])
    old = ss.calculate_league_table(ms, ['A', 'B', 'C'])
    new = ss.regulation_table(ms, ['A', 'B', 'C'])
    assert list(old['Team']) == ['A', 'C', 'B']       # C ahead on goal difference
    pts = dict(zip(new['Team'], new['Pts']))
    assert pts == {'A': 6, 'B': 3, 'C': 3}
    # B and C level on 3: B beat C in the one match between them
    assert list(new['Team']) == ['A', 'B', 'C'] and list(new['Pos']) == [1, 2, 3]
    assert set(new.columns) == set(old.columns)
