"""Season simulation on the Dixon-Coles model: the sampler reproduces the
model's own probabilities, the table bookkeeping is exact, and (with the
fixture data present) a Liga 3 run yields the pickle the Home page and the
Match Predictor read, with the slot counts the league format implies."""
import os
import pickle
import sys

import numpy as np
import pandas as pd
import pytest

DASHBOARD_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, DASHBOARD_DIR)

from models.scoreline import dixon_coles as dc  # noqa: E402
from models.scoreline import season_sim  # noqa: E402
from models.scoreline.season_sim import ScorelineSampler  # noqa: E402

PARAMS = os.path.join(DASHBOARD_DIR, 'models', 'scoreline', 'dc_params.json')
MATCHES = os.path.join(DASHBOARD_DIR, 'matches_summary.parquet')
needs_data = pytest.mark.skipif(not (os.path.exists(PARAMS) and os.path.exists(MATCHES)),
                                reason='dc_params.json / matches_summary.parquet not present')


def _needs_current_groups(ss):
    """The tests that run the Liga 3 simulation on the CURRENT season need its
    two séries (league_config.SEASON_GROUPS). A new season whose séries are
    not entered yet has none: the simulation skips Liga 3 by design
    (tests/test_season_groups.py), and so do these tests."""
    if not (ss.FIRST_STAGE_GROUPS['North'] and ss.FIRST_STAGE_GROUPS['South']):
        pytest.skip('league_config.SEASON_GROUPS has no séries for the current Liga 3 season yet')


def _toy_model():
    return dc.DixonColes(teams=['A', 'B', 'C', 'D'], leagues=[1],
                         att=np.array([0.3, 0.0, -0.2, 0.1]), dfn=np.array([0.1, -0.1, 0.0, 0.2]),
                         base=np.array([0.2]), home_adv=0.25, rho=-0.08, asof='2026-01-01', n_matches=10)


# ---------------------------------------------------------------------------
# Sampler
# ---------------------------------------------------------------------------
def test_sampler_rows_are_the_models_own_distribution():
    m = _toy_model()
    s = ScorelineSampler(m, 1)
    cum = s.cumulative('A', 'B')
    assert cum.shape == (81,) and cum[-1] == 1.0
    assert np.all(np.diff(cum) >= -1e-12)
    pr = m.predict('A', 'B', 1)
    op = s.outcome_probs('A', 'B')
    assert op['home'] == pytest.approx(pr['p_home'], abs=1e-9)
    assert op['draw'] == pytest.approx(pr['p_draw'], abs=1e-9)
    assert op['away'] == pytest.approx(pr['p_away'], abs=1e-9)
    # The 1-1 cell carries the Dixon-Coles correction, so it must match the matrix exactly
    P = np.diff(np.concatenate([[0.0], cum])).reshape(9, 9)
    assert P[1, 1] == pytest.approx(pr['matrix'][1, 1], abs=1e-12)
    rows = s.rows([('A', 'B'), ('C', 'D')])
    assert rows.shape == (2, 81)
    assert s.rows([]).shape == (0, 81)
    assert s.cumulative('A', 'B') is cum          # cached per pairing
    assert s.unknown_teams(['A', 'Zed']) == ['Zed']
    # An unseen team plays at zero parameters, like DixonColes.predict
    assert s.outcome_probs('A', 'Zed')['home'] == pytest.approx(m.predict('A', 'Zed', 1)['p_home'], abs=1e-9)


def test_sampling_reproduces_outcomes_and_goal_means():
    m = _toy_model()
    s = ScorelineSampler(m, 1)
    rng = np.random.default_rng(0)
    n = 60_000
    rows = np.repeat(s.cumulative('A', 'B')[None, :], n, axis=0)
    hg, ag = season_sim.sample_scores(rows, rng.random(n))
    pr = m.predict('A', 'B', 1)
    assert hg.dtype.kind == 'i' and ag.dtype.kind == 'i'
    assert (hg > ag).mean() == pytest.approx(pr['p_home'], abs=0.01)
    assert (hg == ag).mean() == pytest.approx(pr['p_draw'], abs=0.01)
    assert (hg < ag).mean() == pytest.approx(pr['p_away'], abs=0.01)
    assert hg.mean() == pytest.approx(pr['lambda'], abs=0.03)
    assert ag.mean() == pytest.approx(pr['mu'], abs=0.03)
    assert ((hg == 1) & (ag == 1)).mean() == pytest.approx(pr['matrix'][1, 1], abs=0.01)


def test_sample_scores_inverse_cdf_edges():
    # 2 goals per side: cells (0,0) (0,1) (1,0) (1,1)
    rows = np.array([[0.25, 0.5, 0.75, 1.0]] * 4)
    hg, ag = season_sim.sample_scores(rows, np.array([0.0, 0.3, 0.6, 0.999]))
    assert hg.tolist() == [0, 0, 1, 1] and ag.tolist() == [0, 1, 0, 1]
    hg, ag = season_sim.sample_scores(np.empty((0, 4)), np.empty(0))
    assert hg.size == 0 and ag.size == 0


def test_apply_results_bookkeeping_is_exact():
    pts = {'A': 1, 'B': 0, 'C': 0}
    gd = {'A': 0, 'B': 0, 'C': 0}
    gf = {'A': 0, 'B': 0, 'C': 0}
    season_sim.apply_results([('A', 'B'), ('B', 'C'), ('C', 'A')],
                             np.array([2, 1, 3]), np.array([0, 1, 0]), pts, gd, gf)
    assert pts == {'A': 4, 'B': 1, 'C': 4}
    assert gd == {'A': -1, 'B': -2, 'C': 3}
    assert gf == {'A': 2, 'B': 1, 'C': 4}
    assert all(isinstance(v, int) for v in pts.values())


# ---------------------------------------------------------------------------
# Parameter uncertainty
# ---------------------------------------------------------------------------
def _synthetic_matches(m, n_rounds, seed):
    """Double round robins among the toy model's clubs, goals drawn from it."""
    rng = np.random.default_rng(seed)
    rows, k, d0 = [], 0, pd.Timestamp('2025-08-01')
    for r in range(n_rounds):
        for h in m.teams:
            for a in m.teams:
                if h == a:
                    continue
                lam, mu, _, _ = m.rates(h, a, 1)
                rows.append(dict(match_id=k, home=h, away=a, hg=int(rng.poisson(lam)),
                                 ag=int(rng.poisson(mu)), date=d0 + pd.Timedelta(days=7 * r),
                                 league=1, season_id=1))
                k += 1
    return pd.DataFrame(rows)


def test_score_matrices_match_the_single_fixture_version():
    m = _toy_model()
    lam = np.array([1.3, 0.6, 2.4])
    mu = np.array([0.9, 1.8, 0.4])
    P = season_sim.score_matrices(lam, mu, m.rho)
    assert P.shape == (3, 9, 9)
    for i in range(3):
        assert np.allclose(P[i], m.score_matrix(lam[i], mu[i]), atol=1e-12)


def test_posterior_centres_on_the_fit_and_narrows_with_evidence():
    truth = _toy_model()
    sds = []
    for rounds in (3, 30):
        mt = _synthetic_matches(truth, rounds, seed=rounds)
        fit = dc.DixonColes.fit(mt, xi=0.0, l2=0.02)
        post = season_sim.ParameterPosterior.from_matches(fit, mt)
        assert post.sd.shape == (2 * 4 + 2 + 1,)
        assert np.all(post.sd > 0)
        sds.append(float(np.median(post.relative_sd()[0])))
        rng = np.random.default_rng(0)
        draws = np.array([post.draw(rng, 1)['att']('A') for _ in range(4000)])
        assert draws.mean() == pytest.approx(fit.att[0], abs=5 * post.sd[0] / np.sqrt(4000))
        assert draws.std() == pytest.approx(post.sd[0], rel=0.1)
    # ten times the matches: about a third of the spread
    assert sds[1] < 0.5 * sds[0]


def test_posterior_rejects_matches_the_fit_does_not_know():
    truth = _toy_model()
    mt = _synthetic_matches(truth, 3, seed=0)
    fit = dc.DixonColes.fit(mt, xi=0.0, l2=0.02)
    other = mt.copy()
    other.loc[0, 'home'] = 'Nobody'
    with pytest.raises(ValueError):
        season_sim.ParameterPosterior.from_matches(fit, other)


def test_sampler_draws_new_strengths_each_season():
    truth = _toy_model()
    mt = _synthetic_matches(truth, 5, seed=1)
    fit = dc.DixonColes.fit(mt, xi=0.0, l2=0.02)
    post = season_sim.ParameterPosterior.from_matches(fit, mt)
    s = ScorelineSampler(fit, 1, posterior=post)
    assert s.has_uncertainty
    rng = np.random.default_rng(0)
    fx = [('A', 'B'), ('C', 'D')]
    s.begin_sim(rng)
    r1 = s.rows(fx)
    assert r1.shape == (2, 81) and np.allclose(r1[:, -1], 1.0)
    assert np.all(np.diff(r1, axis=1) >= -1e-12)
    assert np.allclose(s.cumulative('A', 'B'), r1[0])
    s.begin_sim(rng)
    assert not np.allclose(s.rows(fx), r1)
    s.begin_sim(rng)
    assert s.rows([('A', 'Zed')]).shape == (1, 81)       # unseen: league mean plus prior spread
    # Averaged over seasons, the draws give about the point estimate's odds
    ph = []
    for _ in range(2000):
        s.begin_sim(rng)
        P = np.diff(np.concatenate([[0.0], s.rows([('A', 'B')])[0]])).reshape(9, 9)
        ph.append(np.tril(P, -1).sum())
    assert np.mean(ph) == pytest.approx(fit.predict('A', 'B', 1)['p_home'], abs=0.02)
    # Without a posterior begin_sim changes nothing
    s0 = ScorelineSampler(fit, 1)
    before = s0.rows(fx)
    s0.begin_sim(rng)
    assert not s0.has_uncertainty and np.array_equal(s0.rows(fx), before)


# ---------------------------------------------------------------------------
# Real data
# ---------------------------------------------------------------------------
@needs_data
def test_liga3_run_matches_the_format():
    import simulate_season as ss
    _needs_current_groups(ss)
    matches = pd.read_parquet(MATCHES)
    sampler = ScorelineSampler(season_sim.load_params(PARAMS), 43324)
    res = ss.simulate_liga3(matches, sampler, n_sims=300)
    assert res, 'no Liga 3 groups simulated'
    for name, g in res.items():
        pos = g['position_probabilities']
        n = len(g['teams'])
        assert list(pos.columns) == [str(i + 1) for i in range(n)]
        assert set(pos.index) == set(g['teams'])
        assert np.allclose(pos.sum(axis=1), 1.0, atol=1e-9)
        st = g['current_standings']
        assert {'Pos', 'Team', 'P', 'Pts', 'GD', 'GF'} <= set(st.columns)
        assert int(g['matches_remaining']) >= 0
        xpts = g.get('expected_pts')
        assert xpts is not None and set(xpts) == set(g['teams'])
        for _, r in st.iterrows():
            remaining_for_team = 2 * (n - 1) - int(r['P'])
            lo = int(r['Pts']) + g.get('bonus_points', {}).get(r['Team'], 0)
            assert lo - 1e-9 <= xpts[r['Team']] <= lo + 3 * remaining_for_team + 1e-9

    series = [k for k in res if k.startswith('Série')]
    if series:  # first phase: chained second phase fills fixed slot counts
        assert len(series) == 2
        for k in series:
            g = res[k]
            assert sum(g['playoff_pct'].values()) == pytest.approx(4.0, abs=1e-9)
            assert sum(g['releg_pct'].values()) == pytest.approx(2.0, abs=1e-9)
            # Reserve / B teams are promotable to Liga 2 (only the Primeira
            # Liga bars them), so no team is held at 0% by rule.
            for t in g['teams']:
                assert 0.0 <= g['promotion_pct'][t] <= 1.0
        assert sum(sum(res[k]['promotion_pct'].values()) for k in series) == pytest.approx(2.0, abs=1e-9)
        # 3rd in the promotion series plays the II Liga's second-to-last club
        assert sum(sum(res[k]['liga2_playoff_pct'].values()) for k in series) == pytest.approx(1.0, abs=1e-9)
    elif 'Promotion' in res:
        g = res['Promotion']
        assert sum(g['promotion_pct'].values()) == pytest.approx(2.0, abs=1e-9)
        assert sum(g['liga2_playoff_pct'].values()) == pytest.approx(1.0, abs=1e-9)
    # Deterministic: seeded generators, no process-salted hashes
    again = ss.simulate_liga3(matches, ScorelineSampler(season_sim.load_params(PARAMS), 43324), n_sims=300)
    for k in res:
        assert res[k]['promotion_pct'] == again[k]['promotion_pct']
        pd.testing.assert_frame_equal(res[k]['position_probabilities'], again[k]['position_probabilities'])


@needs_data
def test_liga3_with_parameter_uncertainty_keeps_the_format():
    """The committed fit's posterior builds from the match list, and a Liga 3
    run that draws each season's strengths from it fills the same slots."""
    import simulate_season as ss
    _needs_current_groups(ss)
    matches = pd.read_parquet(MATCHES)
    model = season_sim.load_params(PARAMS)
    post = ss.load_posterior(model, matches)
    assert post is not None
    res = ss.simulate_liga3(matches, ScorelineSampler(model, 43324, posterior=post), n_sims=200)
    assert res
    for g in res.values():
        assert np.allclose(g['position_probabilities'].sum(axis=1), 1.0, atol=1e-9)
    series = [k for k in res if k.startswith('Série')]
    if series:
        assert sum(sum(res[k]['promotion_pct'].values()) for k in series) == pytest.approx(2.0, abs=1e-9)
        assert sum(sum(res[k]['releg_pct'].values()) for k in series) == pytest.approx(4.0, abs=1e-9)


@needs_data
def test_refit_keeps_the_tuned_hyperparameters():
    matches = pd.read_parquet(MATCHES)
    prior = dc.DixonColes.load(PARAMS)
    model, info = season_sim.refit(matches, params_path=PARAMS, events_path=None)
    assert (model.xi, model.l2, model.mix, model.prior) == (prior.xi, prior.l2, prior.mix, prior.prior)
    assert model.n_matches == len(dc.matches_from_summary(matches))
    assert set(prior.teams) <= set(model.teams)
    meta = season_sim.model_meta(model, info)
    assert meta['name'] == 'dixon_coles_v1' and meta['refit'] is True and meta['xg_attached'] is False
    assert meta['prior'] == prior.prior
    assert meta['asof'] == model.asof and meta['n_matches'] == model.n_matches
    committed = season_sim.model_meta(prior)
    assert committed['refit'] is False and committed['asof'] == prior.asof


@needs_data
def test_main_writes_the_pickle_the_pages_read(tmp_path):
    import simulate_season as ss
    from league_config import COMPETITIONS
    _needs_current_groups(ss)
    out = tmp_path / 'sim.pkl'
    ss.main(['--sims', '40', '--no-refit', '--out', str(out)])
    with open(out, 'rb') as fh:
        d = pickle.load(fh)
    assert d['n_simulations'] == 40
    assert d['model']['name'] == 'dixon_coles_v1' and d['model']['refit'] is False
    assert d['season_id'] == COMPETITIONS[43324]['current_season']
    assert d['groups'] and d['competitions'][43324]['groups'] is d['groups']
    assert isinstance(d['model']['param_uncertainty'], bool)
    assert d['model']['tiebreak'].startswith('FPF')
    # --no-refit must leave the committed parameters untouched
    assert dc.DixonColes.load(PARAMS).asof == d['model']['asof']


@needs_data
def test_load_scoreline_model_write_params_semantics(tmp_path):
    """A refit never touches dc_params.json unless --write-params asks; a
    failed refit falls back to the committed parameters."""
    import shutil
    import simulate_season as ss
    params = tmp_path / 'dc_params.json'
    shutil.copy(PARAMS, params)
    before = params.read_bytes()
    matches = pd.read_parquet(MATCHES)
    model, meta = ss.load_scoreline_model(matches, refit=True, write_params=False,
                                          events_path=None, params_path=str(params))
    assert meta['refit'] is True and meta['xg_attached'] is False
    assert params.read_bytes() == before
    model2, meta2 = ss.load_scoreline_model(matches, refit=True, write_params=True,
                                            events_path=None, params_path=str(params))
    saved = dc.DixonColes.load(str(params))
    assert saved.asof == model2.asof == meta2['asof'] and saved.n_matches == model2.n_matches
    assert (saved.xi, saved.l2, saved.mix) == (model.xi, model.l2, model.mix)
    # Nothing to fit on -> the committed parameters, flagged as such
    model3, meta3 = ss.load_scoreline_model(matches.iloc[0:0], refit=True, write_params=True,
                                            events_path=None, params_path=str(params))
    assert meta3['refit'] is False and meta3['asof'] == saved.asof
    assert dc.DixonColes.load(str(params)).asof == saved.asof


def test_liga3_counts_only_matches_with_a_result_as_played():
    """A fixture listed ahead of time (no score) stays in the remaining set."""
    import simulate_season as ss
    from league_config import COMPETITIONS
    _needs_current_groups(ss)
    sid = COMPETITIONS[43324]['current_season']
    north = ss.FIRST_STAGE_GROUPS['North']
    rows = [
        {'matchId': 1, 'seasonId': sid, 'status': 'Played', 'roundId': 7, 'gameweek': 1,
         'dateutc': '2026-08-08 16:00:00', 'homeTeamName': north[0], 'awayTeamName': north[1],
         'score': '1-0', 'competitionId': 43324},
        {'matchId': 2, 'seasonId': sid, 'status': 'Played', 'roundId': 7, 'gameweek': 1,
         'dateutc': '2026-08-08 16:00:00', 'homeTeamName': north[2], 'awayTeamName': north[3],
         'score': '2-2', 'competitionId': 43324},
        {'matchId': 3, 'seasonId': sid, 'status': 'Fixture', 'roundId': 7, 'gameweek': 2,
         'dateutc': '2026-08-15 16:00:00', 'homeTeamName': north[0], 'awayTeamName': north[2],
         'score': '? - ?', 'competitionId': 43324},
        {'matchId': 4, 'seasonId': sid, 'status': 'Fixture', 'roundId': 8, 'gameweek': 1,
         'dateutc': '2027-03-06 16:00:00', 'homeTeamName': north[0], 'awayTeamName': north[1],
         'score': None, 'competitionId': 43324},
    ]
    res = ss.simulate_liga3(pd.DataFrame(rows), ScorelineSampler(_toy_model(), 43324), n_sims=20)
    assert set(res) == {'Série A (North)', 'Série B (South)'}   # the round-8 row did not start a second stage
    g = res['Série A (North)']
    assert g['matches_remaining'] == 90 - 2
    assert int(g['current_standings']['P'].sum()) == 4
    assert res['Série B (South)']['matches_remaining'] == 90
