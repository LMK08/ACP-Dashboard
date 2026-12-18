"""Scoreline sampling for the season simulation (simulate_season.py).

Until 2026-09 the Monte Carlo season simulation drew win / draw / loss from
the sklearn simple predictor and invented the goals (2-1 for a win, 1-1 for
a draw). Now every remaining fixture is drawn as a full scoreline from the
Dixon-Coles model (models/scoreline/dixon_coles.py) — the same fit behind
the Match Predictor's scoreline forecast and its Team Strength Ratings — so
the Home page's promotion odds, the promotion / relegation tables and the
fixture forecast rest on ONE model, and goal difference and goals scored in
the simulated tables are real draws rather than placeholders.

Pure numpy / pandas; no Streamlit.
"""
import math
import os

import numpy as np

from models.scoreline import dixon_coles as dc
from models.scoreline.dixon_coles import DixonColes, MAX_GOALS, attach_xg, matches_from_summary

HERE = os.path.dirname(os.path.abspath(__file__))
PARAMS_PATH = os.path.join(HERE, 'dc_params.json')


class ScorelineSampler:
    """Per-fixture cumulative scoreline distributions from a DixonColes fit,
    for one league (it picks the league's scoring baseline). Rows are cached
    per (home, away) pair, so the chained phases that revisit a pairing
    thousands of times pay for the score matrix once.

    With a ``posterior`` (ParameterPosterior), each simulated season first
    calls ``begin_sim(rng)``: that draws one set of team strengths, home
    advantage, rho and league baselines from the fit's uncertainty, and every
    fixture of that season is drawn from it. Without one, every season uses
    the point estimate (the behaviour before 2026-12), and ``begin_sim`` does
    nothing."""

    def __init__(self, model, league_id, max_goals=MAX_GOALS, posterior=None):
        self.model = model
        self.league_id = int(league_id)
        self.goals = int(max_goals) + 1          # goals per side: 0..max_goals
        self.posterior = posterior
        self._draw = None                        # this season's parameters (posterior mode)
        self._cache = {}

    @property
    def has_uncertainty(self):
        return self.posterior is not None

    def begin_sim(self, rng):
        """Start a simulated season: draw its parameters (posterior mode)."""
        if self.posterior is None:
            return
        self._draw = self.posterior.draw(rng, league=self.league_id)
        self._cache = {}

    def _rates_now(self, fixtures):
        """(lambda, mu) arrays for ``fixtures`` under this season's draw."""
        d = self._draw
        ah = np.array([d['att'](h) for h, _ in fixtures])
        dh = np.array([d['dfn'](h) for h, _ in fixtures])
        aa = np.array([d['att'](a) for _, a in fixtures])
        da = np.array([d['dfn'](a) for _, a in fixtures])
        lam = np.exp(d['base'] + d['home'] + ah - da)
        mu = np.exp(d['base'] + aa - dh)
        return lam, mu

    def cumulative(self, home, away):
        """Flattened cumulative distribution over (home goals, away goals),
        row-major (index = home goals * goals + away goals); the last entry is
        exactly 1 so a uniform draw always lands on a cell."""
        key = (home, away)
        cum = self._cache.get(key)
        if cum is None:
            if self._draw is not None:
                cum = self.rows([key])[0]
            else:
                lam, mu, _, _ = self.model.rates(home, away, self.league_id)
                P = self.model.score_matrix(lam, mu, self.goals - 1)
                cum = np.cumsum(P.ravel())
                cum[-1] = 1.0
            self._cache[key] = cum
        return cum

    def rows(self, fixtures):
        """Cumulative rows stacked in fixture order — shape (n, goals**2)."""
        if not fixtures:
            return np.empty((0, self.goals * self.goals))
        if self._draw is not None:
            lam, mu = self._rates_now(list(fixtures))
            P = score_matrices(lam, mu, self._draw['rho'], self.goals - 1)
            cum = np.cumsum(P.reshape(len(lam), -1), axis=1)
            cum[:, -1] = 1.0
            return cum
        return np.vstack([self.cumulative(h, a) for h, a in fixtures])

    def outcome_probs(self, home, away):
        """{'home', 'draw', 'away'} win probabilities implied by the same
        scoreline distribution the simulation samples from."""
        P = np.diff(np.concatenate([[0.0], self.cumulative(home, away)])).reshape(self.goals, self.goals)
        i, j = np.indices(P.shape)
        return {'home': float(P[i > j].sum()), 'draw': float(np.trace(P)), 'away': float(P[i < j].sum())}

    def unknown_teams(self, teams):
        """Teams the fit has never seen — they play at the league average."""
        return [t for t in teams if t not in self.model.teams]


def score_matrices(lam, mu, rho, max_goals=MAX_GOALS):
    """DixonColes.score_matrix for arrays of rates: shape (n, g, g) with
    g = max_goals + 1, the low-score correction applied and each matrix
    renormalised, exactly as the single-fixture version."""
    from math import lgamma
    lam = np.asarray(lam, dtype=float)
    mu = np.asarray(mu, dtype=float)
    k = np.arange(max_goals + 1)
    lgk = np.array([lgamma(x + 1) for x in k])
    ph = np.exp(-lam[:, None] + k[None, :] * np.log(lam)[:, None] - lgk[None, :])
    pa = np.exp(-mu[:, None] + k[None, :] * np.log(mu)[:, None] - lgk[None, :])
    P = ph[:, :, None] * pa[:, None, :]
    P[:, 0, 0] *= 1 - lam * mu * rho
    P[:, 1, 0] *= 1 + mu * rho
    P[:, 0, 1] *= 1 + lam * rho
    P[:, 1, 1] *= 1 - rho
    P = np.clip(P, 0, None)
    return P / P.sum(axis=(1, 2), keepdims=True)


class ParameterPosterior:
    """Uncertainty in a DixonColes fit, for the season simulation.

    Until 2026-12 every one of the 10,000 simulated seasons used the fit's
    point estimate, so the odds treated each club's strength as known
    exactly: only match-to-match luck varied, and the title and promotion
    odds came out too confident. This is the Laplace approximation of the
    fit: the parameters are taken as normal around the estimate, with
    covariance the inverse Hessian of the same penalised, time-weighted
    objective the fit minimises (the L2 penalty acts as the prior, the
    decay weights as the evidence). Each simulated season draws one set.

    A club the fit has never seen gets its league's mean plus the prior's
    spread, sd = 1 / sqrt(2 * l2), in attack and defence."""

    def __init__(self, model, theta, cov, n, L, league_mean):
        self.model = model
        self.theta = np.asarray(theta, dtype=float)
        self.n, self.L, self.league_mean = n, L, league_mean
        w, V = np.linalg.eigh((cov + cov.T) / 2)
        self.chol = V * np.sqrt(np.clip(w, 0.0, None))   # theta = theta_hat + chol @ z
        self.cov = (cov + cov.T) / 2
        self.sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
        self.prior_sd = 1.0 / math.sqrt(2.0 * model.l2) if model.l2 > 0 else 1.0
        self._t_idx = {t: i for i, t in enumerate(model.teams)}
        self._unseen = {}

    @classmethod
    def from_matches(cls, model, matches, step=1e-5):
        """Build from the fit and the matches it was fitted on (the frame
        fit_matches gives, xG attached when the fit used it). Raises
        ValueError when the matches do not fit the model's team list."""
        asof = model.asof
        df = matches
        if asof is not None:
            import pandas as pd
            df = df[df['date'] < pd.Timestamp(asof)]
        if df.empty:
            raise ValueError('no matches before the fit date')
        teams, leagues = list(model.teams), [int(l) for l in model.leagues]
        t_idx = {t: i for i, t in enumerate(teams)}
        l_idx = {l: i for i, l in enumerate(leagues)}
        missing = sorted((set(df['home']) | set(df['away'])) - set(t_idx))
        if missing:
            raise ValueError(f'matches name clubs the fit does not have: {missing[:5]}')
        if set(int(l) for l in df['league']) - set(l_idx):
            raise ValueError('matches name a league the fit does not have')
        hi = df['home'].map(t_idx).values
        ai = df['away'].map(t_idx).values
        li = df['league'].map(lambda l: l_idx[int(l)]).values
        x = df['hg'].values.astype(float)
        y = df['ag'].values.astype(float)
        xt, yt = x, y
        if model.mix < 1.0 and 'xg_h' in df.columns:
            xt = model.mix * x + (1 - model.mix) * df['xg_h'].fillna(df['hg']).values.astype(float)
            yt = model.mix * y + (1 - model.mix) * df['xg_a'].fillna(df['ag']).values.astype(float)
        import pandas as pd
        asof_ts = pd.Timestamp(asof) if asof is not None else df['date'].max() + pd.Timedelta(days=1)
        w = np.exp(-model.xi * (asof_ts - df['date']).dt.days.values.astype(float))
        n, L = len(teams), len(leagues)
        league_mean = getattr(model, 'prior', 'zero') == 'league_mean'
        tl = np.zeros(n, dtype=int)
        parts = [model.att, model.dfn, [model.home_adv, model.rho], model.base]
        if league_mean:
            last = dc.team_leagues(df)
            tl = np.array([l_idx[int(last[t])] if t in last.index else 0 for t in teams])
            parts += [[model.league_means[l][0] for l in leagues],
                      [model.league_means[l][1] for l in leagues]]
        theta = np.concatenate([np.asarray(p, dtype=float) for p in parts])
        args = (hi, ai, li, tl, x, y, xt, yt, w, n, L, model.l2, league_mean)
        k = len(theta)
        H = np.empty((k, k))
        for j in range(k):
            e = np.zeros(k)
            e[j] = step
            gp = dc._objective(theta + e, *args)[1]
            gm = dc._objective(theta - e, *args)[1]
            H[:, j] = (gp - gm) / (2 * step)
        H = (H + H.T) / 2
        w_eig, V = np.linalg.eigh(H)
        # Not at a strict minimum (a parameter on its bound, or a direction
        # the data and penalty leave flat): give such a direction the
        # prior's curvature rather than an unbounded variance.
        floor = 2.0 * max(model.l2, 1e-3)
        w_eig = np.where(w_eig > 1e-8 * max(w_eig.max(), 1.0), w_eig, floor)
        cov = (V / w_eig) @ V.T
        return cls(model, theta, cov, n, L, league_mean)

    def draw(self, rng, league):
        """One set of parameters as lookups: {'att': f(team), 'dfn': f(team),
        'home', 'rho', 'base'} for ``league``."""
        n, L = self.n, self.L
        th = self.theta + self.chol @ rng.standard_normal(len(self.theta))
        att, dfn = th[:n], th[n:2 * n]
        home, rho = float(th[2 * n]), float(np.clip(th[2 * n + 1], -0.9, 0.9))
        base = th[2 * n + 2:2 * n + 2 + L]
        leagues = [int(l) for l in self.model.leagues]
        li = leagues.index(int(league)) if int(league) in leagues else 0
        if self.league_mean:
            m_att = float(th[2 * n + 2 + L + li])
            m_def = float(th[2 * n + 2 + 2 * L + li])
        else:
            m_att = m_def = 0.0
        t_idx = self._t_idx
        unseen = {}

        def _unseen(team):
            if team not in unseen:
                unseen[team] = (m_att + self.prior_sd * rng.standard_normal(),
                                m_def + self.prior_sd * rng.standard_normal())
            return unseen[team]

        def f_att(team):
            i = t_idx.get(team)
            return float(att[i]) if i is not None else _unseen(team)[0]

        def f_dfn(team):
            i = t_idx.get(team)
            return float(dfn[i]) if i is not None else _unseen(team)[1]

        return {'att': f_att, 'dfn': f_dfn, 'home': home, 'rho': rho, 'base': float(base[li])}

    def relative_sd(self):
        """Per fitted club, the sd of its attack and of its defence measured
        against the average fitted club: (attack sds, defence sds). Raw
        parameter sds include the direction the fit leaves loose (a common
        shift of every attack against the baseline, which changes no rate);
        these contrasts do not."""
        n = self.n
        out = []
        for off in (0, n):
            C = self.cov[off:off + n, off:off + n]
            # var(x_i - mean x) = C_ii - 2 mean_j C_ij + mean C
            v = np.diag(C) - 2 * C.mean(axis=1) + C.mean()
            out.append(np.sqrt(np.clip(v, 0.0, None)))
        return out[0], out[1]


def sample_scores(cum_rows, r):
    """Inverse-CDF draw of one scoreline per row. ``cum_rows`` (n, goals**2)
    from ScorelineSampler.rows, ``r`` n uniform draws in [0, 1). Returns
    (home goals, away goals) as int arrays."""
    r = np.asarray(r, dtype=float)
    if r.size == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    goals = math.isqrt(cum_rows.shape[1])
    k = (cum_rows < r[:, None]).sum(axis=1)
    k = np.minimum(k, cum_rows.shape[1] - 1)
    return k // goals, k % goals


def apply_results(fixtures, hg, ag, pts, gd, gf):
    """Add sampled scorelines to the points / goal-difference / goals-scored
    dicts in place (3-1-0 points)."""
    for (home, away), h, a in zip(fixtures, np.asarray(hg).tolist(), np.asarray(ag).tolist()):
        gf[home] += h
        gf[away] += a
        gd[home] += h - a
        gd[away] += a - h
        if h > a:
            pts[home] += 3
        elif h < a:
            pts[away] += 3
        else:
            pts[home] += 1
            pts[away] += 1


def fit_matches(matches_summary_df, events_path=None):
    """The model's match frame, with xG attached when ``events_path``
    exists. Returns (matches, xg_attached)."""
    matches = matches_from_summary(matches_summary_df)
    xg_attached = bool(events_path) and os.path.exists(events_path)
    if xg_attached:
        matches = attach_xg(matches, events_path)
    return matches, xg_attached


def load_params(path=PARAMS_PATH):
    """The committed fit (what the app's scoreline section reads)."""
    return DixonColes.load(path)


def refit(matches_summary_df, params_path=PARAMS_PATH, events_path=None, asof=None):
    """Refit the Dixon-Coles model on every played match in
    ``matches_summary_df`` with the settings chosen by the last build_dc.py
    backtest and stored in ``params_path`` — time decay xi, shrinkage l2,
    goals-vs-xG blend mix, and the prior the penalty shrinks toward. xG is
    attached from ``events_path`` when the file exists, so the blend works
    as tuned; without it the rates fall back to goals. Returns (model, info)."""
    committed = DixonColes.load(params_path)
    matches, xg_attached = fit_matches(matches_summary_df, events_path)
    model = DixonColes.fit(matches, asof=asof, xi=committed.xi, l2=committed.l2, mix=committed.mix,
                           prior=committed.prior)
    info = {
        'refit': True,
        'xg_attached': xg_attached,
        'xg_coverage': float(matches['xg_h'].notna().mean()) if xg_attached else 0.0,
        'hyperparameters_from': os.path.basename(params_path),
    }
    return model, info


def model_meta(model, info=None):
    """What season_simulation.pkl records about the fit it drew from."""
    d = {
        'name': 'dixon_coles_v1', 'asof': model.asof, 'n_matches': int(model.n_matches),
        'home_adv': float(model.home_adv), 'rho': float(model.rho),
        'xi': float(model.xi), 'l2': float(model.l2), 'mix': float(model.mix),
        'prior': getattr(model, 'prior', 'zero'),
        'refit': False, 'xg_attached': False,
    }
    if info:
        d.update(info)
    return d
