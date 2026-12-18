"""League-table order under the FPF tiebreak rules (Regulamento Liga 3
Placard 2026/27, Art. 17).

Clubs level on points in the same série are separated, in order, by:

  a) points in the matches between the tied clubs in this phase
  b) goal difference in those matches
  c) goal difference over the whole phase
  d) most wins in the phase
  e) most goals scored in the phase
  f) fewest goals conceded in the phase

Art. 17(8): with three or more clubs level, the same criteria apply in the
same order; once a criterion separates some of them, the clubs still level
go on to the NEXT criterion (it does not restart at a). Here the head-to-head
criteria are always computed among the clubs still level at that point.

Criteria g) to o) (the same figures over the whole competition, then cards,
then the players' average age) and the deciding match of Art. 17(9) are not
modelled: a tie still level after f) is settled by lot (``rng``), or by
name when no ``rng`` is given (the real table, where
simulate_season.FIRST_STAGE_POSITION_OVERRIDES can still set the order).

Pure Python; no numpy, pandas or Streamlit.
"""


def _stats(teams, results, start_pts):
    s = {t: {'pts': (start_pts or {}).get(t, 0), 'gf': 0, 'ga': 0, 'w': 0} for t in teams}
    for h, a, hg, ag in results:
        if h not in s or a not in s:
            continue
        s[h]['gf'] += hg
        s[h]['ga'] += ag
        s[a]['gf'] += ag
        s[a]['ga'] += hg
        if hg > ag:
            s[h]['pts'] += 3
            s[h]['w'] += 1
        elif hg < ag:
            s[a]['pts'] += 3
            s[a]['w'] += 1
        else:
            s[h]['pts'] += 1
            s[a]['pts'] += 1
    return s


def _head_to_head(group, results):
    """{team: (points, goal difference)} in the matches between ``group``."""
    g = set(group)
    out = {t: [0, 0] for t in group}
    for h, a, hg, ag in results:
        if h in g and a in g:
            out[h][1] += hg - ag
            out[a][1] += ag - hg
            if hg > ag:
                out[h][0] += 3
            elif hg < ag:
                out[a][0] += 3
            else:
                out[h][0] += 1
                out[a][0] += 1
    return out


def _criteria(stats, results):
    """The Art. 17(7) a)-f) keys, higher is better, each a function of the
    clubs still level."""
    return [
        lambda grp: {t: v[0] for t, v in _head_to_head(grp, results).items()},          # a
        lambda grp: {t: v[1] for t, v in _head_to_head(grp, results).items()},          # b
        lambda grp: {t: stats[t]['gf'] - stats[t]['ga'] for t in grp},                  # c
        lambda grp: {t: stats[t]['w'] for t in grp},                                     # d
        lambda grp: {t: stats[t]['gf'] for t in grp},                                    # e
        lambda grp: {t: -stats[t]['ga'] for t in grp},                                   # f
    ]


def _resolve(group, crit, k, rng):
    if len(group) == 1:
        return list(group)
    if k == len(crit):
        group = sorted(group)   # deterministic before the lot
        if rng is not None:
            idx = rng.permutation(len(group))
            group = [group[i] for i in idx]
        return group
    key = crit[k](group)
    out = []
    for val in sorted(set(key.values()), reverse=True):
        out.extend(_resolve([t for t in group if key[t] == val], crit, k + 1, rng))
    return out


def fpf_order(teams, results, start_pts=None, rng=None):
    """``teams`` best first.

    ``results``: (home, away, home goals, away goals) for every match of the
    phase played so far (real and simulated); matches involving a club not in
    ``teams`` are ignored. ``start_pts``: points a club starts the phase with
    (the maintenance-series bonus). ``rng``: a numpy Generator for the lot
    that settles a tie still level after criterion f)."""
    teams = list(teams)
    stats = _stats(teams, results, start_pts)
    crit = _criteria(stats, results)
    out = []
    for p in sorted({stats[t]['pts'] for t in teams}, reverse=True):
        out.extend(_resolve([t for t in teams if stats[t]['pts'] == p], crit, 0, rng))
    return out
