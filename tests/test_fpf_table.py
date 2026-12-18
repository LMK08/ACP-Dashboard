"""FPF tiebreaks (Regulamento Liga 3 2026/27, Art. 17): head-to-head before
goal difference, sequential for three or more clubs, bonus points count as
points but not in the head-to-head, and a tie left level is settled by lot."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.scoreline.fpf_table import fpf_order  # noqa: E402


def test_head_to_head_beats_goal_difference():
    # X and Y both on 3 points; Y's goal difference is +4, X's 0, but X won the meeting
    results = [('X', 'Y', 1, 0), ('Y', 'W', 5, 0), ('Z', 'W', 1, 0), ('Z', 'X', 1, 0)]
    assert fpf_order(['W', 'X', 'Y', 'Z'], results) == ['Z', 'X', 'Y', 'W']


def test_three_level_clubs_go_on_to_the_next_criterion():
    # A, B, C all on 6 points. Head-to-head points among the three: A 6, B 1,
    # C 1, so A is first. B and C go on to criterion b, head-to-head goal
    # difference between the two of them (2-2: level), then c, the phase's
    # goal difference: C +2, B 0. Restarting the three-club mini-table instead
    # would have put B (-1) above C (-3).
    results = [('A', 'B', 1, 0), ('A', 'C', 3, 0), ('B', 'C', 2, 2),
               ('B', 'O', 1, 0), ('B', 'P', 0, 0), ('B', 'Q', 0, 0),
               ('C', 'O', 5, 0), ('C', 'P', 0, 0), ('C', 'Q', 0, 0)]
    order = fpf_order(['A', 'B', 'C', 'O', 'P', 'Q'], results)
    assert order[:3] == ['A', 'C', 'B']


def test_bonus_points_count_but_not_in_head_to_head():
    # Maintenance series: M starts on 3 bonus points, N on 0; N beats M
    assert fpf_order(['M', 'N'], [('N', 'M', 1, 0)], start_pts={'M': 3, 'N': 0}) == ['N', 'M']
    assert fpf_order(['M', 'N'], [], start_pts={'M': 3, 'N': 0}) == ['M', 'N']


def test_level_after_every_criterion_goes_to_lot():
    results = [('A', 'B', 1, 1), ('B', 'A', 1, 1)]
    assert fpf_order(['B', 'A'], results) == ['A', 'B']        # no rng: by name
    rng = np.random.default_rng(0)
    seen = {tuple(fpf_order(['A', 'B'], results, rng=rng)) for _ in range(50)}
    assert seen == {('A', 'B'), ('B', 'A')}


def test_matches_with_an_outside_club_are_ignored():
    assert fpf_order(['A', 'B'], [('A', 'Z', 0, 9), ('B', 'Z', 0, 1)]) == ['A', 'B']


def test_order_is_a_permutation_sorted_by_points():
    rng = np.random.default_rng(1)
    teams = list('ABCDEFGH')
    results = [(h, a, int(rng.integers(0, 4)), int(rng.integers(0, 4)))
               for h in teams for a in teams if h != a]
    order = fpf_order(teams, results, rng=rng)
    assert sorted(order) == teams
    pts = {t: 0 for t in teams}
    for h, a, x, y in results:
        pts[h] += 3 if x > y else 1 if x == y else 0
        pts[a] += 3 if y > x else 1 if x == y else 0
    assert [pts[t] for t in order] == sorted(pts.values(), reverse=True)
