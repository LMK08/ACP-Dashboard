"""theme.py — the one place the dashboard's colours and figure conventions live.

Every plotter (app.py, opposition_report.py, obv_viz.py, pitch_visualizations.py,
pitch_interactive.py) and the CSS block read from here. Before 2026-09 the
same hexes were re-typed per module (the four radar colours in two files, the
cream pitch ground in four, the xG colour ramp in five places), which is why
the Team Analysis <-> Opposition Report parity rule had to police colours by
hand. Change a colour HERE; bump app.FIGURE_CACHE_VERSION so cached PNGs
re-render.

Two creams and two inks are deliberate: the page ground / text (CSS) and the
figure ground / ink (matplotlib) were tuned separately and are kept as-is.
"""
import re

# ---------------------------------------------------------------------------
# Grounds and ink
# ---------------------------------------------------------------------------
FIGURE_BG = '#f5f1e9'      # matplotlib / plotly figure and pitch ground (cream)
FIGURE_INK = '#1c2321'     # figure text and marks
PAGE_BG = '#F8F5F0'        # CSS --bg
PAGE_BG_WARM = '#F0ECE4'   # CSS --bg-warm
PAGE_CARD = '#FFFFFF'      # CSS --card
PAGE_SIDEBAR = '#1a1a1a'   # CSS --sidebar
PAGE_INK = '#1a1a1a'       # CSS --ink
PAGE_INK_2 = '#5c5650'     # CSS --ink-2
PAGE_INK_3 = '#9a948d'     # CSS --ink-3
PAGE_BORDER = '#DDD8D0'    # CSS --border
PAGE_BORDER_LIGHT = '#EBE7E1'
FONT_STACK = "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"

# Pitch drawing
PITCH_LINE_MPL = '#5a5a5a'   # mplsoccer line colour (black until 2026-12: one grey with the Plotly pitches)
PITCH_LINE_PLOTLY = '#5a5a5a'

# ---------------------------------------------------------------------------
# ONE MEANING PER COLOUR (RULE, 2026-11 UX pass)
#
#   green   FOCUS     the team or player the chart is about, and a GOOD
#                     outcome for it: won, accurate, successful, ahead
#   red     OPPONENT  the other side / "against", and a BAD outcome:
#                     lost, failed, behind, a red card
#   grey    CONTEXT   everyone else: other teams, the league average, a draw
#   blue + orange     a PAIR with no good or bad in it: home and away in a
#                     match, the two leagues, the two ends of a value scale
#                     (blue below zero, orange above)
#
# So: never draw a good outcome in red, another team in green, or the away
# side in red (the away side may be us). Two families are outside the rule
# and say so in their own legend: the HEAT ramps, which run cold to hot and
# end in red for "more" (xG of a shot, density maps), and the RADAR colours
# below, which name a kind of metric. A radar colour changes only after
# Lucas has seen it (radar rule).
# ---------------------------------------------------------------------------
FOCUS = '#1a472a'          # the team the chart is about (dark green)
OPPONENT = '#a63a46'       # the other side / "against"
CONTEXT = '#8d968e'        # league average, other teams
GRID = '#ddd8c9'           # gridlines on the cream ground
GOOD = FOCUS               # a good outcome for the subject of the chart
BAD = OPPONENT             # a bad outcome for it
ORANGE = '#e8590c'         # the partner of blue in a pair
HOME_BLUE = '#0077b6'      # match charts: the home side
AWAY = ORANGE              # match charts: the away side (red until 2026-11)
# The two leagues, wherever both are on one chart
LEAGUE_COLORS = {'L3': HOME_BLUE, 'Camp': ORANGE}
# corner delivery zones (plot_corner_analysis): four zones and 'other'
CORNER_FAR_POST = '#e9b949'
CORNER_ZONE_COLORS = {'Short': HOME_BLUE, 'Near Post': ORANGE, 'Middle': OPPONENT,
                      'Far Post': CORNER_FAR_POST, 'Other': CONTEXT}
# metric categories on the player radars and the ACP Index card (label colour,
# legend and the distribution strips). Named matplotlib colours until 2026-12.
CATEGORY_DRIBBLING = '#6a4c93'
CATEGORY_GOALKEEPING = '#2a9d8f'
CATEGORY_OFF_BALL = '#7ECE2B'
CATEGORY_OUTPUT = '#2f7d4f'
RADAR_CATEGORY_COLORS = {'output': CATEGORY_OUTPUT, 'passing': ORANGE, 'defensive': OPPONENT,
                         'dribbling': CATEGORY_DRIBBLING, 'goalkeeping': CATEGORY_GOALKEEPING,
                         'off_ball_defending': CATEGORY_OFF_BALL, 'team': HOME_BLUE}


def rgba(hex_colour, alpha):
    """'#1a472a', 0.18 -> 'rgba(26,71,42,0.18)' (a Plotly fill)."""
    h = hex_colour.lstrip('#')
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"

# ---------------------------------------------------------------------------
# The four team radars — SAME colours on Team Analysis, Opposition Report, PDF
# ---------------------------------------------------------------------------
RADAR_OFFENSIVE = '#e60000'
RADAR_DISTRIBUTION = '#0077b6'
RADAR_DEFENSIVE = '#52A736'
RADAR_SET_PIECE = '#ff8c00'
RADAR_COLORS = {
    'Offensive': RADAR_OFFENSIVE,
    'Distribution': RADAR_DISTRIBUTION,
    'Defensive': RADAR_DEFENSIVE,
    'Set Piece': RADAR_SET_PIECE,
}

# Player Comparison: Player A / Player B on the overlaid radar, and the same
# two colours on the page's player cards and stats tables
COMPARE_A = '#0077b6'      # blue
COMPARE_B = '#A67B5B'      # light coffee

# ---------------------------------------------------------------------------
# Colour ramps
# ---------------------------------------------------------------------------
# xG of a shot, anchored at XG_MAX (0.8): the same six stops drive the
# matplotlib shot maps (app.py) and the plotly shot map (pitch_interactive).
XG_MAX = 0.8
XG_COLORS = ['#03045e', '#ade8f4', '#fff3b0', '#ff8c00', '#e63946', '#800f2f']
XG_NODES = [0.0, 0.125, 0.25, 0.5, 0.75, 1.0]   # = xG 0 / .1 / .2 / .4 / .6 / .8 over XG_MAX
XG_COLORSCALE = [[n, c] for n, c in zip(XG_NODES, XG_COLORS)]   # plotly form

# GPA / OBV action value: diverging, negative <- grey -> positive. Blue to
# ORANGE since 2026-11: the positive end was red, which read as "bad".
VALUE_NEG = '#2166ac'
VALUE_MID = '#b8b2a7'
VALUE_POS = ORANGE
VALUE_COLORSCALE = [[0.0, VALUE_NEG], [0.5, VALUE_MID], [1.0, VALUE_POS]]

# ---------------------------------------------------------------------------
# Shadow-team scouting grades
# ---------------------------------------------------------------------------
SHADOW_TAG_COLORS = {
    'A - No Brainer': '#2ecc71',
    'B - Possible Starter': '#3498db',
    'C - Quality Depth Squad': '#f1c40f',
    'D - Quality but Injury Prone': '#e74c3c',
    'E - Depth from Lisbon': '#9b59b6',
}

# ---------------------------------------------------------------------------
# Figure conventions
# ---------------------------------------------------------------------------
DPI = 200


# ---------------------------------------------------------------------------
# Metric cards: word values fit whole
# ---------------------------------------------------------------------------
# A st.metric value is bold Source Sans at up to 1.7rem and wraps at word
# breaks (app.py CSS). A row of cards inside a container keyed
# metric_fit_key(...) caps that font at card width / its longest word's
# width in em (one CSS rule per half-em bucket, metric_fit_css), so
# 'Conventional' or 'Mozambique' never breaks mid-letter in a narrow card
# while a row of short values keeps the full size. Letter widths measured
# from the font (2026-10): i / l / t / r 0.28-0.40 em, capitals up to
# 0.68, m / w / M / W / % 0.76-0.86 — each class is rounded up, so the
# estimate runs ~7-12% wide ('Conventional' 6.3 em vs 5.9 measured).
_FIT_NARROW = set("fijlrtI\u00ed.,-\u00b7'\u2019:")
_FIT_WIDE = set("mwMW%")
METRIC_FIT_TENTHS = range(30, 85, 5)     # 3.0 ... 8.0 em, half-em steps


def _word_em(word):
    return sum(0.34 if ch in _FIT_NARROW else 0.86 if ch in _FIT_WIDE
               else 0.68 if ch.isupper() else 0.58 for ch in word)


def metric_fit_key(name, *values):
    """Container key ('mfit<tenths of an em>_<name>') sizing the metric
    values inside it so the longest word among `values` fits its card.
    A line breaks after a hyphen, so 'Guinea-Bissau' counts as two words."""
    words = [w for v in values for w in re.split(r'(?<=-)|\s+', str(v)) if w]
    em = max((_word_em(w) for w in words), default=0.0)
    tenths = next((t for t in METRIC_FIT_TENTHS if em * 10 <= t),
                  METRIC_FIT_TENTHS[-1])
    return f"mfit{tenths}_{name}"


def metric_fit_css():
    """The bucket rules metric_fit_key's keys select (cqi = 1% of the
    card's width; a key's class is 'st-key-<key>')."""
    return "\n".join(
        f'[class*="st-key-mfit{t}_"] [data-testid="stMetric"] '
        f'[data-testid="stMetricValue"] > div '
        f'{{ font-size: clamp(1rem, {1000 / t:.2f}cqi, 1.7rem); }}'
        for t in METRIC_FIT_TENTHS)


# Rows of cards whose st.metric "delta" slot holds a TEXT NOTE, not a change
# ("83% fit", "26/27 · Atlético CP", "9 played · goal difference +11";
# always delta_color="off"). Streamlit draws an up-arrow in front of any
# non-negative delta text, which means nothing there. Each entry is a
# fragment of the row's container key (a key's class is 'st-key-<key>').
# Real changes keep their arrow (the Match Predictor's backtest cards).
METRIC_NOTE_KEY_FRAGMENTS = ('_profile_head', '_cmp_style_', 'home_tiles')


def metric_note_css():
    """Hides the arrow in the note rows listed in METRIC_NOTE_KEY_FRAGMENTS."""
    return ", ".join(
        f'[class*="st-key-"][class*="{frag}"] [data-testid="stMetricDelta"] svg'
        for frag in METRIC_NOTE_KEY_FRAGMENTS) + " { display: none !important; }"


def profile_head_css():
    """The profile header's grey delta lines wrap instead of cutting off
    ('26/27 · Atlético CP'); the row's container key ends '_profile_head'."""
    return '[class*="_profile_head"] [data-testid="stMetricDelta"] > div { white-space: normal; }'
