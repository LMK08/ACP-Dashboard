"""The shared head of a figure: who it is about, what it shows, and a rule
under them, left-aligned above the drawing (2026-12, the look Lucas approved
on the team radars). The WORDS are the caller's title, unchanged: a title
written 'Atlético CP — Average Positions' is drawn as the name in bold with
'Average Positions' under it."""
import theme

NAME_SIZE = 17
WHAT_SIZE = 11.5
SEPARATOR = ' — '
HEAD_GID = 'fig_frame_head'


def _split(text, what):
    text = '' if text is None else str(text)
    if what is not None:
        return text.strip(), str(what).strip()
    name, sep, rest = text.partition(SEPARATOR)
    return name.strip(), (rest.strip() if sep else '')


def title(ax, text, what=None, color=None, scale=1.0, width=1.0):
    """Draw `text` above `ax` in place of ax.set_title. `what` gives the second
    line outright (for titles that are not written 'name — what'); `width` is
    how far the rule runs, in axes widths (a head over several panels).
    Heights are in points above the axes' top edge, so the head looks the same
    over a tall pitch and over a short strip."""
    from matplotlib.transforms import ScaledTranslation
    ax.set_title('')
    for old in [a for a in list(ax.texts) + list(ax.lines) if a.get_gid() == HEAD_GID]:
        old.remove()                              # a caller that re-titles a finished figure replaces the head
    fig = ax.figure
    fig.set_facecolor(theme.FIGURE_BG)            # one ground for the head and the drawing
    name, what = _split(text, what)
    color = color or theme.FOCUS

    def up(points):
        return ax.transAxes + ScaledTranslation(0, points * scale / 72.0, fig.dpi_scale_trans)

    kw = dict(ha='left', va='bottom', clip_on=False, gid=HEAD_GID)
    if what:
        lines = what.count('\n') + 1
        ax.text(0, 1, what, transform=up(11), fontsize=WHAT_SIZE * scale, color=theme.PAGE_INK_2,
                linespacing=1.25, **kw)
        ax.text(0, 1, name, transform=up(11 + lines * WHAT_SIZE * 1.3 + 4), fontsize=NAME_SIZE * scale,
                fontweight='bold', color=theme.FIGURE_INK, **kw)
    else:
        ax.text(0, 1, name, transform=up(11), fontsize=(NAME_SIZE - 3) * scale, fontweight='bold',
                color=theme.FIGURE_INK, **kw)
    ax.plot([0, width], [1, 1], transform=up(5), color=color, lw=2.2 * scale, clip_on=False,
            solid_capstyle='butt', gid=HEAD_GID)


def style_axes(ax, grid='both'):
    """A chart with x and y axes on the cream ground: no box, quiet axis lines
    and ticks, a light grid behind the marks. Touches no data and no limits."""
    ax.figure.set_facecolor(theme.FIGURE_BG)
    ax.set_facecolor(theme.FIGURE_BG)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(theme.GRID)
        ax.spines[side].set_linewidth(1.2)
    ax.tick_params(colors=theme.PAGE_INK_2, length=0)
    ax.xaxis.label.set_color(theme.PAGE_INK_2)
    ax.yaxis.label.set_color(theme.PAGE_INK_2)
    if grid:
        ax.grid(True, axis=grid, color=theme.GRID, linewidth=0.8, linestyle='-', alpha=1.0)
        ax.set_axisbelow(True)
    else:
        ax.grid(False)


def style_polar(ax):
    """A player radar's ring: the page's lighter ground inside, quiet rings and
    spokes, no heavy outer line. Touches no value and no label text."""
    ax.set_facecolor(theme.PAGE_BG)
    ax.figure.set_facecolor(theme.FIGURE_BG)
    ax.grid(color=theme.GRID, linewidth=0.9)
    ax.spines['polar'].set_color(theme.GRID)
    ax.spines['polar'].set_linewidth(1.6)


def style_strip(ax):
    """One distribution strip beside a radar: open at the top and right, quiet
    frame, the page's lighter ground."""
    ax.set_facecolor(theme.PAGE_BG)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(theme.GRID)
    ax.tick_params(colors=theme.PAGE_INK_2, length=0)


def plotly_head(fig, text, sub=None, what=None, color=None, name_px=16, lift=0, xshift=0):
    """The same head on a Plotly figure: name in bold with what it shows beside
    it, the caller's sub-line under them, then the rule. Pinned in pixels above
    the plot area, so it needs a top margin of 72 px or more."""
    name, what = _split(text, what)
    head = f'<b>{name}</b>' + (f'  <span style="font-size:12.5px;color:{theme.PAGE_INK_2}">{what}</span>' if what else '')
    kw = dict(xref='paper', yref='paper', x=0.0, y=1.0, yanchor='bottom', xanchor='left', showarrow=False,
              xshift=xshift)
    fig.add_annotation(text=head, yshift=(30 if sub else 12) + lift,
                       font=dict(size=name_px, color=theme.FIGURE_INK), **kw)
    if sub:
        fig.add_annotation(text=sub, yshift=12 + lift, font=dict(size=11, color=theme.PAGE_INK_2), **kw)
    # the rule: a zero-height annotation box with a top border, so it is pinned
    # in pixels like the text (a shape in paper units would move with the height)
    fig.add_annotation(text='', yshift=6 + lift, width=10000, height=1, bordercolor='rgba(0,0,0,0)',
                       bgcolor=color or theme.FOCUS, borderpad=0, **kw)
    return fig
