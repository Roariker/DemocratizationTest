"""Maps and charts. All maps use the Equal Earth projection, so areas are comparable."""

from __future__ import annotations

import geopandas as gpd
import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from . import config as cfg  # noqa: E402
from .analysis import Analysis  # noqa: E402

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NO_DATA = "#efefef"
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
FIFTHS = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
FIFTH_NAMES = ["Lowest fifth", "2nd", "Middle", "4th", "Highest fifth"]
# Rows: beyond-human share low to high. Columns: income low to high.
BIVARIATE = [
    ["#c4c4c4", "#ace4e4", "#5ac8c8"],
    ["#dfb0d6", "#a5add3", "#5698b9"],
    ["#be64ac", "#8c62aa", "#3b4994"],
]
CREDIT = (
    "Data: Anthropic Economic Index v1.0 (release-2026-10), World Bank, Eurostat. "
    "Borders: Natural Earth; they imply no position on disputed territory."
)

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": AXIS,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "font.size": 10,
    }
)  # fmt: skip


def heading(fig, title: str, subtitle: str, top: float = 0.975) -> None:
    fig.text(0.03, top, title, fontsize=16, weight="bold", va="top")
    fig.text(0.03, top - 0.42 / fig.get_figheight(), subtitle, fontsize=10.5, color=MUTED, va="top")
    fig.text(0.03, 0.012, CREDIT, fontsize=7.5, color=MUTED, va="bottom")


def save(fig, name: str) -> None:
    cfg.FIGURES.mkdir(exist_ok=True)
    fig.savefig(cfg.FIGURES / name, dpi=160, facecolor="white")
    plt.close(fig)


def fifths(values: pd.Series) -> pd.Series:
    """0 (lowest) to 4 (highest); ranking first keeps ties from breaking the bins."""
    return pd.qcut(values.dropna().rank(method="first"), 5, labels=False)


def signed(value: float) -> str:
    return f"{value:+.2f}".replace("-", "\u2212")


def panel(fig, bottom: float, height: float, title: str, note: str):
    """A map panel whose title and statistics sit above the map, clear of the Arctic."""
    fig.text(0.03, bottom + height + 0.026, title, fontsize=12.5, weight="bold")
    fig.text(0.03, bottom + height + 0.007, note, fontsize=10, color=MUTED)
    return fig.add_axes((0.02, bottom, 0.96, height))


def draw_world(ax, world: gpd.GeoDataFrame, colors: pd.Series) -> None:
    world.plot(
        ax=ax, color=world["iso3"].map(colors).fillna(NO_DATA), edgecolor="white", linewidth=0.35
    )
    ax.set_axis_off()
    ax.set_xlim(-15_500_000, 17_000_000)
    ax.set_ylim(-6_900_000, 8_300_000)


def legend(ax, items: dict[str, str], **kwargs) -> None:
    handles = [Patch(facecolor=color, label=label) for label, color in items.items()]
    options = {"loc": "lower left", "frameon": False, "fontsize": 9, "labelcolor": INK}
    ax.legend(handles=handles, **(options | kwargs))


def flip_maps(result: Analysis, world: gpd.GeoDataFrame) -> None:
    fig = plt.figure(figsize=(10, 11.2))
    heading(
        fig,
        "The map flipped: who brings Claude work they couldn't do alone",
        "Countries ranked by the share of Claude chats judged impossible for a person without AI.\n"
        "Colors rank countries within each period, because the overall level also rose sharply.",
    )
    medians = result.summary["median_beyond_pct"]
    links = result.summary["income_link"]
    for row, (key, column, period) in enumerate(
        [("early", "beyond_2024", "May–Oct 2024"), ("late", "beyond_2026", "May–Oct 2026")]
    ):
        direction = "richer countries rank higher" if row == 0 else "poorer countries rank higher"
        note = (
            f"Typical country: {medians[key]:.1f}% of chats   |   "
            f"Correlation with income: {signed(links[key]['rho'])}"
        )
        ax = panel(fig, 0.47 - row * 0.435, 0.375, f"{period}: {direction}", note)
        draw_world(ax, world, fifths(result.countries[column]).map(dict(enumerate(FIFTHS))))
        legend(ax, dict(zip(FIFTH_NAMES, FIFTHS, strict=True)) | {"Not published": NO_DATA})
    save(fig, "1_flip_maps.png")


def balanced_link(result: Analysis, measure: str) -> pd.DataFrame:
    rows = result.monthly
    return rows[(rows["sample"] == "balanced") & (rows["measure"] == measure)]


def flip_timeline(result: Analysis) -> None:
    beyond = balanced_link(result, "beyond_pct")
    usage = balanced_link(result, "usage_index")
    fig = plt.figure(figsize=(10, 5.8))
    heading(
        fig,
        "What people do with Claude flipped. Who uses it most did not.",
        "Monthly correlation with a country's income "
        f"(same {beyond['n'].iloc[0]} countries throughout, 95% intervals shaded)",
    )
    ax = fig.add_axes((0.08, 0.13, 0.88, 0.7))
    ax.axhline(0, color=INK, linewidth=1)
    for data, color in ((usage, ORANGE), (beyond, BLUE)):
        x = pd.to_datetime(data["month"])
        ax.fill_between(x, data["low"], data["high"], color=color, alpha=0.15, linewidth=0)
        ax.plot(x, data["rho"], color=color, linewidth=2)
        ax.annotate(
            signed(data["rho"].iloc[-1]), (x.iloc[-1], data["rho"].iloc[-1]),
            xytext=(6, 0), textcoords="offset points", va="center", weight="bold",
        )  # fmt: skip
    start = pd.Timestamp("2024-08-01")
    ax.text(start, 0.92, "Claude use per person", weight="bold", va="center")
    ax.text(start, 0.05, "Beyond-human share of chats", weight="bold", va="center")
    change = pd.Timestamp("2026-04-01")
    ax.axvline(change, color=AXIS, linewidth=1)
    ax.text(change, 0.27, " Anthropic changes\n chat sampling", color=MUTED, fontsize=9)
    ax.set_xlim(pd.Timestamp("2024-03-10"), pd.Timestamp("2026-12-15"))
    ax.set_ylim(-1, 1)
    ax.set_ylabel("\u2190 Higher in poorer countries      Higher in richer countries \u2192")
    ax.grid(axis="x", visible=False)
    save(fig, "2_flip_timeline.png")


def apps_first(result: Analysis) -> None:
    fig = plt.figure(figsize=(10, 5.6))
    heading(
        fig,
        "Lower-income countries were already building more; then the work changed",
        "Average of countries in each income third, same countries in every month",
    )
    colors = {"Lower-income": BLUE, "Middle": ORANGE, "Higher-income": AQUA}
    panels = [
        ("app_pct", "Chats that produce an app or website (%)"),
        ("beyond_pct", "Chats judged impossible without AI (%)"),
    ]
    for i, (column, title) in enumerate(panels):
        ax = fig.add_axes((0.06 + i * 0.49, 0.13, 0.41, 0.62))
        for name, color in colors.items():
            rows = result.income_groups[result.income_groups["income_third"] == name]
            ax.plot(pd.to_datetime(rows["month"]), rows[column], color=color, linewidth=2)
        flip = pd.Timestamp("2025-09-15")
        ax.axvline(flip, color=AXIS, linewidth=1)
        ax.text(flip, 0.99, "Flip ", transform=ax.get_xaxis_transform(), color=MUTED, ha="right",
                va="top", fontsize=9)  # fmt: skip
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(mpl.dates.MonthLocator(bymonth=(4, 10)))
        ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%b\n%Y"))
        ax.grid(axis="x", visible=False)
    handles = [mpl.lines.Line2D([], [], color=c, linewidth=2, label=n) for n, c in colors.items()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.022, 0.865), ncols=3,
               frameon=False)  # fmt: skip
    save(fig, "3_apps_came_first.png")


def income_map(result: Analysis, world: gpd.GeoDataFrame) -> None:
    table = result.countries[["beyond_2026", "gdp_pc_ppp"]].dropna()
    thirds = table.rank(method="first").apply(pd.qcut, q=3, labels=False)
    colors = pd.Series(
        [BIVARIATE[b][g] for b, g in thirds.to_numpy(int)], index=thirds.index, dtype=object
    )
    fig = plt.figure(figsize=(10, 6.2))
    heading(
        fig,
        "Income and beyond-human use mostly pull apart, with Gulf states the main exception",
        "Each country's third for income and for beyond-human share, May–Oct 2026",
    )
    ax = fig.add_axes((0.02, 0.04, 0.96, 0.8))
    draw_world(ax, world, colors)
    key = fig.add_axes((0.09, 0.15, 0.105, 0.105 * 10 / 6.2))
    for b in range(3):
        for g in range(3):
            key.add_patch(Rectangle((g, b), 0.96, 0.96, color=BIVARIATE[b][g]))
    key.set(xlim=(0, 3), ylim=(0, 3), xticks=[], yticks=[])
    key.spines[:].set_visible(False)
    key.set_xlabel("Higher income →", fontsize=8.5, color=INK)
    key.set_ylabel("More beyond-\nhuman use →", fontsize=8.5, color=INK)
    legend(ax, {"Not published": NO_DATA}, bbox_to_anchor=(0.06, -0.02))
    save(fig, "4_income_and_use.png")


def cluster_maps(result: Analysis, world: gpd.GeoDataFrame) -> None:
    fig = plt.figure(figsize=(10, 11.2))
    heading(
        fig,
        "Neighbors look alike, even at the same income",
        "Local Moran's I clusters, May–Oct 2026, 5% false discovery rate",
    )
    labels = {"High, neighbours high": RED, "Low, neighbours low": BLUE}
    moran = result.summary["moran"]
    for row, (column, title, key) in enumerate(
        [
            ("cluster", "Beyond-human share", "late"),
            ("cluster_given_income", "After removing what income predicts", "late_given_income"),
        ]
    ):
        note = f"Overall Moran's I = {moran[key]['I']:.2f} (0 means no clustering)"
        ax = panel(fig, 0.48 - row * 0.44, 0.385, title, note)
        tested = result.countries[column].dropna()
        draw_world(ax, world, tested.map(labels).fillna(AXIS))
        legend(ax, {"High cluster": RED, "Low cluster": BLUE, "No significant cluster": AXIS,
                    "Not published": NO_DATA})  # fmt: skip
    save(fig, "5_spatial_clusters.png")


def satisfaction_chart(result: Analysis) -> None:
    table = result.countries.dropna(subset=["job_satisfaction", "beyond_2026"])
    stats = result.summary["job_satisfaction"]
    raw, given = stats["beyond"], stats["beyond_given_income"]
    fig = plt.figure(figsize=(10, 6))
    heading(
        fig,
        "Side question: job satisfaction doesn't add a clear explanation",
        f"{raw['n']} countries in Eurostat's survey. Correlation {signed(raw['rho'])}, but "
        f"{signed(given['rho'])} at equal income "
        f"(95% interval {signed(given['low'])} to {signed(given['high'])})",
    )
    ax = fig.add_axes((0.08, 0.13, 0.88, 0.7))
    ax.scatter(table["job_satisfaction"], table["beyond_2026"], s=60, color=BLUE,
               edgecolor="white", linewidth=1.5, zorder=3)  # fmt: skip
    named = {"TUR", "SRB", "MKD", "ALB", "CHE", "IRL", "FIN", "ROU", "DEU", "BGR"}
    for iso3, row in table.iterrows():
        if iso3 in named:
            ax.annotate(row["country"], (row["job_satisfaction"], row["beyond_2026"]),
                        xytext=(7, -13 if iso3 == "FIN" else 4), textcoords="offset points",
                        fontsize=9)  # fmt: skip
    ax.set_xlabel("Average job satisfaction, 0–10 (Eurostat, 2023)")
    ax.set_ylabel("Chats judged impossible without AI (%), May–Oct 2026")
    save(fig, "6_job_satisfaction.png")


def animation(result: Analysis, world: gpd.GeoDataFrame) -> None:
    """Three-month rolling ranks, so single noisy months do not flicker."""
    wide = result.panel.pivot(index="iso3", columns="month", values="beyond_pct")
    smooth = wide.T.rolling(3).mean().T.dropna(axis=1, how="all")
    rho = balanced_link(result, "beyond_pct").set_index("month")["rho"]
    fig = plt.figure(figsize=(8, 5))
    ax = fig.add_axes((0.02, 0.05, 0.96, 0.78))
    fig.text(0.03, 0.965, "Who brings Claude work they couldn't do alone?", fontsize=14,
             weight="bold", va="top")  # fmt: skip
    note = fig.text(0.03, 0.895, "", fontsize=10.5, color=MUTED, va="top")
    fig.text(0.03, 0.015, CREDIT, fontsize=5.8, color=MUTED)
    months = list(smooth.columns)

    def frame(month: str) -> None:
        ax.clear()
        draw_world(ax, world, fifths(smooth[month]).map(dict(enumerate(FIFTHS))))
        legend(ax, dict(zip(FIFTH_NAMES, FIFTHS, strict=True)) | {"Not published": NO_DATA},
               fontsize=7.5)  # fmt: skip
        label = pd.Timestamp(month).strftime("%B %Y")
        note.set_text(
            f"3 months to {label}   |   Income correlation that month: {signed(rho[month])}"
        )

    movie = FuncAnimation(fig, frame, frames=months + months[-1:] * 5)
    movie.save(cfg.FIGURES / "flip.gif", writer=PillowWriter(fps=3), dpi=90)
    plt.close(fig)


def draw_all(result: Analysis) -> None:
    world = result.borders.to_crs("EPSG:8857")
    flip_maps(result, world)
    flip_timeline(result)
    apps_first(result)
    income_map(result, world)
    cluster_maps(result, world)
    satisfaction_chart(result)
    coarse = world.assign(geometry=world.simplify(20_000))  # enough detail for a small GIF
    animation(result, coarse)
