"""Visualization utilities for shadow fleet flag transition analysis."""

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import datetime
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd

PROJ     = ccrs.Robinson()
DATA_CRS = ccrs.PlateCarree()

cmap_in  = plt.colormaps['Blues']
cmap_out = plt.colormaps['Oranges']


def plot_builddate_by_flag(
    records: list[dict],
    min_n: int = 2,
    figsize: tuple[int, int] = (14, 10),
    filename: str = 'builddate_by_flag',
) -> None:
    """Plot vessel age distribution as horizontal boxplots grouped by current flag.

    Args:
        records: List of vessel dicts, each with 'buildDate' and 'flag' keys.
        min_n: Minimum number of vessels per flag to include in the plot.
        figsize: Figure dimensions (width, height) in inches.
        filename: Output filename (without extension) saved to ../figs/.
    """
    current_year = datetime.datetime.now().year
    rows = []
    for r in records:
        year = r.get('buildDate')
        if not year:
            continue
        try:
            year = int(year)
        except (ValueError, TypeError):
            continue
        age = current_year - year
        for f in (r.get('flag') or []):
            rows.append({'flag': f.upper(), 'age': age})

    df = pd.DataFrame(rows)
    counts = df.groupby('flag')['age'].count()
    valid  = counts[counts >= min_n].index
    df     = df[df['flag'].isin(valid)]

    # Order by median age (youngest first)
    order   = df.groupby('flag')['age'].median().sort_values().index
    grouped = [df[df['flag'] == f]['age'].values for f in order]

    fig, ax = plt.subplots(figsize=figsize, facecolor='white')

    ax.boxplot(
        grouped,
        vert=False,
        patch_artist=True,
        labels=order,
        widths=0.5,
        flierprops=dict(marker='o', markersize=6, alpha=0.6,
                        markerfacecolor='#9ecae1', markeredgecolor='#2171b5',
                        markeredgewidth=0.8),
        medianprops=dict(color='#1a1a2e', linewidth=2),
        boxprops=dict(facecolor='#dadaeb', edgecolor='#aaaaaa', linewidth=0.8),
        whiskerprops=dict(color='#aaaaaa', linewidth=0.8),
        capprops=dict(color='#aaaaaa', linewidth=0.8),
    )

    for i, vals in enumerate(grouped, start=1):
        ax.scatter(np.mean(vals), i, marker='D', color='#f4a836',
                   s=50, zorder=5, label='Mean' if i == 1 else '')

    ax.set_xlabel('Vessel age (years)', fontsize=20)
    ax.set_ylabel('Flag', fontsize=20)
    ax.set_title('Vessel age distribution by current flag',
                 fontsize=28, fontweight='bold', fontfamily='monospace', color='#1a1a2e')
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor='#dadaeb', edgecolor='#aaaaaa', label='IQR (25th-75th percentile)'),
        Line2D([0], [0], color='#aaaaaa', linewidth=1.5, label='Whiskers (min-max excl. outliers)'),
        Line2D([0], [0], color='#1a1a2e', linewidth=2, label='Median'),
        plt.scatter([], [], marker='D', color='#f4a836', s=50, label='Mean'),
        plt.scatter([], [], marker='o', color='#9ecae1', alpha=0.4, s=20, label='Outliers'),
    ]
    ax.legend(handles=legend_handles, fontsize=16, framealpha=0.9,
              edgecolor='#cccccc', loc='lower right')
    ax.tick_params(labelsize=16)
    ax.spines[['top', 'right']].set_visible(False)
    ax.xaxis.grid(True, linestyle='--', alpha=0.5)
    ax.set_axisbelow(True)

    for i, (flag, vals) in enumerate(zip(order, grouped), start=1):
        ax.text(ax.get_xlim()[0], i, f'  n={len(vals)}',
                va='center', fontsize=14, color='#888888', fontfamily='monospace')

    plt.tight_layout()
    plt.savefig(f'../figs/{filename}.png', dpi=200, bbox_inches='tight',
                pad_inches=0, facecolor='white')
    plt.show()


def plot_flag_flow_maps(G, country_geo: pd.DataFrame, figsize: tuple[int, int] = (16, 14)) -> None:
    """Plot choropleth world maps of flag in-degree and out-degree side by side.

    Args:
        G: Directed NetworkX graph with country nodes and weighted edges.
        country_geo: GeoDataFrame with country geometries and an 'ISO2' column.
        figsize: Figure dimensions (width, height) in inches.
    """
    from adjustText import adjust_text

    # ── Compute in/out degree per country ─────────────────────
    in_deg  = {node: G.in_degree(node,  weight='weight') for node in G.nodes()}
    out_deg = {node: G.out_degree(node, weight='weight') for node in G.nodes()}

    in_df  = pd.DataFrame({'ISO2': [k.upper() for k in in_deg],  'count': list(in_deg.values())})
    out_df = pd.DataFrame({'ISO2': [k.upper() for k in out_deg], 'count': list(out_deg.values())})

    # Normalise 0-1
    for df in [in_df, out_df]:
        df['norm'] = (df['count'] - df['count'].min()) / (df['count'].max() - df['count'].min())

    import matplotlib.colors as mcolors
    import matplotlib.cm as cm

    cmap_in  = cm.get_cmap('Blues')
    cmap_out = cm.get_cmap('Oranges')

    fig, axes = plt.subplots(2, 1, figsize=figsize,
                              subplot_kw={'projection': PROJ},
                              facecolor='white')
    fig.subplots_adjust(right=0.88, hspace=0.05, top=0.95)

    for ax, counts_df, cmap, label in zip(
        axes,
        [in_df, out_df],
        [cmap_in, cmap_out],
        ['In-degree (receiving flags)', 'Out-degree (emitting flags)']
    ):
        gdf = country_geo.merge(counts_df, on='ISO2', how='left')
        gdf['norm']  = gdf['norm'].fillna(0)
        gdf['count'] = gdf['count'].fillna(0)
        gdf['color'] = gdf['norm'].apply(lambda x: cmap(0.15 + x * 0.85))

        ax.set_global()
        ax.set_facecolor('#e8e8e8')
        ax.add_feature(cfeature.OCEAN,     facecolor='#e8e8e8', zorder=0)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.4, edgecolor='#999', zorder=2)
        ax.add_feature(cfeature.BORDERS,   linewidth=0.2, edgecolor='#bbb', zorder=2)
        ax.add_feature(cfeature.LAND, facecolor='#f5f5f0', zorder=0)

        for _, row in gdf.iterrows():
            try:
                facecolor = row['color'] if row['count'] > 0 else '#f5f5f0'
                ax.add_geometries(
                    [row.geometry], crs=DATA_CRS,
                    facecolor=facecolor, edgecolor='#aaaaaa',
                    linewidth=0.2, zorder=1
                )
            except Exception:
                continue

        # Labels for countries with observations
        texts = []
        for _, row in gdf[gdf['count'] > 0].iterrows():
            try:
                centroid = row.geometry.centroid
                t = ax.text(
                    centroid.x, centroid.y,
                    f"{row['ISO2']} ({row['count']:.0f})",
                    transform=DATA_CRS,
                    fontsize=8.5, fontfamily='monospace',
                    ha='center', va='center', color='#1a1a2e', zorder=6,
                    bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.5)
                )
                texts.append(t)
            except Exception:
                continue

        adjust_text(texts, ax=ax,
                    arrowprops=dict(arrowstyle='-', color='#888', lw=0.3),
                    expand_text=(1.1, 1.1))

        ax.set_title(label, fontsize=18, fontweight='bold',
                     fontfamily='monospace', color='#1a1a2e', pad=8)

        # Colorbar
        sm = cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(0, 1))
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, fraction=0.012, pad=0.01, aspect=25, shrink=0.7)
        cbar.set_label('Normalised count', fontsize=14, fontfamily='monospace')
        cbar.ax.tick_params(labelsize=12)
        cbar.set_ticks([0, 0.5, 1])
        cbar.ax.set_yticklabels(['Min', 'Mid', 'Max'], fontsize=14)

        min_val = counts_df['count'].min()
        max_val = counts_df['count'].max()
        mid_val = (min_val + max_val) / 2

        cbar.set_ticks([0, 0.5, 1])
        cbar.ax.set_yticklabels(
            [f'{min_val:.1f}', f'{mid_val:.1f}', f'{max_val:.1f}'],
            fontsize=14
        )

    fig.canvas.draw()
    ax0 = axes[0].get_position()
    ax1 = axes[1].get_position()
    center = (ax0.x0 + ax1.x1) / 2.45
    fig.text(center, 0.97, 'FLAG TRANSITION FLOWS',
             ha='center', va='top', fontsize=24, fontweight='bold',
             fontfamily='monospace', color='#1a1a2e')

    plt.tight_layout(rect=[0, 0, 0.88, 0.96])
    plt.savefig('../figs/in_out_map.png', dpi=200, bbox_inches='tight',
                pad_inches=0, facecolor='white')
    plt.show()


def plot_net_flows(
    G,
    *,
    metric: str = "ships",
    top_n: int | None = None,
    log_scale: bool = False,
    figsize: tuple[int, int] = (10, 8),
    title: str | None = None,
) -> None:
    """Plot net flow (inflow minus outflow) per flag as a horizontal bar chart.

    Args:
        G: Directed NetworkX graph with country nodes and weighted edges.
        metric: Either 'ships' (edge weight) or 'tonnage' (edge tonnage attribute).
        top_n: If set, display only the top N countries by absolute net flow.
        log_scale: If True, use symmetric log scale on the x-axis.
        figsize: Figure dimensions (width, height) in inches.
        title: Custom plot title; auto-generated if None.
    """
    if metric not in ("ships", "tonnage"):
        raise ValueError("metric must be 'ships' or 'tonnage'")
    attr = "weight" if metric == "ships" else "tonnage"
    net = {}
    for node in G.nodes():
        inflow  = sum(G[u][node].get(attr, 0) for u in G.predecessors(node) if u != node)
        outflow = sum(G[node][v].get(attr, 0) for v in G.successors(node)   if v != node)
        net[node] = inflow - outflow
    items = sorted(net.items(), key=lambda x: abs(x[1]), reverse=True)
    if top_n is not None:
        items = items[:top_n]
    if not items:
        return

    countries, values = zip(*items)
    values = np.array(values)

    colors = ['#9ecae1' if v > 0 else '#fdd0a2' for v in values]
    fig, ax = plt.subplots(figsize=figsize, facecolor='white')
    y_pos = np.arange(len(countries))
    ax.barh(y_pos, values, color=colors, edgecolor='#aaaaaa', linewidth=0.4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([c.upper() for c in countries], fontsize=14, fontfamily='monospace')
    ax.tick_params(axis='x', labelsize=16)
    ax.axvline(0, color='#555555', linewidth=1, zorder=3)
    if log_scale:
        ax.set_xscale("symlog")
    ax.set_xlabel(f"Net inflow (in - out)  [{metric}]", fontsize=18)
    if title is None:
        title = f"Net Flow of {'Ships' if metric == 'ships' else 'Tonnage'} per Flag"
    ax.set_title(title, fontsize=28, fontweight='bold', color='#1a1a2e')
    from matplotlib.patches import Patch
    ax.legend(
        handles=[
            Patch(facecolor='#9ecae1', edgecolor='#aaaaaa', label='Net sink (more in than out)'),
            Patch(facecolor='#fdd0a2', edgecolor='#aaaaaa', label='Net source (more out than in)'),
        ],
        fontsize=16, framealpha=0.9, edgecolor='#cccccc'
    )
    ax.spines[['top', 'right']].set_visible(False)
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig("../figs/netships_flow_per_flag.png", dpi=200, bbox_inches='tight',
        pad_inches=0, facecolor='white')
    plt.show()


def plot_balance_vs_activity(
    df: pd.DataFrame,
    top_n: int = 50,
    x_metric: str = 'activity',
    filename: str = 'flag_balance',
) -> None:
    """Scatter plot of flag balance (sink vs source) against tonnage.
    Balance is defined as (in - out) / (in + out), ranging from -1 (pure source)
    to +1 (pure sink).
    Args:
        df: DataFrame with 'total_in_tonnage', 'total_out_tonnage', and 'country' columns.
        top_n: Number of most active flags to include (always ranked by total activity).
        x_metric: 'activity' for total tonnage (in + out), 'net' for net tonnage (in - out).
        filename: Output filename (without extension) saved to ../figs/.
    """
    from adjustText import adjust_text
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import FuncFormatter

    d = df.copy()
    d["activity"] = d["total_in_tonnage"] + d["total_out_tonnage"]
    d["net_tonnage"] = d["total_in_tonnage"] - d["total_out_tonnage"]
    denom = d["activity"].replace(0, np.nan)
    d["balance"] = (d["total_in_tonnage"] - d["total_out_tonnage"]) / denom
    d["balance"] = d["balance"].fillna(0)

    # Always filter by total activity
    d = d.sort_values("activity", ascending=False).head(top_n)

    if x_metric == 'activity':
        x_col = "activity"
        x_label = "Total activity (in + out tonnage)"
        use_log = True
    elif x_metric == 'net':
        x_col = "net_tonnage"
        x_label = "Net tonnage (in - out)"
        use_log = False
    else:
        raise ValueError("x_metric must be 'activity' or 'net'")

    cmap = LinearSegmentedColormap.from_list(
        'flag_balance', ['#fdd0a2', '#FFFFFF', '#9ecae1'], N=256)
    norm = plt.Normalize(vmin=-1, vmax=1)
    colors = cmap(norm(d["balance"]))

    fig, ax = plt.subplots(figsize=(12, 8), facecolor='white')
    ax.scatter(d[x_col], d["balance"],
               s=80, c=colors, edgecolors='#aaaaaa', linewidths=0.4,
               alpha=0.9, zorder=3)

    ax.axhline(0, color="#777777", linestyle="--", linewidth=1)
    if not use_log:
        ax.axvline(0, color="#777777", linestyle="--", linewidth=1)

    if use_log:
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:,.0f}'))

    ax.set_xlabel("Net tonnage (in - out), millions", fontsize=18)
    ax.set_ylabel("Balance  (in - out) / (in + out)", fontsize=18)
    ax.tick_params(axis='both', labelsize=16)
    ax.set_title("Flag balance vs. net tonnage", fontsize=24,
                 fontweight='bold', fontfamily='monospace', color='#1a1a2e')
    ax.spines[['top', 'right']].set_visible(False)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Balance", fontsize=14)
    cbar.set_ticks([-1, -0.5, 0, 0.5, 1])
    cbar.ax.set_yticklabels(
        ['-1\n(pure source)', '-0.5', '0\n(balanced)', '0.5', '1\n(pure sink)'],
        fontsize=12)

    texts = []
    for _, row in d.iterrows():
        texts.append(ax.text(
            row[x_col], row["balance"],
            row["country"].upper(),
            fontsize=14, zorder=4, fontfamily='monospace',
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=1)))

    adjust_text(
        texts, ax=ax,
        arrowprops=dict(arrowstyle="-", color="gray", lw=0.5, alpha=0.6,
                        shrinkA=6, shrinkB=4))

    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x/1e6:.0f}M'))
    plt.tight_layout()
    plt.savefig(f"../figs/{filename}.png", dpi=300, bbox_inches='tight',
                pad_inches=0, facecolor='white')
    plt.show()

### THESE ARE NOT USED IN THE PAPER ###

from adjustText import adjust_text
from matplotlib.ticker import PercentFormatter
from matplotlib.ticker import ScalarFormatter


def plot_pareto_tonnage(df: pd.DataFrame, direction: str = "in") -> None:
    """Plot a Lorenz/Pareto curve showing tonnage concentration across flags.

    Args:
        df: DataFrame with 'total_in_tonnage' and 'total_out_tonnage' columns.
        direction: 'in' for inbound tonnage, 'out' for outbound tonnage.
    """
    if direction == "in":
        col = "total_in_tonnage"
        title = "Inbound Tonnage Concentration"
    elif direction == "out":
        col = "total_out_tonnage"
        title = "Outbound Tonnage Concentration"
    else:
        raise ValueError("direction must be 'in' or 'out'")

    d = df.copy()
    d = d.sort_values(col, ascending=False)

    values = d[col].values
    total = values.sum()

    cumulative = np.cumsum(values) / total
    share_flags = np.arange(1, len(values)+1) / len(values)

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(share_flags, cumulative, lw=2)

    # 45-degree equality line
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")

    ax.set_xlabel("Share of Flags")
    ax.set_ylabel("Share of Total Tonnage")
    ax.set_title(title)

    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.xaxis.set_major_formatter(PercentFormatter(1))

    plt.tight_layout()
    plt.show()


def plot_top_k_share(df: pd.DataFrame, direction: str = "in", k: int = 10) -> None:
    """Print the share of total tonnage held by the top-k flags.

    Args:
        df: DataFrame with 'total_in_tonnage' and 'total_out_tonnage' columns.
        direction: 'in' for inbound tonnage, 'out' for outbound tonnage.
        k: Number of top flags to consider.
    """
    col = "total_in_tonnage" if direction == "in" else "total_out_tonnage"
    d = df.sort_values(col, ascending=False)

    total = d[col].sum()
    top_share = d[col].head(k).sum() / total

    print(f"Top {k} flags account for {top_share:.2%} of total {direction} tonnage")


def plot_pareto_tonnage_enhanced(df: pd.DataFrame, direction: str = "in", k: int = 10) -> None:
    """Plot Pareto curve with top-k flag annotation highlighted.

    Args:
        df: DataFrame with 'total_in_tonnage' and 'total_out_tonnage' columns.
        direction: 'in' for inbound tonnage, 'out' for outbound tonnage.
        k: Number of top flags to annotate on the curve.
    """
    col = "total_in_tonnage" if direction == "in" else "total_out_tonnage"
    d = df.sort_values(col, ascending=False)

    values = d[col].values
    total = values.sum()

    cumulative = np.cumsum(values) / total
    share_flags = np.arange(1, len(values)+1) / len(values)

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(share_flags, cumulative, lw=2)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")

    # Top-k highlight
    k_share_flags = k / len(values)
    k_share_tonnage = cumulative[k-1]

    ax.axvline(k_share_flags, linestyle=":", color="black")
    ax.axhline(k_share_tonnage, linestyle=":", color="black")

    ax.scatter(k_share_flags, k_share_tonnage, zorder=3)

    ax.annotate(
        f"Top {k} flags -> {k_share_tonnage:.1%}",
        (k_share_flags, k_share_tonnage),
        xytext=(0.4, 0.5),
        textcoords="axes fraction"
    )

    ax.set_xlabel("Share of Flags")
    ax.set_ylabel("Share of Total Tonnage")
    ax.set_title("Inbound Tonnage Concentration")

    plt.tight_layout()
    plt.show()


def plot_rank_size(df: pd.DataFrame, direction: str = "in", label_top: int = 15) -> None:
    """Plot rank-size (Zipf) distribution of tonnage per flag on a log-log scale.

    Args:
        df: DataFrame with 'total_in_tonnage', 'total_out_tonnage', and 'country' columns.
        direction: 'in' for inbound tonnage, 'out' for outbound tonnage.
        label_top: Number of top-ranked flags to annotate with country labels.
    """
    col = "total_in_tonnage" if direction == "in" else "total_out_tonnage"
    d = df.sort_values(col, ascending=False).reset_index(drop=True)

    ranks = np.arange(1, len(d) + 1)
    values = d[col].values

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.scatter(ranks, values, s=60)

    # log-log scale
    ax.set_xscale("log")
    ax.set_yscale("log")

    # cleaner axis formatting (no scientific offset)
    fmt = ScalarFormatter()
    fmt.set_scientific(False)
    fmt.set_useOffset(False)
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)

    ax.set_xlabel("Rank of Flag (1 = Largest by Tonnage)")
    ax.set_ylabel("Total Tonnage")
    ax.set_title(f"Rank-Size Distribution ({direction.capitalize()} Tonnage)")

    # Label only top N flags
    texts = []
    for i in range(min(label_top, len(d))):
        texts.append(
            ax.text(ranks[i], values[i], d.loc[i, "country"], fontsize=8)
        )

    adjust_text(
        texts,
        ax=ax,
        arrowprops=dict(arrowstyle="-", color="gray", lw=0.5, alpha=0.6)
    )

    plt.tight_layout()
    plt.show()


def plot_net_ships(df: pd.DataFrame, top_n: int = 25) -> None:
    """Plot net ship count (in minus out) per country as a horizontal bar chart.

    Args:
        df: DataFrame with 'net_ships' and 'country' columns.
        top_n: Number of countries to display, ranked by absolute net ships.
    """
    d = df.copy()
    d = d.reindex(d["net_ships"].abs().sort_values(ascending=False).index)
    d = d.head(top_n)

    fig, ax = plt.subplots(figsize=(8, 8))

    colors = ["green" if v > 0 else "red" for v in d["net_ships"]]

    ax.barh(d["country"], d["net_ships"], color=colors)
    ax.axvline(0)

    ax.set_title("Net Ships (In - Out)")
    plt.tight_layout()
    plt.show()


def plot_mean_std_range_tonnage(df: pd.DataFrame, G, top_n: int = 25) -> None:
    """Plot inbound tonnage distribution (mean +/- SD and min-max range) per country.

    Args:
        df: DataFrame with 'mean_in_tonnage' and 'country' columns.
        G: Directed NetworkX graph with 'tonnage' edge attributes.
        top_n: Number of countries to display, ranked by mean inbound tonnage.
    """
    d = df.copy()
    d = d.sort_values("mean_in_tonnage", ascending=False).head(top_n)

    countries = d["country"].values

    means, stds, mins, maxs = [], [], [], []

    for c in countries:
        in_edges = list(G.in_edges(c, data=True))
        tonnages = [edge_data.get("tonnage", 0) for _, _, edge_data in in_edges]

        if tonnages:
            means.append(np.mean(tonnages))
            stds.append(np.std(tonnages))
            mins.append(np.min(tonnages))
            maxs.append(np.max(tonnages))
        else:
            means.append(0)
            stds.append(0)
            mins.append(0)
            maxs.append(0)

    means = np.array(means)
    stds = np.array(stds)
    mins = np.array(mins)
    maxs = np.array(maxs)

    lower_std = np.maximum(0, means - stds)
    upper_std = means + stds

    fig, ax = plt.subplots(figsize=(9, 9))
    y_pos = np.arange(len(countries))

    # Min-Max range
    ax.hlines(y=y_pos, xmin=mins, xmax=maxs,
              color="#D0D0D0", linewidth=2, label="Min-Max")

    # Mean +/- SD
    ax.hlines(y=y_pos, xmin=lower_std, xmax=upper_std,
              color="#4C78A8", linewidth=5, alpha=0.85, label="Mean +/- 1 SD")

    # Mean dot
    ax.scatter(means, y_pos, color="#1F4E79", s=60, zorder=3, label="Mean")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(countries)

    ax.set_xlabel("Inbound Tonnage")
    ax.set_title("Inbound Tonnage Distribution per Country")

    ax.set_xscale("log")

    formatter = ScalarFormatter()
    formatter.set_scientific(False)
    formatter.set_useOffset(False)
    ax.xaxis.set_major_formatter(formatter)

    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend()

    plt.tight_layout()
    plt.show()


def plot_in_out_tonnage_distributions(
    G,
    top_n: int = 25,
    rank_by: str = "total",
    eps: float = 1.0,
) -> dict:
    """Plot side-by-side inbound and outbound tonnage distributions for top countries.

    Displays mean +/- SD and min-max range on a log scale. Countries are selected
    as the union of the top-N inbound and top-N outbound by the chosen metric.

    Args:
        G: Directed NetworkX graph with 'tonnage' edge attributes.
        top_n: Number of top countries to include per side (in and out).
        rank_by: Ranking criterion, either 'total' or 'mean' tonnage.
        eps: Small positive value used to clip zeros before log scaling.

    Returns:
        Dictionary with keys 'countries_plotted', 'clipped_values_inbound',
        'clipped_values_outbound', and 'eps_used'.
    """
    if not G.is_directed():
        raise TypeError(f"Need a DiGraph; got {type(G)}")

    # Compute inbound/outbound tonnage lists per node
    stats = {}
    for c in G.nodes():
        in_edges = list(G.in_edges(c, data=True))
        out_edges = list(G.out_edges(c, data=True))

        in_t = np.array([d.get("tonnage", 0.0) for _, _, d in in_edges], dtype=float)
        out_t = np.array([d.get("tonnage", 0.0) for _, _, d in out_edges], dtype=float)

        def summarize(arr):
            if arr.size == 0:
                return dict(total=0.0, mean=0.0, std=0.0, min=0.0, max=0.0, n=0)
            return dict(
                total=float(arr.sum()),
                mean=float(arr.mean()),
                std=float(arr.std()),
                min=float(arr.min()),
                max=float(arr.max()),
                n=int(arr.size),
            )

        stats[c] = {"in": summarize(in_t), "out": summarize(out_t)}

    if rank_by not in ("total", "mean"):
        raise ValueError("rank_by must be 'total' or 'mean'")

    inbound_rank = sorted(stats.keys(), key=lambda c: stats[c]["in"][rank_by], reverse=True)
    outbound_rank = sorted(stats.keys(), key=lambda c: stats[c]["out"][rank_by], reverse=True)

    top_in = inbound_rank[:top_n]
    top_out = outbound_rank[:top_n]

    # Union preserving order: inbound first, then add missing outbound
    countries = list(dict.fromkeys(top_in + top_out))
    y = np.arange(len(countries))

    def build_arrays(side: str):
        means = np.array([stats[c][side]["mean"] for c in countries], dtype=float)
        stds  = np.array([stats[c][side]["std"]  for c in countries], dtype=float)
        mins  = np.array([stats[c][side]["min"]  for c in countries], dtype=float)
        maxs  = np.array([stats[c][side]["max"]  for c in countries], dtype=float)
        lo = np.maximum(0.0, means - stds)
        hi = means + stds
        return means, lo, hi, mins, maxs

    in_means, in_lo, in_hi, in_mn, in_mx = build_arrays("in")
    out_means, out_lo, out_hi, out_mn, out_mx = build_arrays("out")

    # Clip all <= 0 to eps for log plotting
    def clip(x):
        x = np.array(x, dtype=float)
        clipped = x <= 0
        return np.where(clipped, eps, x), int(clipped.sum())

    in_means_c, c1 = clip(in_means)
    in_lo_c,    c2 = clip(in_lo)
    in_hi_c,    c3 = clip(in_hi)
    in_mn_c,    c4 = clip(in_mn)
    in_mx_c,    c5 = clip(in_mx)

    out_means_c, d1 = clip(out_means)
    out_lo_c,    d2 = clip(out_lo)
    out_hi_c,    d3 = clip(out_hi)
    out_mn_c,    d4 = clip(out_mn)
    out_mx_c,    d5 = clip(out_mx)

    blue_scheme = {"range": "#D0D0D0", "std": "#4C78A8", "mean": "#1F4E79"}
    red_scheme  = {"range": "#D0D0D0", "std": "#E45756", "mean": "#B22222"}

    def draw_panel(ax, y, means, lo, hi, mn, mx, title, colors):
        ax.hlines(y=y, xmin=mn, xmax=mx, color=colors["range"], linewidth=2, label="Min-Max")
        ax.hlines(y=y, xmin=lo, xmax=hi, color=colors["std"], linewidth=5, alpha=0.85, label="Mean +/- 1 SD")
        ax.scatter(means, y, color=colors["mean"], s=60, zorder=3, label="Mean")

        ax.set_title(title)
        ax.set_xscale("log")

        fmt = ScalarFormatter()
        fmt.set_scientific(False)
        fmt.set_useOffset(False)
        ax.xaxis.set_major_formatter(fmt)

        ax.grid(axis="x", linestyle="--", alpha=0.35)

    fig, (axL, axR) = plt.subplots(
        ncols=2, figsize=(14, 9), sharey=True, gridspec_kw={"wspace": 0.05}
    )

    draw_panel(axL, y, in_means_c,  in_lo_c,  in_hi_c,  in_mn_c,  in_mx_c,  "Inbound Tonnage",  blue_scheme)
    draw_panel(axR, y, out_means_c, out_lo_c, out_hi_c, out_mn_c, out_mx_c, "Outbound Tonnage", red_scheme)

    axL.set_yticks(y)
    axL.set_yticklabels(countries)

    axL.set_xlabel("Tonnage (GT, log scale)")
    axR.set_xlabel("Tonnage (GT, log scale)")

    handles, labels = axL.get_legend_handles_labels()
    axL.legend(handles, labels, loc="upper right")

    fig.suptitle(f"Tonnage Distributions (Top {top_n} In U Top {top_n} Out; ranked by {rank_by})", y=0.98)
    plt.tight_layout()
    plt.show()

    return {
        "countries_plotted": countries,
        "clipped_values_inbound": c1 + c2 + c3 + c4 + c5,
        "clipped_values_outbound": d1 + d2 + d3 + d4 + d5,
        "eps_used": eps,
    }
