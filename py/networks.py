"""Network construction and visualization utilities for flag transition analysis."""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import pandas as pd

from itertools import combinations
from matplotlib.lines import Line2D

def create_directed_country_network_uncertain(vessels):
    """
    Build DiGraph with edges past_flag -> current_flag using fractional weights
    because past_flags are unordered (unknown immediate predecessor).

    Accepts either:
      (A) dict keyed by vessel id: { "IMO...": {...}, ... }
      (B) iterable of records: [ {...}, {...}, ... ]

    Edge attrs:
      - weight: fractional vessel counts (sum over edges = #vessels)
      - vessel_count: raw integer count of vessels supporting the edge
      - tonnage: fractional tonnage (sum over edges = total GT, given your parsing)
    Node attrs (optional but useful):
      - gross_tonnage: sum GT of vessels that "touch" the node (see note below)
      - vessel_count: count of vessels that touch the node
    """
    G = nx.DiGraph()

    if isinstance(vessels, dict) and all(isinstance(v, dict) for v in vessels.values()):
        items = vessels.items()
    else:
        items = enumerate(vessels)

    for vessel_id, data in items:
        if not isinstance(data, dict):
            continue

        current_flags = data.get("flag") or []
        past_flags = data.get("past_flags") or []
        gt_raw = data.get("gross_tonnage")

        # parse GT (your example is ['58127'])
        gt = 0.0
        try:
            if isinstance(gt_raw, list) and gt_raw:
                gt = float(gt_raw[0])
            elif gt_raw is not None:
                gt = float(gt_raw)
        except (ValueError, TypeError):
            gt = 0.0

        # de-dup to avoid double-counting within a vessel record
        current_flags = list(dict.fromkeys(current_flags))
        past_flags = list(dict.fromkeys(past_flags))

        P = len(past_flags)
        C = len(current_flags)

        # If we have no past or no current, we can't form transitions
        if P == 0 or C == 0:
            continue

        frac = 1.0 / (P * C)
        frac_tonnage = gt * frac

        # nodes + node attributes (touch-based; see note below)
        for country in set(past_flags + current_flags):
            if not G.has_node(country):
                G.add_node(country, gross_tonnage=0.0, vessel_count=0)
            G.nodes[country]["gross_tonnage"] += gt
            G.nodes[country]["vessel_count"] += 1

        # edges: fractional evidence
        for src in past_flags:
            for tgt in current_flags:
                if G.has_edge(src, tgt):
                    G[src][tgt]["weight"] += frac
                    G[src][tgt]["tonnage"] += frac_tonnage
                    G[src][tgt]["vessel_count"] += 1
                else:
                    G.add_edge(src, tgt, weight=frac, tonnage=frac_tonnage, vessel_count=1)

    return G

def create_country_network(country_lists):
    """
    Create undirected network where countries are connected if they appear in the same sublist
    
    Args:
        country_lists: List of lists, where each sublist contains country codes
    
    Returns:
        NetworkX Graph with countries as nodes and co-occurrences as edges
    """
    G = nx.Graph()
    
    for country_list in country_lists:
        # Get all pairs of countries in this sublist
        for country1, country2 in combinations(country_list, 2):
            # Add edge (or increment weight if edge exists)
            if G.has_edge(country1, country2):
                G[country1][country2]['weight'] += 1
            else:
                G.add_edge(country1, country2, weight=1)
    
    return G

def analyze_network_roles(G, top_n: int = 10, min_recycler_degree: int = 5) -> dict:
    """Classify countries in the flag transition graph into sinks, sources, and recyclers.

    Args:
        G: Directed NetworkX graph with weighted edges.
        top_n: Number of top countries to return per category.
        min_recycler_degree: Minimum in- and out-degree required to qualify as a recycler.

    Returns:
        Dictionary with keys 'sinks', 'sources', 'recyclers', and 'self_loops',
        each containing a DataFrame of the top-n countries for that category.
    """
    results = {}

    node_stats = []
    for node in G.nodes():
        self_loop_weight = G[node][node]['weight'] if G.has_edge(node, node) else 0
        in_degree  = G.in_degree(node,  weight='weight') - self_loop_weight
        out_degree = G.out_degree(node, weight='weight') - self_loop_weight

        node_stats.append({
            'node':              node,
            'in_degree':         in_degree,
            'out_degree':        out_degree,
            'total_degree':      in_degree + out_degree,
            'self_loop_weight':  self_loop_weight,
        })

    df = pd.DataFrame(node_stats)

    # TOP SINKS (high in, low out) — ratio-based
    df['sink_score']   = df['in_degree']  / (df['out_degree'] + 1)
    df['source_score'] = df['out_degree'] / (df['in_degree']  + 1)

    # TOP RECYCLERS — both in and out must exceed threshold
    recycler_mask = (df['in_degree'] >= min_recycler_degree) & \
                    (df['out_degree'] >= min_recycler_degree)
    df['recycler_score'] = df['total_degree'] / (1 + abs(df['in_degree'] - df['out_degree']))

    results['sinks']      = df.sort_values('sink_score',     ascending=False).head(top_n)\
                              [['node', 'in_degree', 'out_degree', 'sink_score']]
    results['sources']    = df.sort_values('source_score',   ascending=False).head(top_n)\
                              [['node', 'in_degree', 'out_degree', 'source_score']]
    results['recyclers']  = df[recycler_mask].sort_values('recycler_score', ascending=False).head(top_n)\
                              [['node', 'in_degree', 'out_degree', 'recycler_score']]
    results['self_loops'] = df[df['self_loop_weight'] > 0].sort_values('self_loop_weight', ascending=False).head(top_n)\
                              [['node', 'self_loop_weight', 'in_degree', 'out_degree']]

    return results


def plot_network(
    H,
    *,
    center_node=None,
    node_colors=None,
    node_size=None,
    edge_style=None,
    label_style=None,
    center_label_style=None,
    layout=None,
    legend: bool = True,
    title: str | None = None,
    figsize: tuple[int, int] = (12, 9),
    ax=None,
    filename: str | None = None,
):
    """Draw a styled directed or undirected network graph.

    Nodes are colour-coded by connectivity role (in-only, out-only, both, or center).
    Edge widths are scaled by edge weight. Merges provided style kwargs with STYLE defaults.

    Args:
        H: NetworkX graph to draw.
        center_node: If provided, this node is drawn with a distinct 'center' style.
        node_colors: Dict overriding STYLE node colours per category.
        node_size: Dict overriding STYLE node sizes per category.
        edge_style: Dict overriding STYLE edge drawing kwargs.
        label_style: Dict overriding STYLE label kwargs.
        center_label_style: Dict overriding STYLE center-node label kwargs.
        layout: Dict of kwargs passed to nx.spring_layout.
        legend: If True, draw a legend.
        title: Plot title.
        figsize: Figure dimensions (width, height) in inches.
        ax: Existing matplotlib Axes to draw on; creates a new figure if None.
        filename: Output filename (without extension) saved to ../figs/.

    Returns:
        The matplotlib Axes object.
    """
    # ── Merge with STYLE defaults ─────────────────────────────
    node_colors        = node_colors        or STYLE["node_colors"]
    node_size          = node_size          or STYLE["node_size"]
    edge_style         = edge_style         or STYLE["edge_style"]
    label_style        = label_style        or STYLE["label_style"]
    center_label_style = center_label_style or STYLE["center_label_style"]
    layout             = layout             or STYLE["layout"]

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, facecolor="white")
        ax.set_facecolor("white")

    pos = nx.spring_layout(H, **layout)

    # ── Categorize nodes ──────────────────────────────────────
    has_center = center_node is not None and center_node in H
    cats = {"center": [], "in_only": [], "out_only": [], "both": []}

    for n in H.nodes():
        if has_center and n == center_node:
            cats["center"].append(n)
            continue
        if hasattr(H, "in_edges") and hasattr(H, "out_edges"):
            has_in  = any(u != n for u, v in H.in_edges(n))
            has_out = any(v != n for u, v in H.out_edges(n))
            if has_in and has_out:   cats["both"].append(n)
            elif has_in:             cats["in_only"].append(n)
            elif has_out:            cats["out_only"].append(n)
            else:                    cats["both"].append(n)
        else:
            cats["both"].append(n)

    # ── Size helper ───────────────────────────────────────────
    def _degree(n):
        if hasattr(H, "in_degree") and hasattr(H, "out_degree"):
            return H.in_degree(n) + H.out_degree(n)
        return H.degree(n)

    def _size_for(category, n):
        spec = node_size.get(category, 200)
        if isinstance(spec, (int, float)):
            return float(spec)
        s = float(spec.get("base", 200)) + float(spec.get("scale_degree", 0)) * _degree(n)
        s = max(float(spec.get("min", s)), s)
        s = min(float(spec.get("max", s)), s)
        return s

    # ── Edges ─────────────────────────────────────────────────
    edges        = list(H.edges())
    weights      = [H[u][v].get("weight", 1) for u, v in edges]
    weight_scale = float(edge_style.get("weight_scale", 0.05))
    widths       = [w * weight_scale for w in weights]
    edge_kwargs  = {k: v for k, v in edge_style.items() if k != "weight_scale"}

    # ── Draw nodes ────────────────────────────────────────────
    draw_order = (["center", "in_only", "out_only", "both"] if has_center
                  else ["in_only", "out_only", "both"])

    for cat in draw_order:
        nodelist = cats[cat]
        if not nodelist:
            continue
        kwargs = dict(
            node_color=node_colors.get(cat, "#DDDDDD"),
            alpha=0.9 if cat == "center" else 0.8,
            ax=ax,
        )
        if cat == "center":
            kwargs.update(edgecolors="#1a1a2e", linewidths=2)
        else:
            kwargs.update(edgecolors="#aaaaaa", linewidths=0.5)

        coll = nx.draw_networkx_nodes(
            H, pos,
            nodelist=nodelist,
            node_size=[_size_for(cat, n) for n in nodelist],
            **kwargs,
        )
        coll.set_zorder(1)

    # ── Draw edges ────────────────────────────────────────────
    edge_artist = nx.draw_networkx_edges(H, pos, width=widths, ax=ax,
                                          edge_color="#888888", **edge_kwargs)
    try:
        edge_artist.set_zorder(2)
    except AttributeError:
        for ea in edge_artist:
            ea.set_zorder(2)

    # ── Labels ────────────────────────────────────────────────
    non_center = [n for n in H.nodes() if not (has_center and n == center_node)]
    if non_center:
        lbls = nx.draw_networkx_labels(
            H, pos, labels={n: n.upper() for n in non_center},
            ax=ax, **label_style,
        )
        for t in lbls.values():
            t.set_zorder(4)

    if has_center:
        merged = {**label_style, **center_label_style}
        lbl = nx.draw_networkx_labels(
            H, pos, labels={center_node: center_node.upper()},
            ax=ax, **merged,
        )
        for t in lbl.values():
            t.set_zorder(4)

    # ── Legend ────────────────────────────────────────────────
    if legend:
        handles = []
        if has_center:
            handles.append(mpatches.Patch(
                facecolor=node_colors["center"], edgecolor="#1a1a2e", label="Center"))
        handles += [
            mpatches.Patch(facecolor=node_colors["in_only"],  edgecolor="#aaaaaa", label="In only"),
            mpatches.Patch(facecolor=node_colors["out_only"], edgecolor="#aaaaaa", label="Out only"),
            mpatches.Patch(facecolor=node_colors["both"],     edgecolor="#aaaaaa", label="Both in & out"),
            Line2D([0], [0], color="#888888", lw=2,
                   alpha=edge_style.get("alpha", 0.5), label="Edge (width ~ weight)"),
        ]
        ax.legend(handles=handles, loc="best", frameon=True,
                  framealpha=0.9, edgecolor="#cccccc", fontsize=14)

    if title:
        ax.set_title(title, fontsize=24, fontweight="bold",
                     fontfamily="monospace", color="#1a1a2e", pad=12)

    ax.axis("off")
    ax.figure.tight_layout()
    
    plt.savefig(f'../figs/{filename}.png', dpi=200, bbox_inches='tight', 
        pad_inches=0, facecolor='white')
    plt.show()
    
    return ax

def plot_ego_network(
    G,
    center_node: str,
    radius: int = 1,
    center_only: bool = False,
    *,
    title: str | None = None,
    figsize: tuple[int, int] = (12, 9),
    filename: str | None = None,
    **style_kwargs,
) -> None:
    """Draw the ego network for a single country node.

    Args:
        G: Full directed NetworkX graph.
        center_node: The country code to centre the ego network on.
        radius: Neighbourhood radius (1 = direct neighbours only).
        center_only: If True, suppress edges between non-center nodes.
        title: Plot title; auto-generated if None.
        figsize: Figure dimensions (width, height) in inches.
        filename: Output filename (without extension) saved to ../figs/.
        **style_kwargs: Additional kwargs forwarded to plot_network.
    """
    if center_node not in G:
        print(f"Node '{center_node}' not found in network.")
        return

    H = nx.ego_graph(G, center_node, radius=radius, undirected=True)

    if center_only:
        H.remove_edges_from([
            (u, v) for u, v in H.edges()
            if u != center_node and v != center_node
        ])

    if title is None:
        mode  = "center edges only" if center_only else "all edges"
        title = f"Ego network: {center_node.upper()}  (radius={radius}, {mode})"

    return plot_network(H, center_node=center_node, title=title,
                        figsize=figsize, filename=filename,**style_kwargs)

def print_network_roles(network_roles: dict) -> None:
    print("TOP SINKS (countries that receive but don't send):")
    print(network_roles['sinks'].to_string(index=False))
    print("\nTOP SOURCES (countries that send but don't receive):")
    print(network_roles['sources'].to_string(index=False))
    print("\nTOP RECYCLERS (countries that both send and receive, min degree=5):")
    print(network_roles['recyclers'].to_string(index=False))
    print("\nSELF-LOOPS (flags re-assumed after being dropped):")
    print(network_roles['self_loops'].to_string(index=False))