"""Partition variants for the giant-community replay.

Each variant maps the fused graph to account -> community id. Accounts a
variant leaves out of every group get a unique id, so `report` drops them at
its `min_size` floor.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import count

import igraph as ig
import leidenalg as la
import networkx as nx

NON_RETWEET = frozenset({"text_similarity", "hashtag_sequence", "co_url", "fast_retweet"})


def leiden(graph: nx.Graph, *, gamma: float = 1.0, seed: int = 0, n_iterations: int = 2,
           weighted: bool = False) -> dict:
    names = list(graph.nodes)
    if not names:
        return {}
    index = {n: k for k, n in enumerate(names)}
    edges = list(graph.edges(data=True))
    g = ig.Graph(n=len(names), edges=[(index[a], index[b]) for a, b, _ in edges])
    weights = [float(len(d.get("traces", ()))) for _, _, d in edges] if weighted else None
    part = la.find_partition(g, la.RBConfigurationVertexPartition, weights=weights,
                             resolution_parameter=gamma, seed=seed, n_iterations=n_iterations)
    return {names[v]: c for c, members in enumerate(part) for v in members}


def split(graph: nx.Graph, member: dict, max_size: int, *, seed: int = 0) -> dict:
    """Re-partition every community over `max_size` on its induced subgraph
    until it is under the cap or Leiden returns it whole."""
    groups: dict = {}
    for node, c in member.items():
        groups.setdefault(c, []).append(node)
    ids = count()
    out: dict = {}
    work = list(groups.values())
    while work:
        nodes = work.pop()
        if len(nodes) <= max_size:
            c = next(ids)
            out.update(dict.fromkeys(nodes, c))
            continue
        sub = leiden(graph.subgraph(nodes), seed=seed, n_iterations=-1)
        parts: dict = {}
        for node, c in sub.items():
            parts.setdefault(c, []).append(node)
        if len(parts) == 1:
            c = next(ids)
            out.update(dict.fromkeys(nodes, c))
            continue
        work.extend(parts.values())
    return out


def non_retweet_layer(graph: nx.Graph) -> nx.Graph:
    keep = [(a, b) for a, b, d in graph.edges(data=True) if d.get("traces", set()) & NON_RETWEET]
    return graph.edge_subgraph(keep).copy()


def _complete(graph: nx.Graph, member: dict) -> dict:
    """Unique ids for every account a layer left out."""
    start = max(member.values(), default=-1) + 1
    out = dict(member)
    for k, node in enumerate(n for n in graph.nodes if n not in member):
        out[node] = start + k
    return out


def layer(graph: nx.Graph, *, seed: int = 0, max_size: int | None = None) -> dict:
    sub = non_retweet_layer(graph)
    member = leiden(sub, seed=seed, n_iterations=-1)
    if max_size is not None:
        member = split(sub, member, max_size, seed=seed)
    return _complete(graph, member)


Variant = Callable[[nx.Graph, int], dict]

VARIANTS: dict[str, Variant] = {
    "base": lambda g, s: leiden(g, seed=s),
    "base_conv": lambda g, s: leiden(g, seed=s, n_iterations=-1),
    "A50": lambda g, s: split(g, leiden(g, seed=s), 50, seed=s),
    "A100": lambda g, s: split(g, leiden(g, seed=s), 100, seed=s),
    "B": lambda g, s: layer(g, seed=s),
    "B_A100": lambda g, s: layer(g, seed=s, max_size=100),
    "C_g2": lambda g, s: leiden(g, seed=s, gamma=2.0, n_iterations=-1),
    "C_g5": lambda g, s: leiden(g, seed=s, gamma=5.0, n_iterations=-1),
    "C_w": lambda g, s: leiden(g, seed=s, n_iterations=-1, weighted=True),
}
