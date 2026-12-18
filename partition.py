"""Algorithm 1. Atomic input nodes are named layer operations with a single output."""

import networkx as nx
from itertools import combinations


def blocks(g, limit=6):
    """Disjoint SESE groups, earliest complete merge before linear chains.
    limit is a reconstruction parameter. Do not contract non-convex paths."""
    order = list(nx.lexicographical_topological_sort(g, key=str))
    used = set()
    groups = []
    for a in order:
        if a in used:
            continue
        group = {a}
        if g.out_degree(a) > 1:
            reach = nx.descendants(g, a)
            for b in order:
                if b not in reach or g.in_degree(b) < 2:
                    continue
                s = {a, b} | (reach & nx.ancestors(g, b))
                if len(s) > limit or s & used:
                    continue
                if (
                    all(set(g.successors(v)) <= s for v in s - {b})
                    and all(set(g.predecessors(v)) <= s for v in s - {a})
                    and g.in_degree(a) <= 1
                ):
                    group = s
                    break
        elif g.in_degree(a) <= 1:
            v = a
            while g.out_degree(v) == 1 and len(group) < limit:
                v = next(g.successors(v))
                if g.in_degree(v) != 1 or g.out_degree(v) > 1 or v in used:
                    break
                group.add(v)
        groups.append([v for v in order if v in group])
        used.update(group)
    index = {n: i for i, s in enumerate(groups) for n in s}
    dag = nx.DiGraph()
    dag.add_nodes_from(range(len(groups)))
    dag.add_edges_from((index[a], index[b]) for a, b in g.edges if index[a] != index[b])
    assert nx.is_directed_acyclic_graph(dag)
    return dag, groups


def dabp(g, max_parallel=18):
    nodes = list(nx.topological_sort(g))
    sets = {frozenset(), frozenset(nodes)}
    qmax = 0
    for b in nodes:
        forced = {b} | nx.ancestors(g, b)
        parallel = set(nodes) - forced - nx.descendants(g, b)
        qmax = max(qmax, len(parallel))
        if qmax > max_parallel:
            raise ValueError("Enumeration cap exceeded. Review the graph grouping.")
        for k in range(len(parallel) + 1):
            for sub in combinations(parallel, k):
                local = forced.union(sub)
                if all(v not in local or u in local for u, v in g.edges):
                    sets.add(frozenset(local))
    rows = []
    for s in sorted(
        sets, key=lambda s: (len(s), [i for i, n in enumerate(nodes) if n in s])
    ):
        rows.append(
            dict(
                local=[v for v in nodes if v in s],
                remote=[v for v in nodes if v not in s],
                edges=[(u, v) for u, v in g.edges if u in s and v not in s],
            )
        )
    return rows, qmax
