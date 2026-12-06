"""
NL Navigation: count the shortest routes from start to target.

The question this gates is "which landmark do you reach first", so what matters
is not whether a route exists but whether the FIRST STEP is forced. Two distinct
shortest routes that begin with the same landmark still leave the answer
well-defined, so the count here is over distinct first hops rather than over
whole paths -- counting paths would reject boards whose answer is perfectly
determined.
"""
from __future__ import annotations
import collections
from typing import Dict, List

from solvers import Budget


def count_solutions(state: Dict, cap: int = 2, node_cap: int = 2_000_000) -> int:
    start, target = state["start"], state["target"]
    budget = Budget(node_cap)

    adj = collections.defaultdict(list)
    for edge in state["edges"]:
        a, b = edge[0], edge[1]
        adj[a].append(b)
        adj[b].append(a)

    dist = {start: 0}
    queue = collections.deque([start])
    while queue:
        budget.tick()
        u = queue.popleft()
        for v in adj[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                queue.append(v)

    if target not in dist or start == target:
        return 0

    # first hops that lie on SOME shortest route: a neighbour of start whose own
    # distance to the target is one less than the start's
    d_from_target = {target: 0}
    queue = collections.deque([target])
    while queue:
        budget.tick()
        u = queue.popleft()
        for v in adj[u]:
            if v not in d_from_target:
                d_from_target[v] = d_from_target[u] + 1
                queue.append(v)

    best = d_from_target.get(start)
    if best is None:
        return 0
    hops = {v for v in adj[start] if d_from_target.get(v, 10 ** 9) == best - 1}
    return min(len(hops), cap)
