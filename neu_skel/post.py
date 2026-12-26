"""Skeleton post-processing for fusion: dust, loops, joins, ticks.

These follow ``kimimaro.post``'s steps, in pure Python on numpy, scipy and networkx,
with one deliberate difference: ``remove_ticks`` never removes a stretch between two
branch points. kimimaro's does, which cuts a connected neurite into pieces (see
``remove_ticks``). Everything here takes and returns an ``osteoid.Skeleton`` whose
vertices are in nm, and keeps ``radius``.
"""
from __future__ import annotations

import heapq
from collections import defaultdict

import numpy as np


def _skeleton(vertices, edges, radius, segid=None):
    from osteoid import Skeleton
    out = Skeleton(vertices=np.asarray(vertices, np.float32).reshape(-1, 3),
                   edges=np.asarray(edges, np.uint32).reshape(-1, 2), segid=segid)
    out.radius = np.asarray(radius, np.float32)
    return out


def _arrays(skel):
    v = np.asarray(skel.vertices, float).reshape(-1, 3)
    e = np.asarray(skel.edges, np.int64).reshape(-1, 2)
    r = np.asarray(getattr(skel, "radius", np.zeros(len(v))), float)
    return v, e, r


def _component_labels(n, e):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    return connected_components(g, directed=False)[1]


def _cable(v, e):
    return np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1) if len(e) else np.zeros(0)


def _keep(skel, v, e, r, keep_vertex):
    """The subgraph on ``keep_vertex``, reindexed; edges touching a dropped vertex go."""
    idx = -np.ones(len(v), np.int64)
    idx[keep_vertex] = np.arange(int(keep_vertex.sum()))
    ke = e[keep_vertex[e[:, 0]] & keep_vertex[e[:, 1]]] if len(e) else e
    return _skeleton(v[keep_vertex], idx[ke], r[keep_vertex], skel.id)


# --------------------------------------------------------------------------- #
# dust
# --------------------------------------------------------------------------- #
def remove_dust(skel, threshold_nm: float):
    """Drop connected components whose cable is not longer than ``threshold_nm``."""
    v, e, r = _arrays(skel)
    if not len(v) or threshold_nm <= 0:
        return skel
    lab = _component_labels(len(v), e)
    cable = np.bincount(lab[e[:, 0]], weights=_cable(v, e), minlength=lab.max() + 1) if len(e) \
        else np.zeros(lab.max() + 1)
    return _keep(skel, v, e, r, cable[lab] > threshold_nm)


# --------------------------------------------------------------------------- #
# loops
# --------------------------------------------------------------------------- #
def remove_loops(skel):
    """Break every cycle, as ``kimimaro.post.remove_loops`` does, one cycle at a time:

    - no branch point on the cycle (an isolated loop): remove its edges;
    - one (a loop with a tail): remove the loop and join the branch point to the
      loop vertex farthest from it;
    - two (an entrance and an exit): keep the shorter way round (by edge count),
      remove the other;
    - three or more: collapse onto the vertex nearest the branch points' centroid,
      unless that would reach farther than its radius, in which case cut one edge.
    """
    import networkx as nx

    v, e, r = _arrays(skel)
    if not len(e):
        return skel
    g = nx.Graph()
    g.add_nodes_from(range(len(v)))
    g.add_edges_from(map(tuple, e))
    g.remove_edges_from(nx.selfloop_edges(g))
    while True:
        try:
            cyc = nx.find_cycle(g)
        except nx.NetworkXNoCycle:
            break
        cyc_edges = [tuple(x[:2]) for x in cyc]
        nodes = [a for a, _ in cyc_edges]
        branch = [n for n in nodes if g.degree(n) >= 3]
        if len(branch) == 0:
            g.remove_edges_from(cyc_edges)
        elif len(branch) == 1:
            b = branch[0]
            far = max(nodes, key=lambda n: float(np.sum((v[n] - v[b]) ** 2)))
            g.remove_edges_from(cyc_edges)
            if far != b:
                g.add_edge(b, far)
        elif len(branch) == 2:
            i, j = sorted(nodes.index(b) for b in branch)
            inner = cyc_edges[i:j]                    # one way from branch i to branch j
            outer = cyc_edges[j:] + cyc_edges[:i]     # the other
            g.remove_edges_from(outer if len(inner) < len(nodes) / 2 else inner)
        else:
            pts = v[branch]
            hub = int(np.argmin(np.sum((v - pts.mean(axis=0)) ** 2, axis=1)))
            reach = float(np.sqrt(np.max(np.sum((pts - v[hub]) ** 2, axis=1))))
            if reach > r[hub]:
                g.remove_edge(*cyc_edges[0])
                continue
            g.remove_edges_from(cyc_edges)
            g.add_edges_from((b, hub) for b in branch if b != hub)
    ne = np.array(list(g.edges), np.int64).reshape(-1, 2)
    had = np.zeros(len(v), bool)
    had[e.ravel()] = True
    still = np.zeros(len(v), bool)
    still[ne.ravel()] = True
    return _keep(skel, v, ne, r, still | ~had)     # vertices a broken loop left bare go


# --------------------------------------------------------------------------- #
# joins
# --------------------------------------------------------------------------- #
def join_close_components(skel, radius_nm: float = np.inf, restrict_by_radius: bool = False,
                          accept=None):
    """Join connected components by straight edges, closest pair first (Kruskal), until
    no two remaining components have a qualifying pair of vertices.

    A pair qualifies if its gap is at most ``radius_nm``, or, with
    ``restrict_by_radius`` (``radius_nm`` is then ignored), at most the sum of the two
    vertices' radii, as in ``kimimaro.join_close_components``. For two components the
    candidate pairs are each vertex of the smaller one with its nearest vertex in the
    larger; kimimaro tests only the single nearest pair. Only components whose bounding
    boxes come within reach are compared, so the cost follows the vertices near other
    components, not the square of the component count.

    ``accept(a, b, piece)`` may refuse a pair (positions ``a`` and ``b``; ``piece``, the
    vertices of the smaller component, which ``a`` is on); the next closest is then tried,
    over all the qualifying pairs.
    """
    from scipy.spatial import cKDTree

    v, e, r = _arrays(skel)
    if len(v) < 2 or (not restrict_by_radius and radius_nm <= 0):
        return skel
    lab = _component_labels(len(v), e)
    nc = int(lab.max()) + 1
    if nc == 1:
        return skel
    order = np.argsort(lab, kind="stable")
    starts = np.searchsorted(lab[order], np.arange(nc + 1))
    members = [order[starts[c]:starts[c + 1]] for c in range(nc)]
    if len(e):           # a vertex with no edges is not a piece of skeleton to join to
        bare = ~np.isin(np.arange(len(v)), e.ravel())
        members = [m if not (len(m) == 1 and bare[m[0]]) else m[:0] for m in members]
    big_box = np.full(3, np.inf)
    lo = np.array([v[m].min(axis=0) if len(m) else big_box for m in members])
    hi = np.array([v[m].max(axis=0) if len(m) else -big_box for m in members])
    rmax = np.array([r[m].max() if len(m) else 0.0 for m in members])
    def reach(c1, c2):
        return rmax[c1] + rmax[c2] if restrict_by_radius else radius_nm

    close = []                              # component pairs whose boxes come within reach
    for s0 in range(0, nc, 256):            # rows in chunks: nc x nc boxes would not fit
        rows = np.arange(s0, min(nc, s0 + 256))
        gap = np.maximum(0.0, np.maximum(lo[rows, None, :] - hi[None, :, :], lo[None, :, :] - hi[rows, None, :]))
        lim = (rmax[rows, None] + rmax[None, :]) if restrict_by_radius else radius_nm
        i, j = np.nonzero(np.linalg.norm(gap, axis=2) <= lim)
        keep = rows[i] < j
        close += list(zip(rows[i][keep], j[keep]))
    trees = {}
    cand = []                               # (gap, vertex a, vertex b)
    for c1, c2 in close:
        small, big = (c1, c2) if len(members[c1]) <= len(members[c2]) else (c2, c1)
        if big not in trees:
            trees[big] = cKDTree(v[members[big]])
        bound = reach(c1, c2)
        if accept is not None:
            s = members[small]
            hits = trees[big].query_ball_point(v[s], (r[s] + rmax[big] if restrict_by_radius else bound) * (1 + 1e-9))
            a = np.repeat(s, [len(h) for h in hits])
            b = members[big][np.concatenate([np.asarray(h, np.int64) for h in hits])]
            d = np.linalg.norm(v[a] - v[b], axis=1)
            fit = d <= r[a] + r[b] if restrict_by_radius else np.ones(len(d), bool)
            cand += zip(d[fit].tolist(), a[fit].tolist(), b[fit].tolist())
            continue
        d, j = trees[big].query(v[members[small]], distance_upper_bound=bound * (1 + 1e-9) if np.isfinite(bound) else np.inf)
        ok = np.isfinite(d)
        a, b, d = members[small][ok], members[big][j[ok]], d[ok]
        if restrict_by_radius:
            fit = d <= r[a] + r[b]
            a, b, d = a[fit], b[fit], d[fit]
        if len(d):
            k = int(np.argmin(d))
            cand.append((float(d[k]), int(a[k]), int(b[k])))
    if not cand:
        return skel
    parent = list(range(nc))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    new = []
    for _, a, b in sorted(cand):
        ra, rb = find(lab[a]), find(lab[b])
        if ra != rb and (accept is None or accept(v[a], v[b], v[members[lab[a]]])):
            parent[rb] = ra
            new.append((a, b))
    if not new:
        return skel
    return _skeleton(v, np.vstack([e, np.array(new, np.int64)]), r, skel.id)


# --------------------------------------------------------------------------- #
# ticks
# --------------------------------------------------------------------------- #
def remove_ticks(skel, threshold_nm: float):
    """Remove short side branches: repeatedly delete the shortest path from a tip to
    the branch point it hangs from while that path is shorter than ``threshold_nm``,
    re-evaluating after each deletion (a branch point left with two neighbours stops
    being one, which lengthens the paths through it). A component that is a single
    unbranched path is never removed. Expects a forest (run ``remove_loops`` first).

    kimimaro's version marks every path it re-forms through a former branch point as a
    tip path, even when both its ends are branch points; a stretch between two branch
    points shorter than the threshold is then deleted as a tick and the neurite falls
    apart. Here a path counts as a tick only if one of its ends is a tip.
    """
    v, e, r = _arrays(skel)
    if not len(e) or threshold_nm <= 0:
        return skel
    n = len(v)
    adj = defaultdict(list)
    for a, b in e:
        if a != b:
            adj[a].append(b)
            adj[b].append(a)
    deg = {k: len(x) for k, x in adj.items()}
    tips = {k for k, d_ in deg.items() if d_ == 1}
    critical = {k for k, d_ in deg.items() if d_ != 2}

    # superedges: critical point -> critical point, with their vertex paths
    sid = 0
    supers = {}                       # id -> [a, b, length, path]
    touching = defaultdict(set)       # critical point -> superedge ids
    seen_dir = set()
    for c in critical:
        for nb in adj[c]:
            if (c, nb) in seen_dir:
                continue
            path, prev, cur, length = [c, nb], c, nb, float(np.linalg.norm(v[c] - v[nb]))
            while cur not in critical:
                nxt = adj[cur][0] if adj[cur][0] != prev else adj[cur][1]
                length += float(np.linalg.norm(v[cur] - v[nxt]))
                prev, cur = cur, nxt
                path.append(cur)
            seen_dir.add((path[-1], path[-2]))
            supers[sid] = [c, cur, length, path]
            touching[c].add(sid)
            touching[cur].add(sid)
            sid += 1

    live = defaultdict(int)           # superedges per component; a lone path is kept
    lab = _component_labels(n, e)
    for s in supers.values():
        live[lab[s[0]]] += 1
    removed_edges = set()
    heap = [(s[2], k) for k, s in supers.items() if (s[0] in tips) != (s[1] in tips)]
    heapq.heapify(heap)
    while heap:
        length, k = heapq.heappop(heap)
        if k not in supers:
            continue
        if length >= threshold_nm:
            break
        a, b, _, path = supers[k]
        if live[lab[a]] <= 1:
            continue
        branch = b if a in tips else a
        del supers[k]
        touching[a].discard(k)
        touching[b].discard(k)
        live[lab[a]] -= 1
        removed_edges.update(frozenset(p) for p in zip(path[:-1], path[1:]))
        deg[branch] -= 1
        if deg[branch] == 2 and len(touching[branch]) == 2:
            k1, k2 = touching.pop(branch)
            s1, s2 = supers.pop(k1), supers.pop(k2)
            p1 = s1[3] if s1[1] == branch else s1[3][::-1]       # ... -> branch
            p2 = s2[3] if s2[0] == branch else s2[3][::-1]       # branch -> ...
            ends = (p1[0], p2[-1])
            for x, kk in ((ends[0], k1), (ends[1], k2)):
                touching[x].discard(kk)
            supers[sid] = [ends[0], ends[1], s1[2] + s2[2], p1 + p2[1:]]
            touching[ends[0]].add(sid)
            touching[ends[1]].add(sid)
            live[lab[branch]] -= 1
            if (ends[0] in tips) != (ends[1] in tips):
                heapq.heappush(heap, (s1[2] + s2[2], sid))
            sid += 1
    if not removed_edges:
        return skel
    keep = np.array([frozenset((int(a), int(b))) not in removed_edges for a, b in e], bool)
    ke = e[keep]
    used = np.zeros(n, bool)
    used[ke.ravel()] = True
    used |= ~np.isin(np.arange(n), e.ravel())              # isolated vertices stay
    return _keep(skel, v, ke, r, used) if not used.all() else _skeleton(v, ke, r, skel.id)
