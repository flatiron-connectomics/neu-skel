"""neu_skel.post against kimimaro.post: the same results where kimimaro is right, and
tick removal that never disconnects a skeleton where kimimaro's does."""
import numpy as np
import pytest

from neu_skel import post


def _sk(vertices, edges, radius=None):
    from osteoid import Skeleton
    v = np.asarray(vertices, np.float32).reshape(-1, 3)
    s = Skeleton(vertices=v, edges=np.asarray(edges, np.uint32).reshape(-1, 2), segid=1)
    s.radius = np.asarray(np.ones(len(v)) * 10 if radius is None else radius, np.float32)
    return s


def _n_comps(s):
    return len(s.components())


def _edge_set(s):
    v = np.round(np.asarray(s.vertices, float), 3)
    return {frozenset((tuple(v[a]), tuple(v[b]))) for a, b in np.asarray(s.edges)}


def _line(p0, p1, n):
    return [tuple(p0 + (p1 - p0) * t) for t in np.linspace(0, 1, n)]


def _bridge_arbor():
    """A branch point B carrying a 100 nm tick, joined by 100 nm stretches to two branch
    points C and D, each with two 2 um branches. Removing the tick leaves C-B-D, 200 nm
    between two branch points."""
    V, E = [], []

    def add_path(pts, start=None):
        idx = []
        for i, p in enumerate(pts):
            if i == 0 and start is not None:
                idx.append(start)
                continue
            V.append(p)
            idx.append(len(V) - 1)
        E.extend(zip(idx[:-1], idx[1:]))
        return idx

    B = add_path([(0.0, 0.0, 0.0)])[0]
    add_path(_line(np.array([0., 0, 0]), np.array([0., 100, 0]), 3), start=B)          # tick
    C = add_path(_line(np.array([0., 0, 0]), np.array([-100., 0, 0]), 3), start=B)[-1]
    D = add_path(_line(np.array([0., 0, 0]), np.array([100., 0, 0]), 3), start=B)[-1]
    for c, sx in ((C, -1), (D, 1)):
        p = np.asarray(V[c], float)
        add_path(_line(p, p + np.array([sx * 2000., 1500, 0]), 6), start=c)
        add_path(_line(p, p + np.array([sx * 2000., -1500, 0]), 6), start=c)
    return _sk(V, E)


def test_tick_removal_keeps_a_stretch_between_branch_points():
    s = _bridge_arbor()
    out = post.remove_ticks(s, 500.0)
    assert _n_comps(out) == 1
    assert len(out.terminals()) == 4                       # the tick went, the four branches stayed
    assert out.cable_length() == pytest.approx(s.cable_length() - 100.0, rel=1e-5)


def test_kimimaro_tick_removal_splits_that_arbor():
    """Why post.remove_ticks exists. If this starts failing, kimimaro has fixed it."""
    from kimimaro.post import remove_ticks
    from neu_skel.skeletonize import normalize_dtypes
    assert _n_comps(remove_ticks(normalize_dtypes(_bridge_arbor()), 500.0)) == 2


def _random_tree(rng, n, step=(20, 300)):
    v = [np.zeros(3)]
    e = []
    for i in range(1, n):
        p = int(rng.integers(0, i))
        d = rng.normal(size=3)
        v.append(v[p] + d / np.linalg.norm(d) * rng.uniform(*step))
        e.append((p, i))
    return _sk(np.array(v), e)


@pytest.mark.parametrize("seed", range(40))
def test_ticks_never_disconnect_and_agree_with_kimimaro_where_it_does_not(seed):
    from kimimaro.post import remove_ticks
    from neu_skel.skeletonize import normalize_dtypes
    rng = np.random.default_rng(seed)
    s = _random_tree(rng, int(rng.integers(5, 120)))
    ours = post.remove_ticks(s, 400.0)
    assert _n_comps(ours) == 1
    # every remaining tip path to a branch point is at least the threshold
    theirs = normalize_dtypes(remove_ticks(normalize_dtypes(_sk(s.vertices, s.edges)), 400.0).consolidate())
    if _n_comps(theirs) == 1:
        assert _edge_set(ours.consolidate()) == _edge_set(theirs)


def test_no_tip_path_shorter_than_the_threshold_survives():
    rng = np.random.default_rng(7)
    for _ in range(20):
        s = post.remove_ticks(_random_tree(rng, 80), 400.0)
        v, e = np.asarray(s.vertices, float), np.asarray(s.edges)
        deg = np.bincount(e.ravel(), minlength=len(v))
        if (deg >= 3).sum() == 0:
            continue
        adj = {i: [] for i in range(len(v))}
        for a, b in e:
            adj[a].append(b)
            adj[b].append(a)
        for t in np.flatnonzero(deg == 1):
            prev, cur, length = -1, t, 0.0
            while True:
                nxt = [x for x in adj[cur] if x != prev]
                if deg[cur] != 2 and cur != t:
                    break
                length += float(np.linalg.norm(v[cur] - v[nxt[0]]))
                prev, cur = cur, nxt[0]
            if deg[cur] >= 3:
                assert length >= 400.0


def test_a_short_unbranched_component_is_kept():
    s = _sk([(0, 0, 0), (50, 0, 0), (100, 0, 0)], [(0, 1), (1, 2)])
    assert post.remove_ticks(s, 500.0).cable_length() == pytest.approx(100.0)


# ---------------------------------------------------------------------------- loops
def _cycle_case(n_tails):
    """A square loop with ``n_tails`` long tails at distinct corners."""
    sq = [(0, 0, 0), (0, 100, 0), (100, 100, 0), (100, 0, 0)]
    V = list(sq)
    E = [(0, 1), (1, 2), (2, 3), (3, 0)]
    out = [(-1000, -1000, 0), (-1000, 1100, 0), (1100, 1100, 0), (1100, -1000, 0)]
    for k in range(n_tails):
        V.append(out[k])
        E.append((k, len(V) - 1))
    return _sk(V, E, radius=np.full(len(V), 200.0))


@pytest.mark.parametrize("n_tails", [0, 1, 2, 3])
def test_remove_loops_handles_each_case_as_kimimaro_does(n_tails):
    from kimimaro.post import remove_loops
    ours = post.remove_loops(_cycle_case(n_tails))
    theirs = remove_loops(_cycle_case(n_tails))
    assert _edge_set(ours.consolidate()) == _edge_set(theirs.consolidate())


def test_remove_loops_leaves_a_forest():
    rng = np.random.default_rng(3)
    for _ in range(10):
        s = _random_tree(rng, 60)
        extra = rng.integers(0, len(s.vertices), size=(8, 2))
        extra = extra[extra[:, 0] != extra[:, 1]]
        s = _sk(s.vertices, np.vstack([s.edges, extra]), radius=np.full(len(s.vertices), 500.0))
        out = post.remove_loops(s).consolidate()
        assert len(out.edges) == len(out.vertices) - _n_comps(out)


# ---------------------------------------------------------------------------- joins, dust
def _pieces(gap):
    a = _line(np.array([0., 0, 0]), np.array([1000., 0, 0]), 11)
    b = _line(np.array([1000. + gap, 0, 0]), np.array([2000. + gap, 0, 0]), 11)
    c = _line(np.array([0., 5000, 0]), np.array([1000., 5000, 0]), 11)
    V = a + b + c
    E = [(i, i + 1) for i in range(10)] + [(i, i + 1) for i in range(11, 21)] + [(i, i + 1) for i in range(22, 32)]
    return _sk(V, E, radius=np.full(len(V), 40.0))


@pytest.mark.parametrize("gap,radius,expect", [(30.0, 32.0, 2), (40.0, 32.0, 3), (30.0, np.inf, 1)])
def test_join_close_components_matches_kimimaro(gap, radius, expect):
    import kimimaro
    ours = post.join_close_components(_pieces(gap), radius_nm=radius)
    theirs = kimimaro.join_close_components(_pieces(gap), radius=radius)
    assert _n_comps(ours) == _n_comps(theirs) == expect
    assert ours.cable_length() == pytest.approx(theirs.cable_length(), rel=1e-6)


@pytest.mark.parametrize("gap,expect", [(70.0, 2), (90.0, 3)])
def test_radius_restricted_join_needs_the_cross_sections_to_nearly_touch(gap, expect):
    import kimimaro
    ours = post.join_close_components(_pieces(gap), restrict_by_radius=True)
    theirs = kimimaro.join_close_components(_pieces(gap), restrict_by_radius=True)
    assert _n_comps(ours) == _n_comps(theirs) == expect


def test_remove_dust_matches_kimimaro():
    from kimimaro.post import remove_dust
    s = _pieces(500.0)
    for t in (500.0, 999.0, 1000.0, 1500.0):
        assert _n_comps(post.remove_dust(s, t)) == _n_comps(remove_dust(s, t))
        assert post.remove_dust(s, t).cable_length() == pytest.approx(remove_dust(s, t).cable_length())


def test_remove_loops_leaves_no_bare_vertices():
    out = post.remove_loops(_cycle_case(1))
    e = np.asarray(out.edges)
    assert np.isin(np.arange(len(out.vertices)), e.ravel()).all()


def test_a_bare_vertex_is_not_joined():
    s = _pieces(30.0)
    v = np.vstack([np.asarray(s.vertices), [[500.0, 20.0, 0.0]]])
    bare = _sk(v, s.edges, radius=np.full(len(v), 40.0))
    out = post.join_close_components(bare, restrict_by_radius=True)
    assert len(out.edges) == len(s.edges) + 1          # only the gap between the two lines
