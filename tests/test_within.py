import numpy as np
import pytest

from neu_skel import post, seams, within
from neu_skel.config import SkeletonConfig


def _u_turn():
    """One body: two straight neurites a voxel apart, linked only at their far end."""
    m = np.zeros((60, 40, 20), np.uint64)
    m[5:55, 10:13, 8:11] = 7
    m[5:55, 14:17, 8:11] = 7
    m[52:55, 10:17, 8:11] = 7
    return m


def _reader(m):
    return within.mask_reader(m, (0, 0, 0), 7)


def _identity(p):
    return np.asarray(p, float)


def test_ends_across_a_gap_are_not_linked_but_ends_along_the_neurite_are():
    read = _reader(_u_turn())
    near = within.Linked(read, np.array([10, 12, 9.]), 3)
    assert near((13, 11, 9)) and not near((10, 14, 9))


def test_a_volume_read_in_chunks_matches_the_array():
    m = _u_turn()

    class Backend:
        shape, chunks = m.shape, (16, 16, 16)

        def read_region(self, region):
            return m[region]
    a, b = within.volume_reader(Backend(), 7), _reader(m)
    for lo, hi in (((-3, -3, -3), (20, 30, 25)), ((40, 5, 2), (70, 45, 18)), ((61, 0, 0), (65, 4, 4))):
        assert np.array_equal(a(lo, hi), b(lo, hi))


def _loose_piece():
    """Neurite A in two pieces 6 apart, the loose one 2 from the neurite across the gap."""
    a = np.array([[z, 12, 9.] for z in range(5, 20)])
    rest = np.array([[z, 12, 9.] for z in range(25, 53)] + [[z, 14, 9.] for z in range(52, 4, -1)])
    v = np.concatenate([a, rest])
    e = [(i, i + 1) for i in range(len(v) - 1) if i != len(a) - 1]
    return post._skeleton(v, e, np.full(len(v), 1.5)), len(a)


def test_a_loose_piece_joins_along_its_neurite_not_across_the_gap():
    sk, n = _loose_piece()

    def added(accept):
        out = post.join_close_components(sk, radius_nm=8, accept=accept)
        return np.linalg.norm(np.diff(out.vertices[out.edges[len(sk.edges):]], axis=1)[:, 0], axis=1)
    assert added(None) == pytest.approx([2])
    assert added(within.fusion_test(_reader(_u_turn()), _identity)) == pytest.approx([6])


def test_a_piece_the_body_does_not_link_may_join_only_if_it_is_separate():
    m = _u_turn()
    p, q = np.array([10, 12, 9.]), np.array([10, 14, 9.])
    piece = np.array([[z, 12, 9.] for z in range(8, 15)])
    accept = within.fusion_test(_reader(m), _identity)
    assert not accept(p, q, piece)                    # runs on past the box: linked elsewhere
    m[:7, 10:13] = 0
    m[16:, 10:13] = 0
    assert within.fusion_test(_reader(m), _identity)(p, q, piece)


def test_a_cut_point_attaches_along_its_neurite():
    V, R, E = [np.array([10, 14, 9.]), np.array([20, 14, 9.]), np.array([15, 11, 9.]), np.array([25, 11, 9.])], [1.] * 4, [(0, 1), (2, 3)]
    p = np.array([12, 12, 9.])
    assert seams.attach(list(V), list(R), list(E), p, 0.25)[1] == pytest.approx(2)
    near = within.Linked(_reader(_u_turn()), p, 5)
    j, d = seams.attach(V, R, E, p, 0.25, lambda q, d: near(q))
    assert (j, d) == (2, pytest.approx(np.sqrt(10)))
    assert seams.attach(V, R, E, p, 0.25, lambda q, d: False) == (-1, np.inf)


def test_the_command_passes_the_option_on():
    from neu_skel.cli import _parse_args, _seam_settings
    base = ["run", "--src", "a", "--dst", "b", "--serial"]
    assert _seam_settings(_parse_args(base + ["--joins-within-body"]))["joins_within_body"] is True
    assert set(_seam_settings(_parse_args(base))) <= set(SkeletonConfig.__dataclass_fields__)
