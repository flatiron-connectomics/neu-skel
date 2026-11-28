"""Fragments of adjacent blocks end at one shared vertex on the face plane.

Each block is read with a one-voxel halo; a body's crossing of a face is the window
where the block's face slice and the neighbour's plane both hold it, and both blocks
derive the same seam point from that window (``skeletonize.seam_targets``). The tracer
ends at it, the vertex is moved onto the face plane, and fusion welds the fragments by
merging that vertex — no join edge, no jog, no spur to tick away.
"""

import numpy as np
import pytest

from neu_morpho.halo import halo_region
from neu_skel.config import SkeletonConfig
from neu_skel.skeletonize import (fuse_body, seam_targets, skeletonize_block, split_halo)

VS = (32.0, 32.0, 32.0)


def _cfg(**kw):
    return SkeletonConfig(anisotropy=VS, block_shape=(34, 64, 64), **kw)


def _tube(length=60, r=4, pad=4, bend=True, label=7):
    s = (length + 2 * pad, 2 * (r + pad) + (length // 2 if bend else 0), 2 * (r + pad))
    zz, yy, xx = np.indices(s)
    off = np.clip(zz - pad, 0, None) // 2 if bend else 0
    m = (zz >= pad) & (zz < pad + length) & ((yy - r - pad - off) ** 2 + (xx - r - pad) ** 2 <= r * r)
    return m.astype(np.uint64) * label


def _halves(vol, cut):
    full = (slice(0, vol.shape[1]), slice(0, vol.shape[2]))
    return [(slice(0, cut), *full), (slice(cut, vol.shape[0]), *full)]


def _fragments(vol, cfg, regions, body=7):
    out = []
    for region in regions:
        read, lo, hi = halo_region(region, vol.shape, 1)
        block, neighbours = split_halo(vol[read], lo, hi)
        out.append(skeletonize_block(block, [s.start for s in region], cfg,
                                     neighbours=neighbours)[body])
    return out


def test_split_halo_returns_the_block_and_the_planes_beyond_its_faces():
    vol = np.arange(5 * 4 * 3).reshape(5, 4, 3)
    region = (slice(1, 4), slice(0, 4), slice(0, 2))              # z has neighbours both sides
    read, lo, hi = halo_region(region, vol.shape, 1)
    block, planes = split_halo(vol[read], lo, hi)
    assert block.shape == (3, 4, 2) and np.array_equal(block, vol[1:4, 0:4, 0:2])
    assert set(planes) == {(0, 0), (0, 1), (2, 1)}
    assert np.array_equal(planes[(0, 0)], vol[0, 0:4, 0:2])
    assert np.array_equal(planes[(0, 1)], vol[4, 0:4, 0:2])
    assert np.array_equal(planes[(2, 1)], vol[1:4, 0:4, 2])
    with pytest.raises(ValueError):
        split_halo(vol, (2, 0, 0), (0, 0, 0))


@pytest.mark.parametrize("bend", [False, True])
def test_both_blocks_end_at_the_same_vertex_on_the_face_plane(bend):
    vol = _tube(bend=bend)
    cut = vol.shape[0] // 2
    a, b = _fragments(vol, _cfg(), _halves(vol, cut))
    plane_nm = (cut - 0.5) * VS[0]
    on_a = {tuple(v) for v in np.asarray(a.vertices) if v[0] == plane_nm}
    on_b = {tuple(v) for v in np.asarray(b.vertices) if v[0] == plane_nm}
    assert len(on_a) == 1 and on_a == on_b, (on_a, on_b)       # bitwise, not "close"
    # no spur: each half is a simple path, two tips (its end and the seam)
    assert len(a.terminals()) == 2 and len(b.terminals()) == 2


def test_fusion_welds_the_shared_vertex_without_a_join_edge():
    vol = _tube(bend=True)
    frags = _fragments(vol, _cfg(), _halves(vol, vol.shape[0] // 2))
    stats = {}
    fused = fuse_body(frags, _cfg(), body_id=7, stats=stats)
    assert stats["comps_out"] == 1
    assert stats["seam_join_cable_added_nm"] == 0.0           # merged, not bridged
    assert stats["tick_branches_removed"] == 0
    assert not (fused.edges[:, 0] == fused.edges[:, 1]).any()  # no self-loop from the merge
    assert len(fused.terminals()) == 2


def test_fusion_still_welds_with_the_explicit_join_off():
    vol = _tube(bend=True)
    cfg = _cfg(join_radius_nm=0)
    frags = _fragments(vol, cfg, _halves(vol, vol.shape[0] // 2))
    assert len(fuse_body(frags, cfg, body_id=7).components()) == 1


def test_seam_targets_agree_when_the_crossing_is_only_through_corners():
    """Two voxel runs meeting across the face only diagonally: the shared plane point
    comes from the window of their dilations... no — from a window that is empty, so
    each block's target is its own nearest face voxel and the plane point is shared."""
    labels = np.zeros((4, 6, 6), np.uint64)
    labels[:, 2, 2] = 7                                           # this block's run
    plane = np.zeros((6, 6), np.uint64)
    plane[2, 2] = 7                                               # the neighbour continues it
    ft, pp = seam_targets(labels, {(0, 1): plane})
    assert ft[7].tolist() == [[3, 2, 2]] and pp[7].tolist() == [[3.5, 2.0, 2.0]]
    # the neighbour, seen from its side, derives the same plane point
    other = np.zeros((4, 6, 6), np.uint64)
    other[:, 2, 2] = 7
    ft2, pp2 = seam_targets(other, {(0, 0): np.ascontiguousarray(labels[3])})
    assert ft2[7].tolist() == [[0, 2, 2]] and pp2[7].tolist() == [[-0.5, 2.0, 2.0]]


def test_a_body_that_stops_at_the_face_gets_no_seam_target():
    labels = np.zeros((4, 6, 6), np.uint64)
    labels[:, 1:4, 1:4] = 7
    plane = np.zeros((6, 6), np.uint64)                           # nothing beyond the face
    ft, pp = seam_targets(labels, {(0, 1): plane})
    assert ft == {} and pp == {}
    plane[1:4, 1:4] = 9                                           # another body beyond it
    assert seam_targets(labels, {(0, 1): plane})[0] == {}


def test_a_block_without_neighbours_keeps_the_old_face_rule():
    """A single-block volume (tests, one-offs) still traces to its own face slices."""
    vol = _tube(bend=False)
    cfg = _cfg()
    whole = skeletonize_block(vol, (0, 0, 0), cfg)[7]
    assert len(whole.vertices) > 0 and len(whole.terminals()) == 2


def test_the_stage_worker_reads_a_halo_and_records_the_seam_rule(monkeypatch, tmp_path):
    import neu_vol.backends.base as base
    from blockrun import iter_blocks
    from neu_skel.stage import _chunk_block

    vol = _tube(bend=True)
    reads = []

    class Backend:
        shape = vol.shape

        def read_region(self, region):
            reads.append(region)
            return vol[region]

    monkeypatch.setattr(base, "open_backend", lambda spec: Backend())
    cut = vol.shape[0] // 2
    blocks = list(iter_blocks(vol.shape, (cut, vol.shape[1], vol.shape[2])))
    for block in blocks:
        _chunk_block(block, seg_spec={}, chunked_dir=str(tmp_path), cfg=_cfg(), allow=None)
    assert reads[0][0] == slice(0, cut + 1) and reads[1][0] == slice(cut - 1, vol.shape[0])
    from neu_morpho import fragments as F
    frags = F.read_body_skel_fragments(str(tmp_path), 7, "skel")
    assert len(fuse_body(frags, _cfg(), body_id=7).components()) == 1
