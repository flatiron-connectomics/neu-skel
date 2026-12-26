"""Seam re-tracing: skeletons across block faces without a seam artefact.

Each block is traced with ``seam_halo_vox`` voxels of context and its fragment cut back
to more than ``seam_zone_vox`` from its internal faces; the cut points are recorded. What
lies within the zone is traced again, once, by pieces that end exactly at those points:

- The zone is split by a second grid, offset by half a block, into **stars**: each holds
  one block corner, the edges running from it and the adjacent quarter-faces, so the
  hard geometry (corners, edges) is never cut. Neighbouring stars meet only on flat cuts
  across the middle of a face.
- Stars are coloured like a 3D checkerboard. Even stars are traced first, ending at the
  block cut points around them, and hand their own cut points on; odd stars end at both.
- A receiving piece holds each incoming cut point as a vertex at exactly the stored
  position, so fusion welds the pieces by merging identical vertices.
- A star keeps its trace only where the kept block traces do not already cover the
  neurite (within its radius of a kept block-trace point), up to
  ``seam_hysteresis_vox + 2`` past the zone boundary, so where a neurite runs along the
  boundary the two traces never both keep it as near-parallel strands.
- **Hysteresis**: a piece of block trace that never gets ``seam_hysteresis_vox`` deeper
  than the zone boundary (a neurite skimming along it) is dropped with its cut points,
  and the star's path is kept there instead.

Everything here works in GLOBAL skeleton-scale voxel coordinates (a voxel's centre at its
index; a face between voxels f-1 and f is the plane f - 0.5). Fragments leave in global nm
via :func:`to_nm`, and a cut point's nm value is stored exactly as its fragment holds it.

Measured on 50 384^3 crops of a production segmentation chosen at seam failures: 512-voxel
blocks with halo 48, zone 24, star context 48, hysteresis 8 gave 1 winding (``seams="plane"``
at 256^3: 57), no extra splits, no crop with cable more than 10% off the seam-free trace,
and a 95th-percentile distance from it near faces of 30 nm (139).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

#: A zone trace sees this many voxels past what it keeps, so what it keeps is clear of the
#: artificial wall where its region ends (traced paths bend toward such a wall).
PAD = 6


# --------------------------------------------------------------------------- geometry
def grid_shape(shape, block) -> tuple[int, int, int]:
    return tuple(-(-int(s) // int(b)) for s, b in zip(shape, block))


def block_planes(index, block, grid) -> list[list[float]]:
    """Per axis, the block's internal faces as plane coordinates (f - 0.5)."""
    out = []
    for i, b, g in zip(index, block, grid):
        p = []
        if i > 0:
            p.append(i * b - 0.5)
        if i + 1 < g:
            p.append((i + 1) * b - 0.5)
        out.append(p)
    return out


def star_box(index, block, shape) -> tuple[np.ndarray, np.ndarray]:
    """The voxels [lo, hi) of star ``index``: the cube of one block centred on block
    corner ``index * block``, clipped to the volume."""
    c = np.asarray(index) * np.asarray(block)
    half = np.asarray(block) // 2
    return np.maximum(c - half, 0), np.minimum(c + half, np.asarray(shape))


def star_planes(index, block, grid) -> list[list[float]]:
    """Per axis, the internal face through star ``index``'s centre (the only one in it)."""
    return [[i * b - 0.5] if 0 < i < g else [] for i, b, g in zip(index, block, grid)]


def star_colour(index) -> int:
    return int(sum(index)) % 2


def owner_star(points_vox, block) -> np.ndarray:
    """The star each point (global voxels) lies in."""
    p = np.asarray(points_vox, float)
    b = np.asarray(block, float)
    return np.floor((p + 0.5 + np.asarray(block) // 2) / b).astype(np.int64)


def star_blocks(index, grid):
    """The (up to 8) existing blocks around star ``index``."""
    ranges = [[j for j in (i - 1, i) if 0 <= j < g] for i, g in zip(index, grid)]
    return [(a, b, c) for a in ranges[0] for b in ranges[1] for c in ranges[2]]


def plan_stars(blocks_run, roi_blocks, grid, block, shape):
    """Stars to trace: those with an internal face and voxels in the volume, at least one
    run block around them, and every existing block around them inside the run's ROI (a
    star at the ROI's edge would miss its neighbours' cut points; it is left for a run
    that covers them)."""
    run, roi = set(map(tuple, blocks_run)), set(map(tuple, roi_blocks))
    out = set()
    for b in run:
        for s in [(b[0] + i, b[1] + j, b[2] + k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]:
            if s in out or not any(0 < x < g for x, g in zip(s, grid)):
                continue
            lo, hi = star_box(s, block, shape)
            if (hi <= lo).any():
                continue
            around = star_blocks(s, grid)
            if all(a in roi for a in around):
                out.add(s)
    return sorted(out)


def face_distance(points_vox, planes) -> np.ndarray:
    """Distance (voxels) from each point to the nearest of ``planes`` (per axis)."""
    p = np.asarray(points_vox, float).reshape(-1, 3)
    d = np.full(len(p), np.inf)
    for a, ps in enumerate(planes):
        for x in ps:
            d = np.minimum(d, np.abs(p[:, a] - x))
    return d


def zone_mask(lo, hi, planes, limit) -> np.ndarray:
    """Boolean over the voxels [lo, hi): within ``limit`` voxels of one of ``planes``."""
    out = np.zeros(tuple(np.asarray(hi) - np.asarray(lo)), bool)
    for a, ps in enumerate(planes):
        i = np.arange(lo[a], hi[a], dtype=float)
        near = np.zeros(len(i), bool)
        for x in ps:
            near |= np.abs(i - x) < limit
        shape = [1, 1, 1]
        shape[a] = len(i)
        out |= near.reshape(shape)
    return out


def zone_pad(cfg) -> int:
    """How far past the zone a star's trace sees."""
    return cfg.seam_hysteresis_vox + 2 + PAD if cfg.seam_hysteresis_vox else PAD


def check_config(cfg) -> None:
    b = min(cfg.block_shape)
    if cfg.tracer != "neutu":
        raise ValueError("seams='retrace' needs tracer='neutu' (it traces to required endpoints)")
    if 2 * (cfg.seam_zone_vox + zone_pad(cfg)) >= b:
        raise ValueError(f"seam_zone_vox + its pad ({cfg.seam_zone_vox} + {zone_pad(cfg)}) must be "
                         f"under half the block ({b})")
    if cfg.seam_zone_vox < 1 or cfg.seam_halo_vox < 0 or cfg.seam_star_context_vox < 0:
        raise ValueError("seam_zone_vox must be >= 1, seam_halo_vox and seam_star_context_vox >= 0")


def to_nm(v_vox, cfg, level_origin_nm) -> np.ndarray:
    """Global voxels -> global nm, float32, the one conversion every piece uses."""
    vs = np.asarray(cfg.anisotropy, np.float32)
    return (np.asarray(v_vox, np.float64).astype(np.float32) * vs
            + np.asarray(level_origin_nm, np.float32)).astype(np.float32)


def to_vox(v_nm, cfg, level_origin_nm) -> np.ndarray:
    return (np.asarray(v_nm, float) - np.asarray(level_origin_nm, float)) / np.asarray(cfg.anisotropy, float)


# --------------------------------------------------------------------------- pieces
def crop_by(v, r, e, inside, step=0.5):
    """Keep the parts of a skeleton where ``inside`` holds. Each edge is tested every
    ``step`` voxels along its length, not only at its ends (a simplified edge can span a
    whole region), and where it crosses in or out it ends at a new vertex, placed by
    bisection. Returns (v, r, e, indices of the new cut vertices)."""
    v, r, e = np.asarray(v, float).reshape(-1, 3), np.asarray(r, float), np.asarray(e, int).reshape(-1, 2)
    ins_v = inside(v) if len(v) else np.zeros(0, bool)
    idx = -np.ones(len(v), int)
    keep = np.flatnonzero(ins_v)
    idx[keep] = np.arange(len(keep))
    nv, nr, ne, cuts = list(v[keep]), list(r[keep]), [], []
    if not len(e):
        return v[keep], r[keep], np.zeros((0, 2), int), cuts
    L = np.linalg.norm(v[e[:, 1]] - v[e[:, 0]], axis=1)
    n = np.maximum(1, np.ceil(L / step).astype(int))
    starts = np.concatenate([[0], np.cumsum(n + 1)])
    t_all = np.concatenate([np.linspace(0, 1, k + 1) for k in n])
    owner = np.repeat(np.arange(len(e)), n + 1)
    pts = v[e[owner, 0]] + t_all[:, None] * (v[e[owner, 1]] - v[e[owner, 0]])
    ins_all = inside(pts)

    def crossing(a, b, t0, t1):
        lo, hi, inside_lo = t0, t1, inside((v[a] + t0 * (v[b] - v[a]))[None])[0]
        for _ in range(30):
            mid = (lo + hi) / 2
            if inside((v[a] + mid * (v[b] - v[a]))[None])[0] == inside_lo:
                lo = mid
            else:
                hi = mid
        return lo if inside_lo else hi                 # the crossing, on the inside

    for k, (a, b) in enumerate(e):
        ins = ins_all[starts[k]:starts[k + 1]].copy()
        ins[0], ins[-1] = ins_v[a], ins_v[b]
        t = t_all[starts[k]:starts[k + 1]]
        if ins.all():
            ne.append((idx[a], idx[b]))
            continue
        if not ins.any():
            continue
        prev = idx[a] if ins[0] else None              # the open end of the current run
        for j in range(len(t) - 1):
            if ins[j] == ins[j + 1]:
                continue
            tc = crossing(a, b, t[j], t[j + 1])
            nv.append(v[a] + tc * (v[b] - v[a]))
            nr.append(r[a] + tc * (r[b] - r[a]))
            c = len(nv) - 1
            cuts.append(c)
            if ins[j]:                                 # leaving: close the run
                ne.append((prev, c))
                prev = None
            else:                                      # entering: open a run
                prev = c
        if prev is not None:
            ne.append((prev, idx[b]))
    return (np.asarray(nv, float).reshape(-1, 3), np.asarray(nr, float),
            np.asarray(ne, int).reshape(-1, 2), cuts)


def drop_bare(v, r, e, cuts):
    """Drop vertices with no edge (a one-voxel sliver of a mask traces to one): they
    carry no cable and osteoid cannot split them into components."""
    used = np.zeros(len(v), bool)
    used[np.asarray(e, int).ravel()] = True
    if used.all():
        return v, r, e, cuts
    idx = -np.ones(len(v), int)
    idx[used] = np.arange(int(used.sum()))
    return v[used], r[used], idx[np.asarray(e, int)].reshape(-1, 2), [int(idx[c]) for c in cuts if used[c]]


def drop_excursions(v, r, e, cuts, planes, zone, hyst):
    """Drop the connected pieces of a cut-back block trace that never get ``hyst`` voxels
    deeper than the zone boundary, with their cut points. Returns (v, r, e, cuts)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if hyst <= 0 or not len(v):
        return v, r, e, cuts
    lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v),) * 2),
                               directed=False)[1]
    deep = np.zeros(lab.max() + 1)
    np.maximum.at(deep, lab, face_distance(v, planes))
    if len(e):                     # along the edges too: a simplified edge can be long
        n = np.maximum(1, np.ceil(np.linalg.norm(v[e[:, 1]] - v[e[:, 0]], axis=1) / 0.5).astype(int))
        owner = np.repeat(np.arange(len(e)), n + 1)
        t = np.concatenate([np.linspace(0, 1, k + 1) for k in n])
        pts = v[e[owner, 0]] + t[:, None] * (v[e[owner, 1]] - v[e[owner, 0]])
        np.maximum.at(deep, lab[e[owner, 0]], face_distance(pts, planes))
    keep = deep[lab] >= zone + hyst
    if keep.all():
        return v, r, e, cuts
    idx = -np.ones(len(v), int)
    idx[keep] = np.arange(int(keep.sum()))
    ke = e[keep[e[:, 0]] & keep[e[:, 1]]]
    return v[keep], r[keep], idx[ke], [int(idx[c]) for c in cuts if keep[c]]


def cover_points(v, r, e, planes, limit, step=0.5):
    """Points every ``step`` voxels along a kept block trace, with radii, where it lies
    within ``limit`` of a face: what a star must not trace a second time."""
    if not len(e):
        return np.zeros((0, 3)), np.zeros(0)
    n = np.maximum(1, np.ceil(np.linalg.norm(v[e[:, 1]] - v[e[:, 0]], axis=1) / step).astype(int))
    owner = np.repeat(np.arange(len(e)), n + 1)
    t = np.concatenate([np.linspace(0, 1, k + 1) for k in n])[:, None]
    pts = v[e[owner, 0]] + t * (v[e[owner, 1]] - v[e[owner, 0]])
    rad = r[e[owner, 0]] + t[:, 0] * (r[e[owner, 1]] - r[e[owner, 0]])
    near = face_distance(pts, planes) < limit
    return pts[near], rad[near]


def trace_mask(sub, cfg, targets=None, dust=None, protect_targets=False):
    """neutu_trace + simplification on one body's mask; voxel units local to ``sub``.
    With ``protect_targets`` the vertices at ``targets`` survive simplification."""
    from . import neutu_trace, swc_simplify

    tg = np.zeros((0, 3), np.int64) if targets is None else np.asarray(targets, np.int64).reshape(-1, 3)
    sk = neutu_trace.skeletonize(
        np.ascontiguousarray(sub), scale=cfg.neutu_scale, const=cfg.neutu_const_vox,
        min_length=cfg.neutu_min_length_vox, cost=cfg.neutu_cost, edge_max_gb=cfg.neutu_edge_max_gb,
        face_targets=tg, dust_threshold=cfg.dust_threshold if dust is None else dust)
    v, r, e = np.asarray(sk.vertices, float), np.asarray(sk.radii, float), np.asarray(sk.edges, int)
    if not len(v):
        return None
    if cfg.neutu_simplify:
        protect = None
        if protect_targets and len(tg):
            tset = {tuple(t) for t in tg}
            protect = np.array([tuple(np.round(x).astype(int)) in tset for x in v])
        v, r, e = swc_simplify.simplify(v, r, e, protect=protect)
    return v, r, np.asarray(e, int).reshape(-1, 2)


def attach(V, R, E, p, snap, accept=None):
    """The nearest point to ``p`` on the edges ``E`` (lists, mutated): returns (vertex
    index, distance), splitting that edge unless an end is within ``snap``. With
    ``accept(q, d)``, the nearest point it accepts, or ``(-1, inf)``."""
    def nearest(d, q):
        if accept is None:
            return int(np.argmin(d))
        return next((int(k) for k in np.argsort(d, kind="stable") if accept(q[k], d[k])), -1)

    if not E:
        q = np.asarray(V, float)
        d = np.linalg.norm(q - p, axis=1)
        k = nearest(d, q)
        return (k, float(d[k])) if k >= 0 else (-1, np.inf)
    e = np.asarray(E, int)
    Va = np.asarray(V, float)
    a, b = Va[e[:, 0]], Va[e[:, 1]]
    ab = b - a
    t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0, 1)
    q = a + t[:, None] * ab
    d = np.linalg.norm(q - p, axis=1)
    k = nearest(d, q)
    if k < 0:
        return -1, np.inf
    u, w = (int(x) for x in e[k])
    if np.linalg.norm(q[k] - a[k]) <= snap:
        return u, float(d[k])
    if np.linalg.norm(q[k] - b[k]) <= snap:
        return w, float(d[k])
    n = len(V)
    V.append(q[k])
    R.append(R[u] + t[k] * (R[w] - R[u]))
    E[k] = (u, n)
    E.append((n, w))
    return n, float(d[k])


def _skeleton(v_nm, r_nm, e, body_id):
    from osteoid import Skeleton
    s = Skeleton(vertices=np.asarray(v_nm, np.float32).reshape(-1, 3),
                 edges=np.asarray(e, np.uint32).reshape(-1, 2), segid=int(body_id))
    s.radii = np.asarray(r_nm, np.float32)
    return s


def _ends_table(rows):
    """Cut points as arrays: body, pos_nm (exact fragment values), radius_nm, star."""
    if not rows:
        return {"body": np.zeros(0, np.uint64), "pos_nm": np.zeros((0, 3), np.float32),
                "radius_nm": np.zeros(0, np.float32), "star": np.zeros((0, 3), np.int64)}
    return {"body": np.array([x[0] for x in rows], np.uint64),
            "pos_nm": np.array([x[1] for x in rows], np.float32).reshape(-1, 3),
            "radius_nm": np.array([x[2] for x in rows], np.float32),
            "star": np.array([x[3] for x in rows], np.int64).reshape(-1, 3)}


# --------------------------------------------------------------------------- block interiors
def trace_block(labels, read_lo, block_lo, block_hi, index, grid, cfg, present,
                level_origin_nm=(0.0, 0.0, 0.0)):
    """Trace each body present in the block on the whole read (block + halo), cut back to
    the block's voxels farther than the zone from its internal faces.

    ``labels`` is the read, whose voxel 0 is global voxel ``read_lo``. Returns
    ``(fragments {body: Skeleton in global nm}, ends table, cover {body: (points, radii)})``,
    the cover being where the kept trace lies near the faces, in voxels.
    """
    from .skeletonize import _label_boxes

    vs = float(cfg.anisotropy[0])
    planes = block_planes(index, cfg.block_shape, grid)
    M, hyst = cfg.seam_zone_vox, cfg.seam_hysteresis_vox
    blo, bhi = np.asarray(block_lo) - 0.5, np.asarray(block_hi) - 0.5
    read_lo = np.asarray(read_lo)

    def inside(p):
        return np.all((p >= blo) & (p < bhi), axis=1) & (face_distance(p, planes) >= M)

    boxes = _label_boxes(labels)
    frags, ends, cover = {}, [], {}
    for body in present:
        box = boxes.get(int(body))
        if box is None:
            continue
        lo, hi, count = box
        if count < cfg.dust_threshold:
            continue
        lo = np.maximum(0, lo - 1)
        hi = np.minimum(np.asarray(labels.shape), hi + 1)
        got = trace_mask(labels[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] == body, cfg)
        if got is None:
            continue
        v, r, e = got
        v = v + lo + read_lo                                   # global voxels
        v, r, e, cuts = drop_bare(*crop_by(v, r, e, inside))
        if not len(v):
            continue
        v, r, e, cuts = drop_excursions(v, r, e, cuts, planes, M, hyst)
        if not len(v):
            continue
        pts, rad = cover_points(v, r, e, planes, M + hyst + 4)
        if len(pts):
            cover[int(body)] = (pts, rad)
        v_nm = to_nm(v, cfg, level_origin_nm)
        frags[int(body)] = _skeleton(v_nm, r * vs, e, body)
        for c in cuts:
            ends.append((int(body), v_nm[c], r[c] * vs, owner_star(v[c][None], cfg.block_shape)[0]))
    return frags, _ends_table(ends), cover


# --------------------------------------------------------------------------- stars
def trace_star(labels, read_lo, index, grid, cfg, incoming, cover, allow=None,
               level_origin_nm=(0.0, 0.0, 0.0)):
    """Trace one star's zone voxels per body, ending at its incoming cut points.

    ``labels`` covers the star's box grown by its context (even) or pad (odd), voxel 0 at
    global ``read_lo``. ``incoming`` is an ends table of the cut points this star owns;
    ``cover`` maps body -> (points, radii) of the kept block traces near the faces.
    Returns ``(fragments {body: Skeleton}, ends handed on)``; only even stars hand on.
    """
    from scipy.spatial import cKDTree

    from .skeletonize import _label_boxes
    from .within import Linked, mask_reader

    vs = float(cfg.anisotropy[0])
    colour = star_colour(index)
    planes = star_planes(index, cfg.block_shape, grid)
    M, hyst, pad = cfg.seam_zone_vox, cfg.seam_hysteresis_vox, zone_pad(cfg)
    read_lo = np.asarray(read_lo)
    read_hi = read_lo + np.asarray(labels.shape)
    # the box itself, clipped to the read (the read was clipped to the volume)
    c = np.asarray(index) * np.asarray(cfg.block_shape)
    half = np.asarray(cfg.block_shape) // 2
    box_lo, box_hi = np.maximum(c - half, read_lo), np.minimum(c + half, read_hi)
    g = 0.0 if colour == 0 else 1.0                   # even stars cut exactly at their box
    clo, chi = box_lo - 0.5 - g, box_hi - 0.5 + g

    zone = zone_mask(read_lo, read_hi, planes, M + pad)
    masked = np.where(zone, labels, 0)
    boxes = _label_boxes(masked)
    in_bodies = {int(b) for b in incoming["body"]}
    bodies = set(boxes) | in_bodies
    if allow is not None:
        bodies &= set(allow)
    frags, handed = {}, []
    for body in sorted(bodies):
        box = boxes.get(body)
        if box is None:
            continue
        lo, hi, _ = box
        lo = np.maximum(0, lo - 1)
        hi = np.minimum(np.asarray(labels.shape), hi + 1)
        sub = masked[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] == body
        mine = np.flatnonzero(incoming["body"] == body)
        pos_nm = incoming["pos_nm"][mine]
        pos_vox = to_vox(pos_nm, cfg, level_origin_nm)
        targets = None
        if len(mine):
            bv = np.argwhere(sub)
            targets = bv[cKDTree(bv).query(pos_vox - read_lo - lo)[1]]
        got = trace_mask(sub, cfg, targets, dust=0, protect_targets=True)
        if got is None:
            continue
        v, r, e = got
        v = v + lo + read_lo                                   # global voxels
        cov = cover.get(body)
        ctree = cKDTree(cov[0]) if cov is not None and len(cov[0]) else None
        crad = np.maximum(cov[1], 1.5) if ctree is not None else None

        def inside(p, ctree=ctree, crad=crad):
            p = np.asarray(p, float).reshape(-1, 3)
            keep = np.all((p >= clo) & (p < chi), axis=1) & (face_distance(p, planes) < M + hyst + 2)
            if ctree is not None and keep.any():
                d, j = ctree.query(p[keep], distance_upper_bound=float(crad.max()) + 1e-6)
                hit = np.isfinite(d)
                hit[hit] = d[hit] < crad[j[hit]]
                keep[np.flatnonzero(keep)[hit]] = False
            return keep

        v, r, e, cuts = drop_bare(*crop_by(v, r, e, inside))
        if not len(v):
            continue
        V, R, E = list(v), list(r), [tuple(x) for x in e]
        # incoming cut points: a vertex at the exact stored position, joined to the trace
        read_body = mask_reader(labels, read_lo, body)
        exact = []
        for k in range(len(mine)):
            # the star stops about a radius short of a covered stretch, so allow two
            reach_nm = max(3 * vs, 2 * float(incoming["radius_nm"][mine[k]]))
            accept = None
            if cfg.joins_within_body:
                near = Linked(read_body, pos_vox[k], reach_nm / vs)

                def accept(q, d, near=near, reach_nm=reach_nm):
                    return d * vs <= reach_nm and near(q)
            j, d = attach(V, R, E, pos_vox[k], 0.25, accept)
            if d * vs <= reach_nm:
                exact.append((len(V), pos_nm[k]))
                V.append(pos_vox[k])
                R.append(float(incoming["radius_nm"][mine[k]]) / vs)
                E.append((j, len(V) - 1))
        v_nm = to_nm(np.asarray(V), cfg, level_origin_nm)
        for i, p in exact:
            v_nm[i] = p
        frags[body] = _skeleton(v_nm, np.asarray(R) * vs, E, body)
        if colour == 0:                                # cut points on the box hand on
            for ci in cuts:
                p = v[ci]
                lo_d, hi_d = np.abs(p - clo), np.abs(p - chi)
                if min(lo_d.min(), hi_d.min()) >= 0.01:
                    continue                           # a zone-boundary cut
                a = int(np.argmin(np.minimum(lo_d, hi_d)))
                step = np.zeros(3, np.int64)
                step[a] = -1 if lo_d[a] < hi_d[a] else 1
                handed.append((body, v_nm[ci], r[ci] * vs, np.asarray(index) + step))
    return frags, _ends_table(handed)


def read_ends(path) -> dict:
    z = np.load(path)
    return {k: z[k] for k in ("body", "pos_nm", "radius_nm", "star")}


def write_ends(path, ends: dict, cover: dict | None = None) -> None:
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cover = cover or {}
    cov_body = np.concatenate([np.full(len(p), b, np.uint64) for b, (p, _) in cover.items()]) \
        if cover else np.zeros(0, np.uint64)
    cov_vox = np.vstack([p for p, _ in cover.values()]).astype(np.float32) if cover else np.zeros((0, 3), np.float32)
    cov_r = np.concatenate([r for _, r in cover.values()]).astype(np.float32) if cover else np.zeros(0, np.float32)
    tmp = path + ".tmp.npz"
    np.savez(tmp, cover_body=cov_body, cover_vox=cov_vox, cover_r=cov_r, **ends)
    os.replace(tmp, path)


def read_cover(path) -> dict:
    z = np.load(path)
    out: dict = {}
    for b in np.unique(z["cover_body"]):
        m = z["cover_body"] == b
        out[int(b)] = (z["cover_vox"][m].astype(float), z["cover_r"][m].astype(float))
    return out


def merge_cover(into: dict, more: dict) -> dict:
    for b, (p, r) in more.items():
        into[b] = (np.vstack([into[b][0], p]), np.concatenate([into[b][1], r])) if b in into else (p, r)
    return into


def select(ends: dict, mask) -> dict:
    return {k: v[mask] for k, v in ends.items()}


def concat(tables: Sequence[dict]) -> dict:
    tables = [t for t in tables if len(t["body"])]
    if not tables:
        return _ends_table([])
    return {k: np.concatenate([t[k] for t in tables]) for k in tables[0]}
