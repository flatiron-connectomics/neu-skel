"""Whether two skeleton points are linked by the body's own voxels close to them.

Two neurites of one body can run a voxel apart. Joining skeleton pieces by distance alone
then ties a loose piece to the wrong neurite, across the background between them. These
tests let a join require that voxels near it link its two ends
(``SkeletonConfig.joins_within_body``).

Points are in voxels, a voxel's centre at its index.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

#: Voxels around a join within which its ends must be linked.
PAD = 14
#: Longest side, in voxels, of the box searched for the whole of a loose piece.
MAX_PIECE_BOX = 384

_NEIGHBOURS = np.ones((3, 3, 3), bool)


def _pieces(mask):
    from scipy.ndimage import label
    return label(mask, structure=_NEIGHBOURS)[0]


def _piece_at(pieces, p):
    """The piece holding the body voxel nearest ``p`` (0 if there is none within 3 voxels)."""
    lo = np.maximum(0, np.floor(p).astype(int) - 3)
    near = pieces[tuple(slice(int(a), int(a) + 8) for a in lo)]
    at = np.argwhere(near)
    if not len(at):
        return 0
    d = np.linalg.norm(at + lo - p, axis=1)
    k = int(np.argmin(d))
    return int(near[tuple(at[k])]) if d[k] <= 3 else 0


class Linked:
    """``Linked(read, p, reach)(q)``: do body voxels within ``reach + PAD`` of ``p`` link
    ``p`` and ``q``? ``read(lo, hi)`` returns the body's mask in that box, background
    outside the volume."""

    def __init__(self, read, p, reach):
        r = int(np.ceil(reach)) + PAD
        self.lo = np.round(p).astype(int) - r
        self.pieces = _pieces(read(self.lo, self.lo + 2 * r + 1))
        self.own = _piece_at(self.pieces, np.asarray(p) - self.lo)

    def __call__(self, q) -> bool:
        return self.own > 0 and _piece_at(self.pieces, np.asarray(q) - self.lo) == self.own


def separate_piece(read, piece):
    """The voxel piece of the body holding the skeleton piece ``piece`` (its vertices), as
    ``(lowest voxel, mask)``, if it ends near it. None if it is too large to search or
    leaves the box: it may then be linked to the rest elsewhere."""
    lo = np.floor(piece.min(axis=0)).astype(int) - PAD
    hi = np.ceil(piece.max(axis=0)).astype(int) + PAD + 1
    if (hi - lo).max() > MAX_PIECE_BOX:
        return None
    pieces = _pieces(read(lo, hi))
    own = _piece_at(pieces, piece[0] - lo)
    at = np.argwhere(pieces == own) if own else np.zeros((0, 3), int)
    if not len(at) or (at.min(axis=0) == 0).any() or (at.max(axis=0) == np.array(pieces.shape) - 1).any():
        return None
    a, b = at.min(axis=0), at.max(axis=0) + 1
    return lo + a, pieces[tuple(slice(*t) for t in zip(a, b))] == own


def mask_reader(labels, origin, body):
    """``read`` for an array already in memory whose voxel 0 is ``origin``."""
    origin = np.asarray(origin)

    def read(lo, hi):
        lo, hi = np.asarray(lo) - origin, np.asarray(hi) - origin
        out = np.zeros(hi - lo, bool)
        a, b = np.maximum(lo, 0), np.minimum(hi, labels.shape)
        if (b > a).all():
            out[tuple(slice(*s) for s in zip(a - lo, b - lo))] = \
                labels[tuple(slice(*s) for s in zip(a, b))] == body
        return out
    return read


def volume_reader(backend, body, cached=128):
    """``read`` for a stored volume, fetching and keeping whole chunks."""
    shape, chunk = np.asarray(backend.shape), np.asarray(backend.chunks)

    @lru_cache(maxsize=cached)
    def block(index):
        a = np.asarray(index) * chunk
        b = np.minimum(a + chunk, shape)
        return backend.read_region(tuple(slice(int(s), int(e)) for s, e in zip(a, b))) == body

    def read(lo, hi):
        lo, hi = np.asarray(lo), np.asarray(hi)
        out = np.zeros(hi - lo, bool)
        a, b = np.maximum(lo, 0), np.minimum(hi, shape)
        if (b <= a).any():
            return out
        first, last = a // chunk, (b - 1) // chunk
        for i in np.ndindex(*(last - first + 1)):
            index = first + i
            s = np.maximum(a, index * chunk)
            e = np.minimum(b, (index + 1) * chunk)
            got = block(tuple(int(x) for x in index))
            out[tuple(slice(*t) for t in zip(s - lo, e - lo))] = \
                got[tuple(slice(*t) for t in zip(s - index * chunk, e - index * chunk))]
        return out
    return read


def fusion_test(read, to_vox):
    """The ``accept(a, b, piece)`` test of ``post.join_close_components``, for points in nm:
    voxels near ``a`` link it to ``b``, or ``piece``, the smaller of the two skeleton pieces
    and the one ``a`` is on, is a separate piece of the body that does not hold ``b``."""
    @lru_cache(maxsize=1024)
    def near(p, reach):
        return Linked(read, np.array(p), reach)

    separate = {}

    def accept(a, b, piece):
        p, q = to_vox(np.stack([a, b]))
        reach = 8                       # powers of two, so nearby pairs share a box
        while reach < np.linalg.norm(p - q):
            reach *= 2
        if near(tuple(p), reach)(q):
            return True
        key = (tuple(piece[0]), len(piece))
        if key not in separate:
            separate[key] = separate_piece(read, to_vox(piece))
        if separate[key] is None:
            return False
        lo, mask = separate[key]
        i = np.round(q).astype(int) - lo
        return not ((i >= 0).all() and (i < mask.shape).all() and mask[tuple(i)])
    return accept
