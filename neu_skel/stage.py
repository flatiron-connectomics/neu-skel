"""The skeleton stage: block-first, two-stage skeletonization orchestrated with blockrun.

    stage 1 "skel-chunk" : block_map over non-empty blocks -> per-(body,block) fragments
    "skel-star0/1"       : seams="retrace" only: the even, then the odd stars re-trace
                           the zone around the block faces -> per-(body,star) fragments
    stage 2 "skel-fuse"  : block_map over bodies (from fragments) -> precomputed skeletons

Deliberately the same shape as ``neu_morpho.ops.meshify``: a manifest with two groups
("skel-chunk" keyed by block index, "skel-fuse" keyed by body id), the same
occupancy prefilter and fragment-store pattern, resume by skipping done keys, and
running only stage 2 reuses fragments already on disk. It defaults to its **own**
manifest file, separate from meshing's — the groups would keep resume correct in
a shared one, but ``resume=False`` truncates the file, which would silently throw
away the other pipeline's progress.

The scale is the caller's choice, expressed as ``SkeletonConfig.anisotropy`` —
the skeleton scale's voxel size in nm. Vertices are physical nm throughout, so
they share one model space with the meshes and the ``info`` transform is identity
(see ``neu_morpho.coords``).

:func:`run_stage` is the ``skel`` stage of a :mod:`neu_morpho.pipeline` run.
"""

from __future__ import annotations

import functools
import json
import logging
from typing import Any, Sequence

import numpy as np

from blockrun import Manifest, block_map, iter_blocks
from neu_morpho import fragments as _frag
from neu_morpho import roi as _roi
from neu_morpho.allowlist import load_allowlist
from neu_morpho.config import OutputConfig
from neu_morpho.occupancy import occupied_blocks
from neu_morpho.ops.manifest import (FAILED, FailureBreaker, check_grid,
                                     check_manifest_matches_output, check_selection,
                                     grid_record, group_counts, guarded, is_complete,
                                     write_failures)
from neu_morpho.precomputed import write_body_skeleton, write_skeleton_info

from . import seams as _seams
from .config import SkeletonConfig
from .skeletonize import fuse_body, fusion_stats_summary, skeletonize_block, split_halo

logger = logging.getLogger(__name__)

#: seams="plane": voxels of each neighbouring block read with a block, the plane beyond
#: each face, from which both blocks derive the same seam point (``seam_targets``).
SEAM_HALO = 1


def _ends_path(seams_dir: str, kind: str, index) -> str:
    import os
    return os.path.join(seams_dir, f"{kind}_{index[0]}_{index[1]}_{index[2]}.npz")


def _write_star_fragment(chunked_dir: str, body_id: int, index, skel, fmt: str) -> None:
    """A star's fragment beside the body's block fragments, named ``s<z>_<y>_<x>``, so
    stage 2 reads both."""
    import os
    path = os.path.join(_frag.body_dir(chunked_dir, body_id), f"s{index[0]}_{index[1]}_{index[2]}.{fmt}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(skel.to_precomputed())
    os.replace(tmp, path)


# --------------------------------------------------------------------------- #
# Picklable workers
# --------------------------------------------------------------------------- #
def _chunk_block(block, *, seg_spec: dict, chunked_dir: str, cfg: SkeletonConfig,
                 allow: set[int] | None,
                 level_origin_nm: Sequence[float] = (0.0, 0.0, 0.0)) -> tuple:
    """Trace one block, read with a one-voxel halo of its neighbours, into fragments.
    The read retries transient store errors; one that persists still fails the stage."""
    from neu_morpho.halo import halo_region
    from neu_vol.backends.base import open_backend
    from neu_vol.retry import with_retry

    backend = with_retry(lambda: open_backend(seg_spec), label="skel open source")
    read, halo_lo, halo_hi = halo_region(block.region, backend.shape, SEAM_HALO)
    seg_halo = with_retry(lambda: backend.read_region(read),
                          label=f"skel block {block.index}")  # block + halo, skeleton scale
    seg, neighbours = split_halo(seg_halo, halo_lo, halo_hi)
    origin_vox = tuple(s.start for s in block.region)
    skels = skeletonize_block(seg, origin_vox, cfg, allow, level_origin_nm=level_origin_nm,
                              neighbours=neighbours)
    for body_id, skel in skels.items():
        _frag.write_skel_fragment(chunked_dir, body_id, block.index, skel, cfg.fragment_format)
    return (block.index, "written" if skels else "empty")


def _chunk_block_retrace(block, *, seg_spec: dict, chunked_dir: str, seams_dir: str,
                         cfg: SkeletonConfig, allow: set[int] | None, grid,
                         level_origin_nm: Sequence[float] = (0.0, 0.0, 0.0)) -> tuple:
    """seams="retrace": trace one block on block + ``seam_halo_vox``, cut back short of its
    faces; write the fragments and the block's cut points (``neu_skel.seams``)."""
    from neu_morpho.halo import halo_region
    from neu_vol.backends.base import open_backend
    from neu_vol.retry import with_retry

    backend = with_retry(lambda: open_backend(seg_spec), label="skel open source")
    read, _, _ = halo_region(block.region, backend.shape, cfg.seam_halo_vox)
    labels = with_retry(lambda: backend.read_region(read), label=f"skel block {block.index}")
    read_lo = np.array([r.start for r in read])
    lo = np.array([s.start for s in block.region])
    hi = np.array([s.stop for s in block.region])
    inner = labels[tuple(slice(int(a), int(b)) for a, b in zip(lo - read_lo, hi - read_lo))]
    present = np.unique(inner)
    present = present[present != 0]
    if allow is not None:
        present = present[np.isin(present, np.array(sorted(allow), dtype=present.dtype))]
    frags, ends, cover = _seams.trace_block(labels, read_lo, lo, hi, block.index, grid, cfg,
                                                 [int(b) for b in present], level_origin_nm)
    for body_id, skel in frags.items():
        _frag.write_skel_fragment(chunked_dir, body_id, block.index, skel, cfg.fragment_format)
    _seams.write_ends(_ends_path(seams_dir, "b", block.index), ends, cover)
    return (block.index, "written" if frags else "empty")


def _trace_one_star(index, *, seg_spec: dict, chunked_dir: str, seams_dir: str,
                    cfg: SkeletonConfig, allow: set[int] | None, grid,
                    level_origin_nm: Sequence[float] = (0.0, 0.0, 0.0)) -> tuple:
    """Re-trace one star's zone, ending at the cut points it owns: the blocks' around it,
    and for an odd star its even neighbours'."""
    import os

    from neu_vol.backends.base import open_backend
    from neu_vol.retry import with_retry

    index = tuple(int(i) for i in index)
    backend = with_retry(lambda: open_backend(seg_spec), label="skel open source")
    shape = np.asarray(backend.shape)
    colour = _seams.star_colour(index)
    box_lo, box_hi = _seams.star_box(index, cfg.block_shape, shape)
    grow = cfg.seam_star_context_vox if colour == 0 else _seams.zone_pad(cfg)
    rlo, rhi = np.maximum(box_lo - grow, 0), np.minimum(box_hi + grow, shape)
    tables, cover = [], {}
    for b in _seams.star_blocks(index, grid):
        path = _ends_path(seams_dir, "b", b)
        if not os.path.exists(path):
            continue                                  # an unoccupied block: nothing there
        t = _seams.read_ends(path)
        tables.append(_seams.select(t, np.all(t["star"] == index, axis=1)))
        _seams.merge_cover(cover, _seams.read_cover(path))
    if colour == 1:
        for a in range(3):
            for step in (-1, 1):
                n = list(index)
                n[a] += step
                path = _ends_path(seams_dir, "s", n)
                if os.path.exists(path):
                    t = _seams.read_ends(path)
                    tables.append(_seams.select(t, np.all(t["star"] == index, axis=1)))
    labels = with_retry(lambda: backend.read_region(tuple(slice(int(a), int(b)) for a, b in zip(rlo, rhi))),
                        label=f"skel star {index}")
    frags, handed = _seams.trace_star(labels, rlo, index, grid, cfg, _seams.concat(tables), cover,
                                      allow, level_origin_nm)
    for body_id, skel in frags.items():
        _write_star_fragment(chunked_dir, body_id, index, skel, cfg.fragment_format)
    if colour == 0:
        _seams.write_ends(_ends_path(seams_dir, "s", index), handed)
    return (index, "written" if frags else "empty")


def _fuse_one_body(body_id: int, *, chunked_dir: str, out_dir: str, cfg: SkeletonConfig,
                   seg_spec: dict | None = None,
                   level_origin_nm: Sequence[float] = (0.0, 0.0, 0.0)) -> tuple:
    """Returns ``(body_id, status, metrics, info)`` — the driver splits these out.

    ``empty`` means the body had no fragments; ``dust`` means postprocess consumed
    it (its whole skeleton was shorter than ``postprocess_dust_nm``). They are
    distinct statuses because the second is a thresholding decision that silently
    deletes small bodies, and you should be able to see how often it fires.
    Exceptions become ``failed`` via ``neu_morpho.ops.manifest.guarded``.
    """
    frags = _frag.read_body_skel_fragments(chunked_dir, body_id, cfg.fragment_format)
    if not frags:
        return (body_id, "empty", None, {})
    stats: dict = {"body_id": int(body_id)}
    accept = None
    if cfg.joins_within_body:
        from neu_vol.backends.base import open_backend

        from .within import fusion_test, volume_reader
        accept = fusion_test(volume_reader(open_backend(seg_spec), body_id),
                             functools.partial(_seams.to_vox, cfg=cfg, level_origin_nm=level_origin_nm))
    skel = fuse_body(frags, cfg, body_id=body_id, stats=stats, accept=accept)
    if skel is None:
        return (body_id, "dust", None, stats)
    write_body_skeleton(out_dir, body_id, skel)
    return (body_id, "written", _db_columns(skel), stats)


def _db_columns(skel) -> dict:
    """The metrics-DB columns for a fused skeleton, by neu-morpho's own definition."""
    from neu_lib import Skeleton
    from neu_morpho.measure import skeleton_columns

    radius = getattr(skel, "radius", None)
    cols = skeleton_columns(Skeleton(
        vertices_zyx_nm=np.asarray(skel.vertices, dtype=float),
        edges=np.asarray(skel.edges).reshape(-1, 2),
        radii_nm=None if radius is None or not len(radius) else radius))
    if not np.isfinite(cols["max_radius_nm"]):
        cols["max_radius_nm"] = None
    return cols


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def skeletonize_segments(
    seg_spec: dict,
    out: OutputConfig,
    cfg: SkeletonConfig | None = None,
    *,
    allowlist: Any = None,
    occupancy_spec: dict | None = None,
    occupancy_voxel_size: Sequence[float] | None = None,
    occupancy_dilate: int = 1,
    roi: Sequence[int] | str | None = None,
    db_path: str | None = None,
    fusion_stats_path: str | None = None,
    max_consecutive_failures: int = 10,
    stages: Sequence[str] = ("skel-chunk", "skel-star", "skel-fuse"),
    client: Any | None = None,
    npartitions: int | None = None,
    resume: bool = True,
    level_origin_nm: Sequence[float] = (0.0, 0.0, 0.0),
) -> dict:
    """Skeletonize a segmentation body-by-body via block-first chunking + fusion.

    ``seg_spec`` must be opened at the skeleton scale, whose voxel size (nm) is
    ``cfg.anisotropy`` and whose index 0 lies at ``level_origin_nm`` (zyx, its
    ``Frame``). With ``db_path``, each fused body's metrics (cable length,
    branch/tip counts, max radius) are written to the metrics DB by the driver,
    which is its sole writer.

    ``roi`` (``"z0,y0,x0,z1,y1,x1"`` or a 6-sequence, in skeleton-scale voxels)
    restricts stage 1 to the blocks intersecting it, on the same global grid — so
    a trial run is a prefix of the full run, not a separate one. Note that a body
    straddling the ROI edge is skeletonized only from the blocks inside it, so its
    skeleton is truncated until the neighbouring blocks are run.

    The returned ``fusion_stats`` totals what stage 2 threw away (dust components,
    ticks) and what it inferred (join edges) — the numbers to look at when
    choosing ``postprocess_dust_nm`` / ``postprocess_tick_nm``. Pass
    ``fusion_stats_path`` to also dump the per-body rows as JSONL.

    Stage-2 failures are isolated per body (stage 1 is not — see
    ``neu_morpho.ops.manifest``). ``max_consecutive_failures`` stops the stage when the
    failures stop looking incidental; 0 disables it. A systemic error
    (``MemoryError``, a full disk, a broken import) aborts immediately regardless.
    """
    from neu_vol.backends.base import open_backend

    cfg = cfg or SkeletonConfig()
    allow = load_allowlist(allowlist)

    shape = open_backend(seg_spec).shape                     # (z, y, x) at skeleton scale
    grid_shape = tuple(-(-shape[a] // cfg.block_shape[a]) for a in range(3))
    # Tile the FULL grid, then filter — block indices and regions stay identical
    # to a full run, so an ROI run's fragments and manifest carry over (roi.py).
    roi = _roi.clip_to_shape(_roi.parse_roi(roi), shape)
    blocks = _roi.filter_blocks(iter_blocks(shape, cfg.block_shape), roi)

    if occupancy_spec is not None:
        if occupancy_voxel_size is None:
            raise ValueError("occupancy_voxel_size is required with occupancy_spec")
        occ_be = open_backend(occupancy_spec)
        occ_arr = occ_be.read_region(tuple(slice(0, s) for s in occ_be.shape))
        # `mesh_voxel_size` is occupancy.py's name for "the target block grid's
        # voxel size" — here that grid is the skeleton scale.
        occupied = occupied_blocks(occ_arr, occ_voxel_size=occupancy_voxel_size,
                                   mesh_voxel_size=cfg.anisotropy,
                                   block_shape=cfg.block_shape, grid_shape=grid_shape,
                                   allowlist=None, dilate=occupancy_dilate)
        blocks = [b for b in blocks if b.index in occupied]

    out.check_work_dir_is_local()
    out_dir = out.skeleton_out()             # inside the volume; may be s3://
    # Fragments and manifest in the POSIX work dir (see meshify) — they no longer
    # share dst's fate, so the driver's resume guard covers the stale case.
    chunked_dir = out.skel_chunked_dir or out.work("skel_chunked")
    seams_dir = out.work("skel_seams")
    progress = out.progress_path or out.work("progress.skel.jsonl")
    retrace = cfg.seams == "retrace"
    if retrace:
        _seams.check_config(cfg)
    elif cfg.seams != "plane":
        raise ValueError(f"seams must be 'retrace' or 'plane', got {cfg.seams!r}")

    manifest = Manifest(progress)
    manifest.load() if resume else manifest.reset()
    # Must precede write_skeleton_info, which would recreate the very 'info' the
    # check probes for and so mask a destination that was cleared.
    check_manifest_matches_output(manifest, out_dir, stage="skel",
                                  progress_path=progress, resume=resume)
    chunk_todo = ([b for b in blocks
                   if not (resume and is_complete(manifest, "skel-chunk", b.index))]
                  if "skel-chunk" in stages else [])
    seam_settings = ({"seams": "retrace", "seam_halo_vox": cfg.seam_halo_vox,
                      "seam_zone_vox": cfg.seam_zone_vox,
                      "seam_star_context_vox": cfg.seam_star_context_vox,
                      "seam_hysteresis_vox": cfg.seam_hysteresis_vox,
                      "joins_within_body": cfg.joins_within_body} if retrace
                     else {"seams": "plane" if cfg.fix_borders else "none"})
    check_grid(manifest, "skel-chunk",
               grid_record(cfg.block_shape, cfg.anisotropy, tracer=str(cfg.tracer), **seam_settings),
               stage="skel", progress_path=progress, record=bool(chunk_todo))
    if chunk_todo and not any(is_complete(manifest, "skel-chunk", b.index) for b in blocks):
        _clear_fragment_store(chunked_dir, seams_dir)
    check_selection(manifest, "skel-chunk", allow, stage="skel", progress_path=progress,
                    record=bool(chunk_todo))

    write_skeleton_info(out_dir)             # identity transform (vertices are nm)

    db = None
    if db_path is not None:
        from neu_morpho.metrics_db import MetricsDB
        db = MetricsDB(db_path)
    fused = 0
    fusion_stats: list[dict] = []       # per-body accounting of what fusion changed
    failures: list[dict] = []           # isolated stage-2 failures
    failures_path = None
    breaker = FailureBreaker(max_consecutive_failures)
    try:
        if "skel-chunk" in stages:
            # Stage 1 is deliberately NOT fault-isolated: see neu_morpho.ops.manifest.
            todo = chunk_todo
            origin = tuple(map(float, level_origin_nm))
            if retrace:
                worker = functools.partial(_chunk_block_retrace, seg_spec=seg_spec,
                                           chunked_dir=chunked_dir, seams_dir=seams_dir, cfg=cfg,
                                           allow=allow, grid=grid_shape, level_origin_nm=origin)
            else:
                worker = functools.partial(_chunk_block, seg_spec=seg_spec,
                                           chunked_dir=chunked_dir, cfg=cfg, allow=allow,
                                           level_origin_nm=origin)
            block_map(todo, worker, client=client, npartitions=npartitions,
                      on_result=lambda r: manifest.record("skel-chunk", r))

        if retrace and "skel-star" in stages:
            roi_blocks = [b.index for b in _roi.filter_blocks(iter_blocks(shape, cfg.block_shape), roi)]
            stars = _seams.plan_stars([b.index for b in blocks], roi_blocks, grid_shape,
                                        cfg.block_shape, shape)
            for colour in (0, 1):
                group = f"skel-star{colour}"
                mine = [st for st in stars if _seams.star_colour(st) == colour]
                manifest.record_meta(group, total=len(mine))     # for `neu-morpho progress`
                todo = [st for st in mine if not (resume and is_complete(manifest, group, st))]
                worker = functools.partial(_trace_one_star, seg_spec=seg_spec,
                                           chunked_dir=chunked_dir, seams_dir=seams_dir, cfg=cfg,
                                           allow=allow, grid=grid_shape,
                                           level_origin_nm=tuple(map(float, level_origin_nm)))
                block_map(todo, worker, client=client, npartitions=npartitions,
                          on_result=lambda r, g=group: manifest.record(g, r))

        if "skel-fuse" in stages:
            bodies = _frag.list_bodies(chunked_dir)
            if allow is not None:
                bodies = [b for b in bodies if b in allow]
            manifest.record_meta("skel-fuse", total=len(bodies))
            todo = [b for b in bodies if not (resume and is_complete(manifest, "skel-fuse", b))]
            fused = len(todo)
            worker = functools.partial(
                guarded, functools.partial(_fuse_one_body, chunked_dir=chunked_dir,
                                           out_dir=out_dir, cfg=cfg, seg_spec=seg_spec,
                                           level_origin_nm=tuple(map(float, level_origin_nm))))

            def on_result(batch):             # runs in the driver (sole DB/manifest writer)
                rows = []
                for body_id, status, metrics, info in batch:
                    if status == FAILED:
                        logger.warning("skel-fuse failed for body %s: %s",
                                       body_id, (info or {}).get("error"))
                        failures.append({"body_id": int(body_id), **(info or {})})
                        breaker.failure(body_id, info)
                        continue
                    breaker.success()
                    if metrics:
                        rows.append((body_id, metrics))
                    if info:
                        fusion_stats.append(info)
                # One transaction for the whole batch: per-body commits made the
                # driver a serial fsync bottleneck while workers idled.
                if db is not None and rows:
                    db.update_bodies(rows)
                # Mark done only AFTER the metrics are durable — the manifest is
                # the "this body is finished" record, so it goes last. And record
                # before the breaker can abort, or the batch's work is forgotten.
                manifest.record("skel-fuse", [(b, s) for b, s, _, _ in batch])
                breaker.check()               # raises StageAborted if a trigger fired

            block_map(todo, worker, client=client, npartitions=npartitions, on_result=on_result)
    finally:
        # In `finally` so an abort (breaker, or a stage-1 crash) still leaves the
        # diagnostics behind — they are most useful precisely when it aborts.
        manifest.close()
        if db is not None:
            db.close()
        if fusion_stats_path and fusion_stats:
            with open(fusion_stats_path, "w") as f:
                for s in fusion_stats:
                    f.write(json.dumps(s) + "\n")
        failures_path = write_failures(out.work("failures.skel.jsonl"), failures)
        if failures:
            logger.warning("skel-fuse: %d bodies failed and were skipped -> %s "
                           "(re-run to retry them)", len(failures), failures_path)

    out_summary = {"out_dir": out_dir, "chunked_dir": chunked_dir, "num_blocks": len(blocks),
            "num_bodies_fused": fused,
            "status_counts": group_counts(manifest, "skel-fuse"),
            "chunk_counts": group_counts(manifest, "skel-chunk"),
            "failed_bodies": [f["body_id"] for f in failures],
            "failures_path": failures_path,
            "fusion_stats": fusion_stats_summary(fusion_stats),
            "fusion_stats_path": fusion_stats_path if fusion_stats else None,
            "progress_path": progress}
    if retrace:
        out_summary["star_counts"] = {g: group_counts(manifest, g) for g in ("skel-star0", "skel-star1")}
    return out_summary


def _clear_fragment_store(*dirs: str) -> None:
    """A fresh stage 1 (nothing done in the manifest) starts from empty stores: fragments
    left by an earlier run on another grid or seam rule would otherwise be fused in.
    The stores are this stage's scratch."""
    import os
    import shutil

    for d in dirs:
        if os.path.isdir(d) and os.listdir(d):
            logger.warning("skel-chunk: fresh start, clearing the old store %s", d)
            shutil.rmtree(d)


def run_stage(plan, client, allowlist, *, tracer: str | None = None,
              neutu_cost: str | None = None, **settings) -> dict:
    """The ``skel`` stage of a :mod:`neu_morpho.pipeline` plan; a pipeline stage runner.

    Reads the plan's ``skel`` scale, ROI, block shape, occupancy filter and metrics DB;
    ``tracer`` / ``neutu_cost`` default to :class:`SkeletonConfig`'s, and ``settings`` set
    any other of its fields (the CLI passes ``seams`` and ``seam_*``); ``None`` keeps the
    default.
    """
    from neu_vol import scale_spec

    s = plan.scales["skel"]
    defaults = SkeletonConfig()
    cfg = SkeletonConfig(skeleton_scale=s.index, block_shape=plan.block,
                         anisotropy=s.voxel_size, tracer=tracer or defaults.tracer,
                         neutu_cost=neutu_cost or defaults.neutu_cost,
                         **{k: v for k, v in settings.items() if v is not None})
    return skeletonize_segments(
        scale_spec(plan.src, s.index), OutputConfig(dst=plan.dst, work_dir=plan.work_dir),
        cfg, allowlist=allowlist, roi=plan.rois["skel"],
        occupancy_spec=plan.occupancy_spec, occupancy_voxel_size=plan.occupancy_voxel_size,
        occupancy_dilate=plan.occupancy_dilate, db_path=plan.db_path,
        fusion_stats_path=f"{plan.work_dir}/fusion_stats.jsonl",
        max_consecutive_failures=plan.max_consecutive_failures, client=client,
        resume=plan.resume, level_origin_nm=s.frame.origin_nm)
