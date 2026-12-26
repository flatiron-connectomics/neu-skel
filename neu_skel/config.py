"""Configuration for block-first skeletonization."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SkeletonConfig:
    """kimimaro params for **block-first** skeletonization (mirrors meshing).

    Stage 1 skeletonizes each block's labels with ``fix_borders=True``: the block is
    read with a one-voxel halo, and where a body crosses a face both blocks derive the
    same seam point from the face slice and the neighbour's plane, so their fragments
    end at one shared vertex on the face plane (``skeletonize.seam_targets``); stage 2
    welds a body's fragments by merging it, with ``join_close_components`` +
    ``postprocess`` behind that as fallbacks.

    Block-first is what makes this memory-safe: the OOM risk in per-body cropping
    is the bounding-box **extent**, not the voxel count — a sparse arbor has a
    huge bbox but few voxels, so its dense crop array blows up. One block is a
    fixed, bounded array.
    """

    # Which tracer stage 1 uses. "neutu" is neu_skel.neutu_trace, which
    # reproduces NeuTu's skeletons (tips 1.01x, cable 1.04-1.05x, identical branch
    # topology, sub-voxel centreline agreement, exact inscribed radii) at ~2.6x
    # fewer vertices; "kimimaro" is what shipped before and remains available.
    # See docs/skeletonization.md.
    #
    # It is the default because NeuTu's node placement and radii were the point of
    # the exercise, and it drops less cable to postprocessing on real data (0.033 vs
    # 0.091 dropped_cable_fraction over a 30-block ROI, 6,079 bodies). Two costs
    # come with it, both deliberate:
    #   - ~1.7x the per-block time (kimimaro's C++ inner loop vs this one's numpy).
    #   - It REQUIRES ISOTROPIC voxels and raises otherwise, because its cost
    #     1/(1+r^2) is not scale-invariant (see neutu_trace's UNIT TRAP). sample3
    #     is isotropic at every scale; an anisotropic pyramid must pass
    #     tracer="kimimaro" explicitly. It fails loudly, not silently.
    tracer: str = "neutu"

    # --- "neutu" tracer only, in VOXELS -------------------------------------
    # neutu_trace works in voxels on purpose: its cost 1/(1+r^2) is not
    # scale-invariant, so a DBF in nm silently changes the skeleton (see that
    # module's UNIT TRAP). These are NeuTu's own values; `scale`/`const` below are
    # kimimaro's and are in nm, so the two sets are deliberately separate rather
    # than one being converted into the other.
    neutu_scale: float = 1.0
    neutu_const_vox: float = 2.0
    neutu_min_length_vox: float = 10.0
    neutu_simplify: bool = True        # region_sample + optimal_downsample

    # How the path cost is applied. "voxel" uses dijkstra3d's per-voxel field, whose
    # effective edge cost is d*f(destination); "edge" builds the graph explicitly and
    # applies NeuTu's symmetric d*[f(u)+f(v)] via scipy. The two agree only for
    # uniform step lengths, and inside real bulbs the per-voxel routes cost ~10% more
    # under NeuTu's own cost (0 of 16 paths matched). Over the 12-body benchmark
    # "edge" is closer to NeuTu on every axis -- cable 1.00x vs 1.07x, centreline 0.66
    # vs 0.83 voxels.
    #
    # It defaults to "edge" because that is NeuTu's actual cost and reproducing NeuTu
    # is the goal. The cost of it was measured IN BLOCK MODE on a real dense 256^3
    # block (1,170 allowlisted labels), not whole-body: peak RSS 1.62 vs 1.57 GB and
    # 224.9 vs 214.4 s -- 3% memory, 5% time, same 1,150 bodies. (An earlier note here
    # claimed "roughly doubled memory" from a whole-body figure that was both
    # inapplicable and self-contradictory; the block numbers supersede it.)
    neutu_cost: str = "edge"

    # Cap for the one thing "edge" scales with: it builds an explicit graph per
    # connected component, ~630 B/voxel. Exceeding this raises rather than OOMs,
    # because an OOM on a dask worker reads as an infrastructure failure rather than
    # a sizing one. It cannot fire at the 256^3 block above -- one component filling
    # the entire block is ~11.7 GB, and the largest measured in real data was 112k
    # voxels (0.08 GB). It exists for larger block_shape values.
    neutu_edge_max_gb: float = 16.0

    anisotropy: tuple[float, float, float] = (8.0, 8.0, 8.0)   # (z, y, x) nm at skeleton_scale
    skeleton_scale: int = 2
    block_shape: tuple[int, int, int] = (256, 256, 256)        # block size at skeleton_scale
    scale: float = 1.5
    const: float = 150.0
    pdrf_scale: float = 100000.0
    pdrf_exponent: int = 4
    dust_threshold: int = 50                  # kimimaro per-block dust, in VOXELS
    fix_borders: bool = True                  # seams="plane": fragments end at shared seam vertices

    # -- block seams (neu_skel.seams). All in VOXELS at the skeleton scale. ---------
    # "retrace": blocks traced with a halo and cut back short of their faces; the zone
    # around the faces re-traced by "stars" (one per block corner, two passes) ending at
    # the cut points. "plane": the older rule, one shared vertex per crossing on the face
    # plane, which zigzags and leaves stubs where a neurite runs along a face.
    # Cost of "retrace" vs "plane" on the same block grid: stage 1 reads and traces
    # (block + 2*halo)^3 instead of block^3, and the two star passes add about half a
    # stage 1 again. Measured: ~3.8x the skeleton time at 512^3 blocks.
    seams: str = "retrace"
    # Context each block is traced with. Larger: cleaner cut points, more voxels per
    # block (512^3 blocks: 48 -> 1.7x the voxels, 96 -> 2.3x). 48 was as good as 96.
    seam_halo_vox: int = 48
    # Half-width of the re-traced zone. It must keep a block's cut points out of the
    # face's influence; 24 (384 nm at 16 nm) removed the artefacts. Must stay well under
    # half a block (checked).
    seam_zone_vox: int = 24
    # Context an even star sees past its box, where it hands cut points to odd stars.
    # 48 beat 24 slightly; it grows each even star's read by that much on every side.
    seam_star_context_vox: int = 48
    # A piece of block trace that never gets this much deeper than the zone boundary
    # is left to the star (a neurite skimming the boundary otherwise gets two parallel
    # strands). 8 took windings from 11 to 1 on 50 crops; 0 disables. Each star then
    # traces hysteresis + 8 voxels past its zone instead of 6.
    seam_hysteresis_vox: int = 8
    bbox_margin_vox: int = 2                  # pad the DB bbox when cropping a body

    # -- stage 2 fusion. Thresholds are in **nm** (vertices are physical nm). --
    # join_radius_nm bounds the explicit seam-welding join. With fix_borders the
    # fragments already share their seam vertex and this join is a fallback (a seam
    # the tracer could not reach), kept at seam scale. Do NOT raise it to bridge
    # segmentation splits: the join is a straight
    # edge between the nearest vertex pair, so a wide radius invents cable that
    # never existed (measured: a 400 nm split doubled cable_length, 416 -> 858).
    #   None            -> auto, 2 x the largest voxel dimension (seam scale)
    #   0               -> skip the explicit join; rely on postprocess's own
    #                      radius-restricted join (joins only where the two
    #                      pieces' cross-sections nearly touch)
    #   float("inf")    -> join every component into one tree, at any distance
    join_radius_nm: float | None = None
    # Join two points only where the body's own voxels link them close by (neu_skel.within),
    # for seams="retrace"'s cut points and both fusion joins; a piece of the body that is
    # separate from the rest may still be joined. For a segmentation with a body's touching
    # neurites cut apart, where the nearest piece can be the neurite across the cut. Costs
    # small reads of the segmentation in stage 2.
    joins_within_body: bool = False
    # postprocess: dust removal, loop breaking, a radius-restricted join, then
    # tick removal. dust_threshold is applied to each COMPONENT of this one body,
    # so a body whose entire skeleton is shorter than it is deleted outright
    # (kimimaro's 1500 nm default does this to genuinely small bodies) — the op
    # reports those as "dust" rather than silently dropping them.
    postprocess_dust_nm: float = 500.0       # drop disconnected components shorter than this
    postprocess_tick_nm: float = 500.0       # drop short spurious side branches

    fragment_format: str = "skel"             # per-fragment on-disk extension
