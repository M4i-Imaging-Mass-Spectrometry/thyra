# thyra/alignment/teaching_points.py
"""Teaching point alignment for FlexImaging optical-MSI registration.

This module handles the alignment between optical images and MSI data
using teaching point calibration data from FlexImaging .mis files.

Coordinate Systems:
- Image pixels: (x, y) in the optical reference image (origin at top-left)
- Stage coordinates (teaching): From teaching point calibration
- Stage coordinates (poslog): From acquisition position log
- MSI raster: (x, y) grid positions in the MSI dataset (0-based)

Key Challenge:
FlexImaging uses different coordinate frames for teaching (image calibration)
and acquisition (stage movement). These frames may have large offsets that
cannot be reliably computed without additional reference data.

The module provides:
1. Reliable image <-> teaching stage transformation from teaching points
2. Estimated MSI <-> image transformation (may need manual verification)
3. Methods to manually specify alignment offsets if automatic alignment fails
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray

from .affine import AffineTransform

logger = logging.getLogger(__name__)


@dataclass
class TeachingPoint:
    """A single teaching point correspondence.

    Attributes:
        image_x: X coordinate in image pixels
        image_y: Y coordinate in image pixels
        stage_x: X coordinate in stage units (micrometers)
        stage_y: Y coordinate in stage units (micrometers)
    """

    image_x: float
    image_y: float
    stage_x: float
    stage_y: float

    @classmethod
    def from_dict(cls, data: Mapping[str, Sequence[float]]) -> "TeachingPoint":
        """Create from parsed dictionary format.

        Args:
            data: Dictionary with 'image' and 'stage' tuples

        Returns:
            TeachingPoint instance
        """
        img = data["image"]
        stage = data["stage"]
        return cls(
            image_x=img[0],
            image_y=img[1],
            stage_x=stage[0],
            stage_y=stage[1],
        )


@dataclass
class RasterPosition:
    """A position from the poslog with raster and physical coordinates.

    Attributes:
        raster_x: Raster grid X coordinate
        raster_y: Raster grid Y coordinate
        phys_x: Physical stage X coordinate (micrometers)
        phys_y: Physical stage Y coordinate (micrometers)
    """

    raster_x: int
    raster_y: int
    phys_x: float
    phys_y: float


@dataclass
class AlignmentResult:
    """Result of teaching point alignment computation.

    Attributes:
        image_to_stage: Affine transform from image pixels to stage coords
        stage_to_image: Inverse transform (stage to image pixels)
        msi_to_image: Transform from MSI raster to image pixels
        image_to_msi: Transform from image pixels to MSI raster
        stage_offset: Estimated offset between teaching and poslog stages
        rmse: Root mean square error of teaching point fit
        warnings: List of alignment warnings
    """

    image_to_stage: AffineTransform
    stage_to_image: AffineTransform
    msi_to_image: Optional[AffineTransform] = None
    image_to_msi: Optional[AffineTransform] = None
    stage_offset: Optional[Tuple[float, float]] = None
    rmse: float = 0.0
    warnings: List[str] = field(default_factory=list)


@dataclass
class RegionMapping:
    """Mapping for a single acquisition region to image coordinates.

    The image coordinates use min/max bounds from the Area definition.
    The p1/p2 points in an Area are two corners of a bounding box - their
    order indicates scan direction but for coordinate mapping we use the
    actual min/max values to ensure monotonic mapping:
    - raster_min_x maps to image_min_x
    - raster_max_x maps to image_max_x
    - raster_min_y maps to image_min_y
    - raster_max_y maps to image_max_y

    Attributes:
        region_id: Region number (0, 1, 2, ...)
        name: Region name from Area definition
        raster_min_x: Minimum raster X in this region
        raster_max_x: Maximum raster X in this region
        raster_min_y: Minimum raster Y in this region
        raster_max_y: Maximum raster Y in this region
        image_min_x: Minimum image X for this region
        image_max_x: Maximum image X for this region
        image_min_y: Minimum image Y for this region
        image_max_y: Maximum image Y for this region
    """

    region_id: int
    name: str
    raster_min_x: int
    raster_max_x: int
    raster_min_y: int
    raster_max_y: int
    image_min_x: float
    image_max_x: float
    image_min_y: float
    image_max_y: float

    def _get_pixel_scale_x(self) -> float:
        """Get the X pixel scale (image pixels per raster step in X).

        Returns:
            Pixel scale along X axis
        """
        n_pixels = max(1, self.raster_max_x - self.raster_min_x + 1)
        image_width = self.image_max_x - self.image_min_x
        return image_width / n_pixels

    def _get_pixel_scale_y(self) -> float:
        """Get the Y pixel scale (image pixels per raster step in Y).

        Returns:
            Pixel scale along Y axis
        """
        n_pixels = max(1, self.raster_max_y - self.raster_min_y + 1)
        image_height = self.image_max_y - self.image_min_y
        return image_height / n_pixels

    def raster_to_image(self, raster_x: int, raster_y: int) -> Tuple[float, float]:
        """Convert raster coordinates to image pixel coordinates.

        Maps raster positions to pixel centers within the Area bounding box.
        The first pixel center is at image_min + half_pixel, the last at
        image_max - half_pixel, so pixels fill the box edge-to-edge.

        X and Y scales are computed independently so non-square aspect
        ratios are handled correctly.

        Args:
            raster_x: Original raster X coordinate (not normalized)
            raster_y: Original raster Y coordinate (not normalized)

        Returns:
            Tuple of (image_x, image_y) pixel center coordinates
        """
        scale_x = self._get_pixel_scale_x()
        scale_y = self._get_pixel_scale_y()

        # Pixel center = box_min + half_pixel + offset * scale
        image_x = (
            self.image_min_x + scale_x / 2.0 + (raster_x - self.raster_min_x) * scale_x
        )
        image_y = (
            self.image_min_y + scale_y / 2.0 + (raster_y - self.raster_min_y) * scale_y
        )

        return image_x, image_y

    def get_half_pixel_size(self) -> Tuple[float, float]:
        """Get the half-pixel size for this region in image coordinates.

        Returns independent X and Y half-sizes to handle non-square
        aspect ratios correctly.

        Returns:
            Tuple of (half_x, half_y) in image pixels
        """
        return self._get_pixel_scale_x() / 2, self._get_pixel_scale_y() / 2


#: Raster axis directions tried against the teaching-point frame, in order of
#: preference. FlexImaging's teaching frame has y pointing up the image while
#: raster Y counts down it, so (+1, -1) is what every measured run uses.
_LATTICE_AXIS_SIGNS: Tuple[Tuple[int, int], ...] = ((1, -1), (1, 1), (-1, -1), (-1, 1))

#: A spot this close to its Area's outline, in raster steps, still counts as
#: inside it. FlexImaging draws rectangles whose edges pass through the
#: outermost spots, so an exact test would reject them.
_AREA_EDGE_TOLERANCE_STEPS = 0.1

#: The same tolerance's floor in photo pixels. The ``.mis`` stores Area
#: corners in whole pixels, and rounding a corner moves an edge by up to
#: half a pixel's diagonal (0.71 px). At a fine raster, 2.5 px per step,
#: that is 0.28 step, more than the step tolerance above (#497).
_AREA_EDGE_TOLERANCE_PX = 0.75

#: The pixel floor never exceeds this many raster steps.
_AREA_EDGE_TOLERANCE_MAX_STEPS = 0.4

#: A planned grid whose size differs from the Areas' extent by more than
#: this many raster steps does not cover them, and is not used.
_PLANNED_GRID_SLACK_STEPS = 1.5

#: How far around the estimated reference node the search looks when no
#: node keeps every spot inside its Area (a ``.mis`` that may not belong to
#: the run), or when too many do to try them all.
_NODE_SEARCH_RADIUS = 3

#: Most candidate nodes the full search tries for one pair of axis signs.
_MAX_CANDIDATE_NODES = 250_000

#: Most (candidate, spot) pairs scored in one vectorised batch.
_BATCH_PAIRS = 2_000_000


@dataclass(frozen=True)
class LatticeFit:
    """Where FlexImaging put each raster spot on its alignment image (D31).

    FlexImaging places every spot of a run on one lattice: one raster step
    apart in the teaching-point frame, through the ``.mis`` reference
    point. An Area outline only selects which nodes are measured, so the
    outline's size says nothing about the pitch.

    Attributes:
        cell_to_image: 3x3 affine from the TIC image's own coordinates to
            alignment-image pixels. Cell ``(i, j)`` spans ``[i, i + 1) x
            [j, j + 1)``, the SpatialData convention, so its centre
            ``(i + 0.5, j + 0.5)`` lands on the spot at raster
            ``(first_raster_x + i, first_raster_y + j)``.
        reference_node: Raster ``(X, Y)`` of the node on the reference point.
        axis_signs: Direction of raster X and Y in the teaching frame.
        raster_step_um: ``(x, y)`` lattice step in micrometres.
        spots_outside: Measured spots that fall outside their own Area.
        nodes_unmeasured: Lattice nodes inside an Area that were not measured.
        reference_from: ``"ReferencePoint"``, or ``"first teaching point"``
            when the ``.mis`` has none.
        chosen_by: What chose the node among those that keep every spot
            inside: ``"Areas"`` (D31's fewest unmeasured nodes), or
            ``"planned grid"`` when the source states the grid it planned
            (D59).
        nodes_tied: How many nodes fit equally well by that rule. More than
            one means the placement is not determined (D59).
    """

    cell_to_image: np.ndarray
    reference_node: Tuple[int, int]
    axis_signs: Tuple[int, int]
    raster_step_um: Tuple[float, float]
    spots_outside: int
    nodes_unmeasured: int
    reference_from: str
    chosen_by: str = "Areas"
    nodes_tied: int = 1

    def cell_centre(self, norm_x: float, norm_y: float) -> Tuple[float, float]:
        """Image pixel of the spot in TIC cell ``(norm_x, norm_y)``."""
        x, y, _ = self.cell_to_image @ np.array([norm_x + 0.5, norm_y + 0.5, 1.0])
        return float(x), float(y)

    def cell_corners(self, norm_x: float, norm_y: float) -> List[Tuple[float, float]]:
        """The four image-pixel corners of TIC cell ``(norm_x, norm_y)``."""
        corners = np.array(
            [
                [norm_x, norm_y, 1.0],
                [norm_x + 1, norm_y, 1.0],
                [norm_x + 1, norm_y + 1, 1.0],
                [norm_x, norm_y + 1, 1.0],
            ]
        )
        out = corners @ self.cell_to_image.T
        return [(float(x), float(y)) for x, y, _ in out]


def _area_outline(area: Dict[str, Any]) -> Optional[List[Tuple[float, float]]]:
    """An Area's outline in image pixels: its polygon, or its rectangle."""
    points = area.get("points")
    if points and len(points) >= 3:
        return [(float(x), float(y)) for x, y in points]
    corners = points if points and len(points) == 2 else None
    if corners is None and "p1" in area and "p2" in area:
        corners = [area["p1"], area["p2"]]
    if corners is None:
        return None
    (x0, y0), (x1, y1) = corners
    return [
        (float(x0), float(y0)),
        (float(x1), float(y0)),
        (float(x1), float(y1)),
        (float(x0), float(y1)),
    ]


def _unique_and_edge_spots(spots: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The distinct spots, and those of them with a missing neighbour.

    Each spot becomes one integer that sorts by x, then y, so a neighbour is
    a fixed difference away and is found by binary search. That costs memory
    in the number of spots, not in the area they are spread over.

    Args:
        spots: At least one raster position, ``(n, 2)`` integers.

    Returns:
        ``(unique, edge)``, both ``(n, 2)`` and sorted by x, then y.
    """
    low = spots.min(axis=0)
    # One free value either side of each column, so the neighbour above its
    # last spot is not mistaken for the first spot of the next column.
    stride = int(np.ptp(spots[:, 1])) + 3
    keys = np.unique((spots[:, 0] - low[0]) * stride + (spots[:, 1] - low[1]) + 1)
    surrounded = np.ones(keys.size, dtype=bool)
    for step in (stride, -stride, 1, -1):
        wanted = keys + step
        found = np.minimum(np.searchsorted(keys, wanted), keys.size - 1)
        surrounded &= keys[found] == wanted
    unique = np.c_[keys // stride + low[0], keys % stride - 1 + low[1]]
    return unique, unique[~surrounded]


class _LatticeSearch:
    """The whole-node search behind :func:`fit_raster_lattice`.

    Holds the teaching-point affine, the reference point in stage
    micrometres, the measured spots and each measured region's Area, and
    scores a candidate ``(node, axis signs)`` by how many spots fall outside
    their Area and how many Area nodes went unmeasured.

    A whole-step change of the reference node only relabels the lattice:
    its nodes stay where they are on the photo. So which raster offsets
    from the reference node fall inside each Area is worked out once per
    pair of axis signs, and candidate node ``n`` puts spot ``s`` inside
    exactly when offset ``s - n`` is one of them. That makes it cheap to try
    every node that could keep the spots inside, not only those near a
    guess (D59): a run that stopped early fills only part of its Area.
    """

    def __init__(
        self,
        to_stage: np.ndarray,
        ref: np.ndarray,
        step: Tuple[float, float],
        positions: List[Dict[str, Any]],
        areas: List[Dict[str, Any]],
        tolerance_px: float,
    ) -> None:
        from shapely.geometry import Polygon

        self.to_stage = to_stage
        self.to_image = np.linalg.inv(to_stage)
        self.ref = ref
        self.step_x, self.step_y = step
        self.raster_x = np.array([p["raster_x"] for p in positions], dtype=np.float64)
        self.raster_y = np.array([p["raster_y"] for p in positions], dtype=np.float64)
        self.regions = np.array([p["region"] for p in positions], dtype=np.int64)
        # Each measured region's Area as drawn, and padded by the edge
        # tolerance for the inside test.
        self.exact: Dict[int, Any] = {}
        self.padded: Dict[int, Any] = {}
        # Every Area of the run, measured or not: a planned grid covers
        # them all, including one the run stopped before reaching.
        outlines = (_area_outline(area) for area in areas)
        self.planned_areas = [Polygon(v) for v in outlines if v is not None]
        for region in np.unique(self.regions).tolist():
            if 0 <= region < len(areas):
                vertices = _area_outline(areas[region])
                if vertices is not None:
                    self.exact[region] = Polygon(vertices)
                    self.padded[region] = self.exact[region].buffer(tolerance_px)
        self._nodes: Dict[Tuple[int, Tuple[int, int]], Dict[str, Any]] = {}
        self._spots: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def to_px(
        self, node: Tuple[int, int], signs: Tuple[int, int], xs: Any, ys: Any
    ) -> Tuple[Any, Any]:
        """Image pixels of raster nodes ``(xs, ys)`` on the lattice."""
        stage_x = self.ref[0] + signs[0] * self.step_x * (xs - node[0])
        stage_y = self.ref[1] + signs[1] * self.step_y * (ys - node[1])
        m = self.to_image
        return (
            m[0, 0] * stage_x + m[0, 1] * stage_y + m[0, 2],
            m[1, 0] * stage_x + m[1, 1] * stage_y + m[1, 2],
        )

    def _offsets(
        self, polygon: Any, signs: Tuple[int, int]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """A polygon's vertices as raster offsets from the reference node."""
        verts = np.array(polygon.exterior.coords)
        stage = verts @ self.to_stage[:2, :2].T + self.to_stage[:2, 2]
        gx = (stage[:, 0] - self.ref[0]) / (signs[0] * self.step_x)
        gy = (stage[:, 1] - self.ref[1]) / (signs[1] * self.step_y)
        return gx, gy

    def _region_spots(self, region: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One region's spots: ``(all, unique, edge)``, each ``(n, 2)``.

        They do not depend on the axis signs, so they are worked out once
        per region. The edge spots are those with a missing neighbour: the
        first to leave the Area when the node moves, so a cheap first pass
        over the candidates.
        """
        if region not in self._spots:
            sel = self.regions == region
            spots = np.c_[self.raster_x[sel], self.raster_y[sel]].astype(np.int64)
            self._spots[region] = (spots, *_unique_and_edge_spots(spots))
        return self._spots[region]

    def _region_nodes(self, region: int, signs: Tuple[int, int]) -> Dict[str, Any]:
        """One region's Area as a mask of raster offsets, and its spots."""
        key = (region, signs)
        if key in self._nodes:
            return self._nodes[key]
        import shapely

        gx, gy = self._offsets(self.padded[region], signs)
        xs = np.arange(np.floor(gx.min()), np.ceil(gx.max()) + 1).astype(np.int64)
        ys = np.arange(np.floor(gy.min()), np.ceil(gy.max()) + 1).astype(np.int64)
        grid_x, grid_y = np.meshgrid(xs, ys)
        px, py = self.to_px((0, 0), signs, grid_x, grid_y)
        padded = shapely.contains_xy(self.padded[region], px, py)
        exact = shapely.contains_xy(self.exact[region], px, py)
        spots, unique, edge = self._region_spots(region)
        cols = np.flatnonzero(padded.any(axis=0))
        rows = np.flatnonzero(padded.any(axis=1))
        nodes = {
            "origin": (int(xs[0]), int(ys[0])),
            "padded": padded,
            "exact": exact,
            "n_exact": int(exact.sum()),
            "spots": spots,
            "unique": unique,
            "edge": edge,
            "inside_x": (int(xs[cols[0]]), int(xs[cols[-1]])) if cols.size else None,
            "inside_y": (int(ys[rows[0]]), int(ys[rows[-1]])) if rows.size else None,
        }
        self._nodes[key] = nodes
        return nodes

    @staticmethod
    def _inside(
        mask: np.ndarray,
        origin: Tuple[int, int],
        spots: np.ndarray,
        nodes: np.ndarray,
    ) -> np.ndarray:
        """For each candidate node, how many spots land on the mask."""
        counts = np.zeros(len(nodes), dtype=np.int64)
        if not len(spots):
            return counts
        height, width = mask.shape
        batch = max(1, _BATCH_PAIRS // len(spots))
        for start in range(0, len(nodes), batch):
            chunk = nodes[start : start + batch]
            ix = spots[np.newaxis, :, 0] - chunk[:, np.newaxis, 0] - origin[0]
            iy = spots[np.newaxis, :, 1] - chunk[:, np.newaxis, 1] - origin[1]
            ok = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
            hit = np.zeros(ok.shape, dtype=bool)
            hit[ok] = mask[iy[ok], ix[ok]]
            counts[start : start + batch] = hit.sum(axis=1)
        return counts

    def outside_counts(
        self, nodes: np.ndarray, signs: Tuple[int, int], edge_only: bool = False
    ) -> np.ndarray:
        """Measured spots outside their own (padded) Area, per candidate."""
        counts = np.zeros(len(nodes), dtype=np.int64)
        for region in self.padded:
            grid = self._region_nodes(region, signs)
            spots = grid["edge"] if edge_only else grid["spots"]
            counts += len(spots) - self._inside(
                grid["padded"], grid["origin"], spots, nodes
            )
        return counts

    def unmeasured_counts(
        self, nodes: np.ndarray, signs: Tuple[int, int]
    ) -> np.ndarray:
        """Lattice nodes inside an Area as drawn that no spot was measured on.

        Against the outline as drawn: FlexImaging measures the nodes inside
        it, and the edge tolerance would count nodes it never meant to. The
        nodes inside an Area do not move with the reference node, so this
        is their number less the measured spots among them.
        """
        counts = np.zeros(len(nodes), dtype=np.int64)
        for region in self.exact:
            grid = self._region_nodes(region, signs)
            counts += grid["n_exact"] - self._inside(
                grid["exact"], grid["origin"], grid["unique"], nodes
            )
        return counts

    def outside(self, node: Tuple[int, int], signs: Tuple[int, int]) -> int:
        """Measured spots that fall outside their own (padded) Area."""
        return int(self.outside_counts(np.array([node], dtype=np.int64), signs)[0])

    def unmeasured(self, node: Tuple[int, int], signs: Tuple[int, int]) -> int:
        """Lattice nodes inside an Area as drawn that no spot was measured on."""
        nodes = np.array([node], dtype=np.int64)
        return int(self.unmeasured_counts(nodes, signs)[0])

    def guesses(self, signs: Tuple[int, int]) -> np.ndarray:
        """Where each region's centre puts the reference node (D31's guess).

        Right when the spots fill their Area. On a run that stopped early it
        is only the tie-break of last resort.
        """
        guesses = []
        for region, polygon in self.padded.items():
            sel = self.regions == region
            centre = self.to_stage @ np.array(
                [polygon.centroid.x, polygon.centroid.y, 1.0]
            )
            gx = self.raster_x[sel].mean() - (centre[0] - self.ref[0]) / (
                signs[0] * self.step_x
            )
            gy = self.raster_y[sel].mean() - (centre[1] - self.ref[1]) / (
                signs[1] * self.step_y
            )
            guesses.append((float(gx), float(gy)))
        return np.array(guesses)

    def candidates(
        self,
        signs: Tuple[int, int],
        planned: Optional[Tuple[int, int, int, int]] = None,
    ) -> np.ndarray:
        """Every node that keeps each region's spots inside its Area's box.

        A node outside that range leaves a spot outside the Area. When no
        node is in range (a ``.mis`` that may not belong to the run), or too
        many are to try, the nodes near one seed: the node that centres the
        planned grid on the Areas when there is one, else D31's guess. Where
        no node keeps every spot inside, the edge-spot first pass in
        :meth:`_score` may miss the node with the fewest spots outside; the
        fit then warns that the ``.mis`` may not belong to the run either
        way.
        """
        lo_x = lo_y = -(10**12)
        hi_x = hi_y = 10**12
        for region in self.padded:
            grid = self._region_nodes(region, signs)
            spots = grid["spots"]
            if grid["inside_x"] is None or grid["inside_y"] is None:
                lo_x, hi_x = 1, 0
                break
            lo_x = max(lo_x, int(spots[:, 0].max()) - grid["inside_x"][1])
            hi_x = min(hi_x, int(spots[:, 0].min()) - grid["inside_x"][0])
            lo_y = max(lo_y, int(spots[:, 1].max()) - grid["inside_y"][1])
            hi_y = min(hi_y, int(spots[:, 1].min()) - grid["inside_y"][0])
        n_x, n_y = hi_x - lo_x + 1, hi_y - lo_y + 1
        if n_x >= 1 and n_y >= 1 and n_x * n_y <= _MAX_CANDIDATE_NODES:
            grid_x, grid_y = np.meshgrid(
                np.arange(lo_x, hi_x + 1), np.arange(lo_y, hi_y + 1)
            )
            return np.c_[grid_x.ravel(), grid_y.ravel()].astype(np.int64)
        seeds = (
            np.array([self.grid_centre(signs, planned)])
            if planned is not None
            else self.guesses(signs)
        )
        span = range(-_NODE_SEARCH_RADIUS, _NODE_SEARCH_RADIUS + 1)
        near = {
            (int(round(gx)) + dx, int(round(gy)) + dy)
            for gx, gy in seeds
            for dx in span
            for dy in span
        }
        return np.array(sorted(near), dtype=np.int64)

    def _areas_offsets(self, signs: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
        """Every Area's outline as raster offsets from the reference node."""
        offsets = [self._offsets(polygon, signs) for polygon in self.planned_areas]
        return (
            np.concatenate([o[0] for o in offsets]),
            np.concatenate([o[1] for o in offsets]),
        )

    def grid_covers_areas(self, planned: Tuple[int, int, int, int]) -> bool:
        """Whether the planned grid is the size of the Areas' extent.

        A grid of ``n`` nodes spans ``n - 1`` steps, and the nodes inside an
        Area span its extent less a fraction of a step at each side. A
        larger gap means the grid covers other Areas than these, or fewer,
        and its centre would place the raster wrongly.
        """
        if not self.planned_areas:
            return False
        gx, gy = self._areas_offsets(_LATTICE_AXIS_SIGNS[0])
        _, _, width, height = planned
        return (
            abs((width - 1) - float(np.ptp(gx))) <= _PLANNED_GRID_SLACK_STEPS
            and abs((height - 1) - float(np.ptp(gy))) <= _PLANNED_GRID_SLACK_STEPS
        )

    def grid_centre(
        self, signs: Tuple[int, int], planned: Tuple[int, int, int, int]
    ) -> Tuple[float, float]:
        """The reference node, unrounded, that centres the grid on the Areas.

        The grid a source plans covers its Areas, so on the right node the
        two centres agree within half a step, and a whole-step shift moves
        them further apart. The Areas' centre is the middle of their
        outlines' box, which needs no rounding to whole nodes.
        """
        gx, gy = self._areas_offsets(signs)
        first_x, first_y, width, height = planned
        return (
            first_x + (width - 1) / 2.0 - 0.5 * float(gx.min() + gx.max()),
            first_y + (height - 1) / 2.0 - 0.5 * float(gy.min() + gy.max()),
        )

    def grid_distance(
        self,
        nodes: np.ndarray,
        signs: Tuple[int, int],
        planned: Tuple[int, int, int, int],
    ) -> np.ndarray:
        """Raster steps between each node and :meth:`grid_centre`."""
        centre_x, centre_y = self.grid_centre(signs, planned)
        return np.hypot(nodes[:, 0] - centre_x, nodes[:, 1] - centre_y)

    def _score(
        self, signs: Tuple[int, int], planned: Optional[Tuple[int, int, int, int]]
    ) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
        """``(fewest outside, nodes, grid distance, unmeasured)`` for signs.

        Edge spots first, over every candidate; then all spots, over those
        that did best. The two passes agree whenever a node keeps every
        spot inside, which is the case that matters.
        """
        nodes = self.candidates(signs, planned)
        edge = self.outside_counts(nodes, signs, edge_only=True)
        nodes = nodes[edge == edge.min()]
        outside = self.outside_counts(nodes, signs)
        fewest = int(outside.min())
        nodes = nodes[outside == fewest]
        distance = (
            np.round(self.grid_distance(nodes, signs, planned), 6)
            if planned is not None
            else np.zeros(len(nodes))
        )
        return fewest, nodes, distance, self.unmeasured_counts(nodes, signs)

    def best(
        self, planned: Optional[Tuple[int, int, int, int]] = None
    ) -> Tuple[int, int, Tuple[int, int], Tuple[int, int], int]:
        """``(outside, unmeasured, node, signs, tied)`` of the best fit.

        Fewest spots outside first. Then, with a planned grid, the usual
        axis directions and the node that centres the grid on the Areas
        (D59); without one, D31's fewest unmeasured nodes and then the usual
        axis directions. ``tied`` counts the nodes that rule cannot tell
        apart; of those, the one nearest D31's guess is kept. Scored as
        arrays: a run that stopped after a few spots in a large Area can
        leave a quarter of a million nodes per pair of axis directions.
        """
        parts: List[Tuple[np.ndarray, ...]] = []
        for rank, axes in enumerate(_LATTICE_AXIS_SIGNS):
            fewest, nodes, distance, unmeasured = self._score(axes, planned)
            guesses = self.guesses(axes)
            near = np.hypot(
                nodes[:, np.newaxis, 0] - guesses[np.newaxis, :, 0],
                nodes[:, np.newaxis, 1] - guesses[np.newaxis, :, 1],
            ).min(axis=1)
            count = len(nodes)
            parts.append(
                (
                    np.full(count, fewest),
                    np.full(count, rank),
                    distance,
                    unmeasured,
                    near,
                    nodes[:, 0],
                    nodes[:, 1],
                )
            )
        outside, preference, distance, unmeasured, near, node_x, node_y = (
            np.concatenate(values) for values in zip(*parts)
        )
        rule = (
            [preference, distance, unmeasured]
            if planned is not None
            else [unmeasured, preference]
        )
        # np.lexsort sorts by its last key first.
        order = np.lexsort((node_y, node_x, near, *reversed(rule), outside))
        pick = int(order[0])
        same = outside == outside[pick]
        for column in rule:
            same &= column == column[pick]
        signs = _LATTICE_AXIS_SIGNS[int(preference[pick])]
        return (
            int(outside[pick]),
            int(unmeasured[pick]),
            (int(node_x[pick]), int(node_y[pick])),
            signs,
            int(same.sum()),
        )


def fit_raster_lattice(
    teaching_points: List[Dict[str, Any]],
    reference_point: Optional[Tuple[float, float]],
    raster_step: Tuple[float, float],
    areas: List[Dict[str, Any]],
    positions: List[Dict[str, Any]],
    first_raster_x: int,
    first_raster_y: int,
    planned_grid: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[LatticeFit]:
    """Place the run's raster on the alignment image the way FlexImaging does.

    The teaching points give the image-to-stage affine. The lattice runs
    through the reference point with the raster step. Which raster node
    sits on the reference point is a whole-number question: it is the node
    that puts every measured spot inside its own Area, and of those the one
    that leaves the fewest unmeasured nodes inside the Areas. On the public
    MassIVE MSV000088438 runs this reproduces flexImaging's own spot list
    within 1 um.

    A run that stopped early fills only part of its Area, and then many
    nodes keep every spot inside with the same unmeasured count. With a
    planned grid, the node that centres it on the Areas wins instead; with
    none, the fit says the placement is not determined (D59).

    Args:
        teaching_points: ``.mis`` teaching points, ``{"image", "stage"}``.
        reference_point: ``.mis`` ``<ReferencePoint>`` in image pixels, or
            ``None`` to use the first teaching point (FlexImaging puts it
            there in every file seen).
        raster_step: ``(x, y)`` raster step in micrometres.
        areas: ``.mis`` Areas, in file order. Region ``N`` is Area ``N``.
        positions: Measured spots, ``{"raster_x", "raster_y", "region"}``.
        first_raster_x: Raster X of TIC cell 0.
        first_raster_y: Raster Y of TIC cell 0.
        planned_grid: ``(first X, first Y, width, height)`` of the raster
            the source planned over its Areas, as a rapifleX ``.dat``
            header states it, or ``None``. Ignored when it does not hold
            every measured spot.

    Returns:
        The fit, or ``None`` when the inputs cannot place a lattice: fewer
        than three teaching points, no finite positive step, no Area that
        any measured region maps to.
    """
    step_x, step_y = (float(raster_step[0]), float(raster_step[1]))
    finite_step = np.isfinite(step_x) and np.isfinite(step_y)
    if len(teaching_points) < 3 or not finite_step or step_x <= 0 or step_y <= 0:
        return None
    if not positions:
        return None

    points = [TeachingPoint.from_dict(tp) for tp in teaching_points]
    try:
        image_to_stage = AffineTransform.from_points(
            [(float(p.image_x), float(p.image_y)) for p in points],
            [(float(p.stage_x), float(p.stage_y)) for p in points],
        )
    except ValueError as e:
        # Points on one line fit a singular affine: no registration (#520).
        logger.warning(
            f"The .mis teaching points cannot place the raster: {e}. The "
            "optical alignment follows the Areas' outlines instead, which can "
            "be off by up to a raster step."
        )
        return None
    if reference_point is not None and not np.all(np.isfinite(reference_point)):
        logger.warning(
            f"ReferencePoint {tuple(reference_point)} is not a finite pixel; "
            "the lattice runs through the first teaching point instead."
        )
        reference_point = None
    if reference_point is None:
        reference_point = (float(points[0].image_x), float(points[0].image_y))
        reference_from = "first teaching point"
    else:
        reference_from = "ReferencePoint"
    to_stage = image_to_stage.matrix
    ref = to_stage @ np.array([reference_point[0], reference_point[1], 1.0])

    # The edge tolerance in image pixels: steps times pixels per micrometre,
    # and not under the rounding of a whole-pixel corner -- unless a step is
    # so few pixels that the floor would reach half a step, where a
    # whole-step shift would pass it.
    um_per_px = 0.5 * (image_to_stage.scale_x + image_to_stage.scale_y)
    step_px = min(step_x, step_y) / um_per_px
    tolerance_px = max(
        _AREA_EDGE_TOLERANCE_STEPS * step_px,
        min(_AREA_EDGE_TOLERANCE_PX, _AREA_EDGE_TOLERANCE_MAX_STEPS * step_px),
    )
    search = _LatticeSearch(
        to_stage, ref, (step_x, step_y), positions, areas, tolerance_px
    )
    if not search.padded:
        return None
    planned = _planned_grid(planned_grid, positions)
    if planned is not None and not search.grid_covers_areas(planned):
        logger.info(
            f"The planned grid {planned} is not the size of the .mis Areas; "
            "the lattice fit does not use it."
        )
        planned = None
    n_outside, n_unmeasured, node, signs, tied = search.best(planned)

    sx, sy = signs
    lattice = np.array(
        [
            [sx * step_x, 0.0, ref[0] + sx * step_x * (first_raster_x - node[0] - 0.5)],
            [0.0, sy * step_y, ref[1] + sy * step_y * (first_raster_y - node[1] - 0.5)],
            [0.0, 0.0, 1.0],
        ]
    )
    fit = LatticeFit(
        cell_to_image=search.to_image @ lattice,
        reference_node=(int(node[0]), int(node[1])),
        axis_signs=(int(sx), int(sy)),
        raster_step_um=(step_x, step_y),
        spots_outside=int(n_outside),
        nodes_unmeasured=int(n_unmeasured),
        reference_from=reference_from,
        chosen_by="planned grid" if planned is not None else "Areas",
        nodes_tied=int(tied),
    )
    _log_fit(fit, len(positions))
    return fit


def _planned_grid(
    planned_grid: Optional[Tuple[int, int, int, int]],
    positions: List[Dict[str, Any]],
) -> Optional[Tuple[int, int, int, int]]:
    """The planned grid, or ``None`` when it does not hold every spot."""
    if planned_grid is None:
        return None
    first_x, first_y, width, height = (int(v) for v in planned_grid)
    holds = width > 0 and height > 0
    holds = holds and all(
        first_x <= p["raster_x"] < first_x + width
        and first_y <= p["raster_y"] < first_y + height
        for p in positions
    )
    if not holds:
        logger.info(
            f"The planned grid {planned_grid} does not hold every measured spot; "
            "the lattice fit does not use it."
        )
        return None
    return first_x, first_y, width, height


def _log_fit(fit: LatticeFit, n_spots: int) -> None:
    """Report the fit, and warn about what it could not settle."""
    step_x, step_y = fit.raster_step_um
    logger.info(
        f"FlexImaging lattice: reference node {fit.reference_node} "
        f"(from {fit.reference_from}, chosen by the {fit.chosen_by}), step "
        f"{step_x:g} x {step_y:g} um, axes {fit.axis_signs}, "
        f"{fit.spots_outside} of {n_spots} spots outside their Area, "
        f"{fit.nodes_unmeasured} unmeasured nodes inside the Areas"
    )
    if fit.spots_outside:
        logger.warning(
            f"{fit.spots_outside} of {n_spots} measured spots fall outside "
            "their .mis Area on the best lattice; check that the .mis belongs "
            "to this run. The optical alignment may be off by whole raster steps."
        )
    elif fit.nodes_tied > 1:
        how = (
            "and its planned grid does not choose between them"
            if fit.chosen_by == "planned grid"
            else "and the source states no planned grid to choose between them"
        )
        logger.warning(
            f"{fit.nodes_tied} lattice nodes keep every spot inside its .mis "
            f"Area equally well, as when a run stopped before filling its Area, "
            f"{how}. The optical alignment keeps the one nearest the Area's "
            "centre and may be off by whole raster steps."
        )
    if fit.axis_signs != _LATTICE_AXIS_SIGNS[0]:
        logger.warning(
            f"FlexImaging raster axes {fit.axis_signs} differ from the usual "
            "(1, -1); the optical alignment follows the Areas."
        )


@dataclass
class AreaAlignmentResult:
    """Result of area-based alignment computation.

    This is the preferred alignment method when Area definitions are available
    in the .mis file, as it provides direct region-to-image mapping.

    Attributes:
        region_mappings: List of RegionMapping objects for each region
        first_raster_x: First raster X offset from header
        first_raster_y: First raster Y offset from header
        pos_to_region: Mapping from (raster_x, raster_y) to region_id
        lattice: The teaching-point lattice (D31). ``None`` only when the
            ``.mis`` lacks what it needs, and then the raster is stretched
            over the Areas' bounding box instead (:meth:`stretch`), which is
            approximate.
    """

    region_mappings: List[RegionMapping]
    first_raster_x: int
    first_raster_y: int
    pos_to_region: Dict[Tuple[int, int], int] = field(default_factory=dict)
    lattice: Optional[LatticeFit] = None
    _stretch: Optional[np.ndarray] = field(
        default=None, init=False, repr=False, compare=False
    )

    @property
    def cell_to_image(self) -> Optional[np.ndarray]:
        """The one TIC-cell-to-image affine every pixel is placed by.

        The lattice's (D31), else :meth:`stretch`; ``None`` only when no
        region has an Area. The TIC image, every pixel polygon -- of a
        region with an Area or without one -- and the photo crop all use
        it, so none of them can disagree with another.
        """
        if self.lattice is not None:
            return self.lattice.cell_to_image
        if self._stretch is None:
            self._stretch = self.stretch()
        return self._stretch

    def stretch(self) -> Optional[np.ndarray]:
        """The raster stretched over the mapped Areas' bounding box.

        Without the teaching-point lattice this is all that places the
        raster: the box of every mapped region's raster cells onto the box
        of their Areas, axis by axis, with TIC cell 0 at
        ``(first_raster_x, first_raster_y)``. One region is the same rule
        with one box. Before #520 the TIC used this box while each region's
        polygons used its own Area, and a lone region ignored where the
        raster started, so the two could sit steps apart.

        Returns:
            The 3x3 affine, or ``None`` with no mapping or a box of no width
            or height.
        """
        mappings = self.region_mappings
        if not mappings:
            return None
        raster_min_x = min(m.raster_min_x for m in mappings)
        raster_min_y = min(m.raster_min_y for m in mappings)
        n_x = max(m.raster_max_x for m in mappings) - raster_min_x + 1
        n_y = max(m.raster_max_y for m in mappings) - raster_min_y + 1
        image_min_x = min(m.image_min_x for m in mappings)
        image_min_y = min(m.image_min_y for m in mappings)
        width = max(m.image_max_x for m in mappings) - image_min_x
        height = max(m.image_max_y for m in mappings) - image_min_y
        scale_x = width / max(1, n_x)
        scale_y = height / max(1, n_y)
        if not (scale_x > 0 and scale_y > 0):
            return None
        tx = image_min_x + (self.first_raster_x - raster_min_x) * scale_x
        ty = image_min_y + (self.first_raster_y - raster_min_y) * scale_y
        return np.array(
            [[scale_x, 0.0, tx], [0.0, scale_y, ty], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def _measured(self, norm_x: int, norm_y: int) -> bool:
        """Whether TIC cell ``(norm_x, norm_y)`` holds a measured spot."""
        return (
            norm_x + self.first_raster_x,
            norm_y + self.first_raster_y,
        ) in self.pos_to_region

    def transform_point(
        self, norm_x: int, norm_y: int
    ) -> Optional[Tuple[float, float]]:
        """Transform normalized raster coordinates to image coordinates.

        Args:
            norm_x: Normalized (0-based) raster X coordinate
            norm_y: Normalized (0-based) raster Y coordinate

        Returns:
            Tuple of (image_x, image_y), the centre of the cell under
            :attr:`cell_to_image`, or None if no spot was measured there or
            no region has an Area
        """
        matrix = self.cell_to_image
        if matrix is None or not self._measured(norm_x, norm_y):
            return None
        x, y, _ = matrix @ np.array([norm_x + 0.5, norm_y + 0.5, 1.0])
        return float(x), float(y)

    def cell_corners(
        self, norm_x: int, norm_y: int
    ) -> Optional[List[Tuple[float, float]]]:
        """The image-pixel outline of a measured pixel, or ``None``.

        The exact cell the TIC image draws, through :attr:`cell_to_image`:
        a parallelogram under a lattice whose photo is rotated against the
        stage, an axis-aligned box under the bounding-box stretch. A region
        with no Area of its own is placed by the same matrix.
        """
        matrix = self.cell_to_image
        if matrix is None or not self._measured(norm_x, norm_y):
            return None
        corners = np.array(
            [
                [norm_x, norm_y, 1.0],
                [norm_x + 1, norm_y, 1.0],
                [norm_x + 1, norm_y + 1, 1.0],
                [norm_x, norm_y + 1, 1.0],
            ]
        )
        return [(float(x), float(y)) for x, y, _ in corners @ matrix.T]

    def cells_corners(
        self, norm_x: NDArray[np.int_], norm_y: NDArray[np.int_]
    ) -> Tuple[NDArray[np.int64], NDArray[np.float64]]:
        """:meth:`cell_corners` for many pixels at once.

        Returns:
            Which of the pixels were measured, and their corners as
            ``(measured, 4, 2)``. Both empty when there is no matrix.
        """
        matrix = self.cell_to_image
        if matrix is None:
            return np.empty(0, dtype=np.int64), np.empty((0, 4, 2))
        spots = zip(
            (norm_x + self.first_raster_x).tolist(),
            (norm_y + self.first_raster_y).tolist(),
        )
        known = np.fromiter(
            (spot in self.pos_to_region for spot in spots),
            dtype=bool,
            count=len(norm_x),
        )
        measured = np.flatnonzero(known)
        corners = np.ones((measured.size, 4, 3))
        steps = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
        corners[:, :, 0] = norm_x[measured, None] + steps[:, 0]
        corners[:, :, 1] = norm_y[measured, None] + steps[:, 1]
        return measured, (corners @ matrix.T)[:, :, :2]

    def get_half_pixel_size(
        self, norm_x: int, norm_y: int
    ) -> Optional[Tuple[float, float]]:
        """Get the half-pixel size for a given position.

        Half the length of a cell's two sides under :attr:`cell_to_image`,
        the same for every pixel.

        Args:
            norm_x: Normalized (0-based) raster X coordinate
            norm_y: Normalized (0-based) raster Y coordinate

        Returns:
            Tuple of (half_x, half_y) in image pixels, or None if
            no mapping exists
        """
        matrix = self.cell_to_image
        if matrix is None or not self._measured(norm_x, norm_y):
            return None
        return (
            float(np.hypot(matrix[0, 0], matrix[1, 0])) / 2.0,
            float(np.hypot(matrix[0, 1], matrix[1, 1])) / 2.0,
        )


class TeachingPointAlignment:
    """Computes alignment between optical images and MSI data.

    This class handles the coordinate system transformations needed to
    align optical images with MSI raster data using FlexImaging teaching
    points.

    The workflow:
    1. Parse teaching points from .mis metadata
    2. Compute image -> stage affine transformation
    3. Determine offset between teaching stage and poslog stage coords
    4. Compute final image -> MSI raster transformation

    Example:
        >>> aligner = TeachingPointAlignment()
        >>> result = aligner.compute_alignment(
        ...     teaching_points=reader.mis_metadata['teaching_points'],
        ...     poslog_positions=reader._positions,
        ...     raster_step=(20.0, 20.0),
        ... )
        >>> # Transform optical image coordinates to MSI raster
        >>> msi_coords = result.image_to_msi.transform_point(img_x, img_y)
    """

    def __init__(self):
        """Initialize the alignment calculator."""
        pass

    def compute_alignment(
        self,
        teaching_points: List[Dict[str, Tuple[float, float]]],
        poslog_positions: Optional[List[Dict[str, Any]]] = None,
        raster_step: Tuple[float, float] = (20.0, 20.0),
        raster_offset: Tuple[int, int] = (0, 0),
        flip_poslog_x: bool = False,
        flip_poslog_y: bool = False,
    ) -> AlignmentResult:
        """Compute alignment transformations from teaching points.

        Args:
            teaching_points: List of teaching point dictionaries with
                'image' and 'stage' keys containing (x, y) tuples
            poslog_positions: Optional list of position dictionaries from
                poslog parsing, used to estimate stage coordinate offset
            raster_step: (step_x, step_y) raster step size in micrometers
            raster_offset: (offset_x, offset_y) offset of first raster position
            flip_poslog_x: If True, negate poslog X coordinates (for inverted
                stage X-axis relative to teaching points)
            flip_poslog_y: If True, negate poslog Y coordinates (for inverted
                stage Y-axis relative to teaching points)

        Returns:
            AlignmentResult with computed transformations
        """
        warnings: List[str] = []

        # Parse and validate teaching points
        if len(teaching_points) < 3:
            n_pts = len(teaching_points)
            raise ValueError(f"At least 3 teaching points required, got {n_pts}")

        points = [TeachingPoint.from_dict(tp) for tp in teaching_points]
        logger.info(f"Processing {len(points)} teaching points")

        # Compute transformations and RMSE
        image_to_stage = self._compute_image_to_stage(points)
        rmse = self._compute_alignment_rmse(points, image_to_stage)

        if rmse > 10.0:  # More than 10 um error
            warnings.append(
                f"Teaching point fit has high error (RMSE={rmse:.2f} um). "
                "Alignment may be inaccurate."
            )

        stage_to_image = image_to_stage.inverse()

        # Compute MSI transforms if poslog available
        msi_result = self._compute_msi_alignment(
            points,
            poslog_positions,
            image_to_stage,
            stage_to_image,
            raster_step,
            flip_poslog_x,
            flip_poslog_y,
        )

        if msi_result["warning"]:
            warnings.append(msi_result["warning"])

        return AlignmentResult(
            image_to_stage=image_to_stage,
            stage_to_image=stage_to_image,
            msi_to_image=msi_result["msi_to_image"],
            image_to_msi=msi_result["image_to_msi"],
            stage_offset=msi_result["stage_offset"],
            rmse=rmse,
            warnings=warnings,
        )

    def _compute_alignment_rmse(
        self, points: List[TeachingPoint], transform: AffineTransform
    ) -> float:
        """Compute RMSE for alignment quality assessment."""
        src_pts = [(float(p.image_x), float(p.image_y)) for p in points]
        dst_pts = [(float(p.stage_x), float(p.stage_y)) for p in points]
        rmse, _ = transform.compute_residuals(src_pts, dst_pts)
        logger.info(f"Image->Stage RMSE: {rmse:.4f} um")
        return rmse

    def _apply_coordinate_flips(
        self,
        positions: List[Dict[str, Any]],
        flip_x: bool,
        flip_y: bool,
    ) -> List[Dict[str, Any]]:
        """Apply coordinate flips to poslog positions if needed."""
        if not flip_x and not flip_y:
            return positions

        flipped = []
        for pos in positions:
            flipped_pos = pos.copy()
            if flip_x:
                flipped_pos["phys_x"] = -pos["phys_x"]
            if flip_y:
                flipped_pos["phys_y"] = -pos["phys_y"]
            flipped.append(flipped_pos)
        return flipped

    def _compute_msi_alignment(
        self,
        points: List[TeachingPoint],
        poslog_positions: Optional[List[Dict[str, Any]]],
        image_to_stage: AffineTransform,
        stage_to_image: AffineTransform,
        raster_step: Tuple[float, float],
        flip_poslog_x: bool,
        flip_poslog_y: bool,
    ) -> Dict[str, Any]:
        """Compute MSI-to-image alignment from poslog positions."""
        result: Dict[str, Any] = {
            "stage_offset": None,
            "msi_to_image": None,
            "image_to_msi": None,
            "warning": None,
        }

        if not poslog_positions:
            return result

        flipped_positions = self._apply_coordinate_flips(
            poslog_positions, flip_poslog_x, flip_poslog_y
        )

        stage_offset = self._estimate_stage_offset(
            points, flipped_positions, raster_step
        )
        result["stage_offset"] = stage_offset

        if stage_offset is None:
            result["warning"] = (
                "Could not determine stage coordinate offset. "
                "MSI-to-image transform may require manual calibration."
            )
            return result

        logger.info(
            f"Estimated stage offset: ({stage_offset[0]:.1f}, "
            f"{stage_offset[1]:.1f}) um"
        )

        first_phys = (
            float(flipped_positions[0]["phys_x"]),
            float(flipped_positions[0]["phys_y"]),
        )

        msi_to_image, image_to_msi = self._compute_msi_transforms(
            image_to_stage,
            stage_to_image,
            stage_offset,
            raster_step,
            first_phys,
            flip_poslog_x,
        )
        result["msi_to_image"] = msi_to_image
        result["image_to_msi"] = image_to_msi

        return result

    def _compute_image_to_stage(self, points: List[TeachingPoint]) -> AffineTransform:
        """Compute affine transformation from image pixels to stage coords.

        Args:
            points: List of teaching points

        Returns:
            AffineTransform from image to stage coordinates
        """
        src_points = [(float(p.image_x), float(p.image_y)) for p in points]
        dst_points = [(float(p.stage_x), float(p.stage_y)) for p in points]

        return AffineTransform.from_points(src_points, dst_points)

    def _estimate_stage_offset(
        self,
        teaching_points: List[TeachingPoint],
        poslog_positions: List[Dict[str, Any]],
        raster_step: Tuple[float, float],
    ) -> Optional[Tuple[float, float]]:
        """Estimate offset between teaching stage and poslog stage coords.

        This computes the translation offset between the two coordinate
        systems by comparing their centers. The assumption is that the
        MSI acquisition region is approximately centered on the optical
        image region defined by the teaching points.

        Coordinate relationship:
        - teaching_stage = poslog_physical - offset
        - poslog_physical = teaching_stage + offset

        Args:
            teaching_points: Teaching point data
            poslog_positions: Position log entries
            raster_step: Raster step size (step_x, step_y) in um

        Returns:
            Estimated (offset_x, offset_y) or None if cannot determine
        """
        if not poslog_positions:
            return None

        # Extract poslog physical coordinates
        phys_x = np.array([pos["phys_x"] for pos in poslog_positions])
        phys_y = np.array([pos["phys_y"] for pos in poslog_positions])

        # Get teaching point stage coordinate center
        teaching_x = [p.stage_x for p in teaching_points]
        teaching_y = [p.stage_y for p in teaching_points]
        teaching_center_x = float(np.mean(teaching_x))
        teaching_center_y = float(np.mean(teaching_y))

        # Get poslog physical coordinate center
        poslog_center_x = float(np.mean(phys_x))
        poslog_center_y = float(np.mean(phys_y))

        logger.debug(
            f"Teaching stage center: "
            f"({teaching_center_x:.1f}, {teaching_center_y:.1f})"
        )
        logger.debug(
            f"Poslog physical center: "
            f"({poslog_center_x:.1f}, {poslog_center_y:.1f})"
        )

        # The offset is the difference between poslog physical coords
        # and teaching stage coords for the same physical location
        # offset = poslog_physical - teaching_stage
        offset_x = poslog_center_x - teaching_center_x
        offset_y = poslog_center_y - teaching_center_y

        logger.info(
            f"Stage coordinate offset (poslog - teaching): "
            f"({offset_x:.1f}, {offset_y:.1f}) um"
        )

        return (offset_x, offset_y)

    def _compute_msi_transforms(
        self,
        image_to_stage: AffineTransform,
        stage_to_image: AffineTransform,
        stage_offset: Tuple[float, float],
        raster_step: Tuple[float, float],
        first_phys: Tuple[float, float],
        flip_poslog_x: bool = False,
    ) -> Tuple[AffineTransform, AffineTransform]:
        """Compute transformations between MSI raster and image coordinates.

        The chain of transformations:
        MSI raster (0-based) -> poslog physical -> teaching stage -> image

        The poslog Y-axis is inverted: larger raster Y maps to smaller
        physical Y (step_y is effectively negative).

        Args:
            image_to_stage: Transform from image pixels to teaching stage
            stage_to_image: Inverse transform
            stage_offset: (offset_x, offset_y) where offset = poslog - teaching
            raster_step: (step_x, step_y) raster step in um (magnitudes)
            first_phys: (phys_x, phys_y) physical position at raster (0, 0)
            flip_poslog_x: If True, negate X scale (poslog X is inverted)

        Returns:
            Tuple of (msi_to_image, image_to_msi) transforms
        """
        step_x, step_y = raster_step
        offset_x, offset_y = stage_offset
        first_phys_x, first_phys_y = first_phys

        # Determine X scale sign based on flip
        # If flip_poslog_x is True, the poslog coordinates were negated,
        # so the raster step direction is also reversed
        x_scale = -step_x if flip_poslog_x else step_x

        # Normalized raster (0-based) to teaching stage coordinates:
        # 1. normalized_raster -> physical:
        #    phys_x = x_scale * norm_x + first_phys_x
        #    phys_y = -step_y * norm_y + first_phys_y  (Y is inverted!)
        # 2. physical -> teaching:
        #    teaching = physical - offset
        #
        # Combined: normalized raster -> teaching stage
        #    teaching_x = x_scale * norm_x + first_phys_x - offset_x
        #    teaching_y = -step_y * norm_y + first_phys_y - offset_y

        tx = first_phys_x - offset_x
        ty = first_phys_y - offset_y

        logger.debug(
            f"MSI transform: scale=({x_scale}, {-step_y}), "
            f"translation=({tx:.1f}, {ty:.1f})"
        )

        # Build MSI -> teaching stage transform
        # Note: step_y is negated because Y-axis is inverted in poslog
        msi_to_teaching = AffineTransform.from_scale_translate(
            scale_x=x_scale,
            scale_y=-step_y,  # Negative because poslog Y is inverted
            tx=tx,
            ty=ty,
        )

        # Chain: MSI -> teaching stage -> image
        msi_to_image = msi_to_teaching.compose(stage_to_image)

        # Inverse: image -> MSI
        image_to_msi = msi_to_image.inverse()

        return msi_to_image, image_to_msi

    def validate_alignment(
        self,
        result: AlignmentResult,
        image_shape: Tuple[int, int],
        msi_shape: Tuple[int, int],
    ) -> List[str]:
        """Validate alignment by checking if coordinates map sensibly.

        Args:
            result: AlignmentResult to validate
            image_shape: (height, width) of optical image
            msi_shape: (height, width) of MSI raster

        Returns:
            List of validation warnings (empty if OK)
        """
        warnings = []
        img_h, img_w = image_shape
        msi_h, msi_w = msi_shape

        if result.msi_to_image is None:
            warnings.append("MSI-to-image transform not available")
            return warnings

        # Check corners of MSI raster map to within image bounds
        corners = [
            (0, 0),
            (msi_w - 1, 0),
            (0, msi_h - 1),
            (msi_w - 1, msi_h - 1),
        ]

        for cx, cy in corners:
            ix, iy = result.msi_to_image.transform_point(cx, cy)

            # Allow some margin outside image bounds
            margin = 0.2  # 20% margin
            if ix < -img_w * margin or ix > img_w * (1 + margin):
                warnings.append(
                    f"MSI corner ({cx}, {cy}) maps to image X={ix:.0f}, "
                    f"outside valid range [0, {img_w}]"
                )
            if iy < -img_h * margin or iy > img_h * (1 + margin):
                warnings.append(
                    f"MSI corner ({cx}, {cy}) maps to image Y={iy:.0f}, "
                    f"outside valid range [0, {img_h}]"
                )

        return warnings

    def compute_area_alignment(
        self,
        areas: List[Dict[str, Any]],
        poslog_positions: List[Dict[str, Any]],
        first_raster_x: int,
        first_raster_y: int,
        teaching_points: Optional[List[Dict[str, Any]]] = None,
        reference_point: Optional[Tuple[float, float]] = None,
        raster_step: Optional[Tuple[float, float]] = None,
        planned_grid: Optional[Tuple[int, int, int, int]] = None,
    ) -> AreaAlignmentResult:
        """Compute alignment using Area definitions from .mis file.

        With three teaching points and a raster step, every spot is placed
        on FlexImaging's lattice (:func:`fit_raster_lattice`, D31). Without
        them, the raster is stretched over the mapped Areas' bounding box
        (:meth:`AreaAlignmentResult.stretch`), which is approximate: the
        outline is drawn by hand and is not the extent of the spots. Either
        way one affine places every region, with an Area or without one.
        An Area the ``.mis`` parse could not read is skipped, keeping its
        place in the list.

        Args:
            areas: List of Area dictionaries with 'name', 'p1', 'p2' keys
                where p1 and p2 are (x, y) tuples of image pixel coordinates,
                and optionally 'points', 'type' and 'raster'
            poslog_positions: List of position dictionaries from poslog parsing
            first_raster_x: First raster X offset from header
            first_raster_y: First raster Y offset from header
            teaching_points: ``.mis`` teaching points
            reference_point: ``.mis`` ``<ReferencePoint>`` in image pixels
            raster_step: Raster step in micrometres, used when the Areas
                state none of their own
            planned_grid: ``(first X, first Y, width, height)`` of the
                raster the source planned, when it states one (D59)

        Returns:
            AreaAlignmentResult with region mappings and coordinate transform
        """
        # Group positions by region
        regions: Dict[int, Dict[str, Any]] = {}
        for pos in poslog_positions:
            r = pos["region"]
            if r not in regions:
                regions[r] = {
                    "positions": [],
                    "raster_xs": [],
                    "raster_ys": [],
                }
            regions[r]["positions"].append(pos)
            regions[r]["raster_xs"].append(pos["raster_x"])
            regions[r]["raster_ys"].append(pos["raster_y"])

        # Compute bounds for each region
        for r in regions:
            rx = regions[r]["raster_xs"]
            ry = regions[r]["raster_ys"]
            regions[r]["min_x"] = min(rx)
            regions[r]["max_x"] = max(rx)
            regions[r]["min_y"] = min(ry)
            regions[r]["max_y"] = max(ry)

        # Build position to region lookup
        pos_to_region: Dict[Tuple[int, int], int] = {}
        for r, data in regions.items():
            for pos in data["positions"]:
                pos_to_region[(pos["raster_x"], pos["raster_y"])] = r

        # Match areas to regions by region number.
        # Region number N maps to the Nth Area (0-indexed) from the .mis file.
        # For single-region .d files, the SpotName-derived region number
        # determines which Area the data aligns to.
        region_mappings: List[RegionMapping] = []
        for i, area in enumerate(areas):
            if i not in regions:
                logger.debug(
                    f"Area '{area.get('name', '')}' (index {i}) has no matching "
                    f"region in data (available regions: "
                    f"{sorted(regions.keys())})"
                )
                continue
            if "p1" not in area or "p2" not in area:
                # A placeholder for an Area the .mis parse could not read:
                # it holds this region's place, and the region is placed by
                # the shared affine like any region without an Area.
                continue

            # Area bounds in image pixels - use min/max of p1 and p2
            # p1 and p2 are two corners of the bounding box, their order
            # indicates scan direction but we use min/max for mapping
            p1_x, p1_y = area["p1"]
            p2_x, p2_y = area["p2"]

            mapping = RegionMapping(
                region_id=i,
                name=str(area.get("name", "")),
                raster_min_x=regions[i]["min_x"],
                raster_max_x=regions[i]["max_x"],
                raster_min_y=regions[i]["min_y"],
                raster_max_y=regions[i]["max_y"],
                image_min_x=min(p1_x, p2_x),
                image_max_x=max(p1_x, p2_x),
                image_min_y=min(p1_y, p2_y),
                image_max_y=max(p1_y, p2_y),
            )
            region_mappings.append(mapping)

            logger.info(
                f"Region {i} -> Area '{mapping.name}': "
                f"raster ({mapping.raster_min_x}, {mapping.raster_min_y}) to "
                f"({mapping.raster_max_x}, {mapping.raster_max_y}), "
                f"image ({mapping.image_min_x}, {mapping.image_min_y}) to "
                f"({mapping.image_max_x}, {mapping.image_max_y})"
            )

        lattice = self._fit_lattice(
            areas,
            poslog_positions,
            regions,
            first_raster_x,
            first_raster_y,
            teaching_points,
            reference_point,
            raster_step,
            planned_grid,
        )

        return AreaAlignmentResult(
            region_mappings=region_mappings,
            first_raster_x=first_raster_x,
            first_raster_y=first_raster_y,
            pos_to_region=pos_to_region,
            lattice=lattice,
        )

    @staticmethod
    def _fit_lattice(
        areas: List[Dict[str, Any]],
        positions: List[Dict[str, Any]],
        regions: Dict[int, Dict[str, Any]],
        first_raster_x: int,
        first_raster_y: int,
        teaching_points: Optional[List[Dict[str, Any]]],
        reference_point: Optional[Tuple[float, float]],
        raster_step: Optional[Tuple[float, float]],
        planned_grid: Optional[Tuple[int, int, int, int]] = None,
    ) -> Optional[LatticeFit]:
        """The lattice fit, or ``None`` (with the reason logged) to fall back."""
        if not teaching_points or len(teaching_points) < 3:
            logger.warning(
                "The .mis has fewer than three teaching points; optical "
                "alignment stretches the raster over the Areas' outlines, which "
                "can be off by up to a raster step."
            )
            return None
        steps = {
            tuple(float(v) for v in areas[r]["raster"])
            for r in regions
            if 0 <= r < len(areas) and areas[r].get("raster")
        }
        if len(steps) > 1:
            logger.warning(
                f"The measured Areas use different raster steps {sorted(steps)}; "
                "one lattice cannot place them, so optical alignment stretches "
                "the raster over the Areas' outlines instead."
            )
            return None
        step = next(iter(steps)) if steps else raster_step
        if step is None:
            logger.warning(
                "No raster step for the optical alignment lattice; it stretches "
                "the raster over the Areas' outlines instead."
            )
            return None
        return fit_raster_lattice(
            teaching_points=teaching_points,
            reference_point=reference_point,
            raster_step=(float(step[0]), float(step[1])),
            areas=areas,
            positions=positions,
            first_raster_x=first_raster_x,
            first_raster_y=first_raster_y,
            planned_grid=planned_grid,
        )
