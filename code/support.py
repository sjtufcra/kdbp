

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from typing import Iterable, Sequence


@dataclass(frozen=True)
class ReferencePointSupportConfig:
    rows: int = 10
    columns: int = 10
    minimum_ratio: float = 0.80
    coordinate_tolerance: float = 1e-6
    height_tolerance: float = 1e-6

    def __post_init__(self) -> None:
        if self.rows <= 0 or self.columns <= 0:
            raise ValueError("reference-point grid dimensions must be positive")
        if not 0.0 <= self.minimum_ratio <= 1.0:
            raise ValueError("minimum support ratio must be in [0, 1]")
        if self.coordinate_tolerance < 0.0 or self.height_tolerance < 0.0:
            raise ValueError("support tolerances must be non-negative")

    @cached_property
    def points(self) -> tuple[tuple[float, float], ...]:
        """Normalised cell-centre coordinates in deterministic row-major order."""
        return tuple(
            ((column + 0.5) / self.columns, (row + 0.5) / self.rows)
            for row in range(self.rows)
            for column in range(self.columns)
        )

    @property
    def required_points(self) -> int:
        return math.ceil(self.minimum_ratio * self.rows * self.columns - 1e-12)


DEFAULT_SUPPORT_CONFIG = ReferencePointSupportConfig()


@dataclass(frozen=True)
class SupportPlacement:
    bin_id: str
    item_id: str
    x: float
    y: float
    z: float
    length: float
    width: float
    height: float

    @property
    def x1(self) -> float:
        return self.x + self.length

    @property
    def y1(self) -> float:
        return self.y + self.width

    @property
    def z1(self) -> float:
        return self.z + self.height


@dataclass(frozen=True)
class SupportEvaluation:
    item_id: str
    supported_points: int
    total_points: int
    required_points: int
    is_floor: bool

    @property
    def ratio(self) -> float:
        return self.supported_points / self.total_points

    @property
    def is_supported(self) -> bool:
        return self.supported_points >= self.required_points


@dataclass(frozen=True)
class SupportViolation:
    bin_id: str
    item_id: str
    supported_points: int
    total_points: int
    required_points: int

    @property
    def ratio(self) -> float:
        return self.supported_points / self.total_points


@dataclass(frozen=True)
class CascadeResult:
    remaining: tuple[SupportPlacement, ...]
    removed: tuple[SupportPlacement, ...]


def mip_reference_points(
    config: ReferencePointSupportConfig = DEFAULT_SUPPORT_CONFIG,
) -> tuple[tuple[float, float], ...]:
    """Return the exact normalised point set to use for MIP set S_i."""
    return config.points


def evaluate_support(
    candidate: SupportPlacement,
    placements: Iterable[SupportPlacement],
    config: ReferencePointSupportConfig = DEFAULT_SUPPORT_CONFIG,
) -> SupportEvaluation:
    """Evaluate one placement under the shared S1 rule."""
    _validate_placement(candidate, config)
    points = config.points
    if candidate.z <= config.height_tolerance:
        return SupportEvaluation(
            candidate.item_id, len(points), len(points), config.required_points, True
        )

    supporters = _eligible_supporters(candidate, placements, config)
    supported = 0
    for relative_x, relative_y in points:
        point_x = candidate.x + relative_x * candidate.length
        point_y = candidate.y + relative_y * candidate.width
        if any(_covers_point(supporter, point_x, point_y, config) for supporter in supporters):
            supported += 1
    return SupportEvaluation(
        candidate.item_id, supported, len(points), config.required_points, False
    )


def is_supported(
    candidate: SupportPlacement,
    placements: Iterable[SupportPlacement],
    config: ReferencePointSupportConfig = DEFAULT_SUPPORT_CONFIG,
) -> bool:
    _validate_placement(candidate, config)
    if candidate.z <= config.height_tolerance:
        return True
    supporters = _eligible_supporters(candidate, placements, config)
    supported = 0
    total = len(config.points)
    for index, (relative_x, relative_y) in enumerate(config.points):
        point_x = candidate.x + relative_x * candidate.length
        point_y = candidate.y + relative_y * candidate.width
        if any(_covers_point(supporter, point_x, point_y, config) for supporter in supporters):
            supported += 1
            if supported >= config.required_points:
                return True
        if supported + total - index - 1 < config.required_points:
            return False
    return False


def _eligible_supporters(
    candidate: SupportPlacement,
    placements: Iterable[SupportPlacement],
    config: ReferencePointSupportConfig,
) -> tuple[SupportPlacement, ...]:
    return tuple(
        placement
        for placement in placements
        if placement is not candidate
        and placement.bin_id == candidate.bin_id
        and abs(placement.z1 - candidate.z) <= config.height_tolerance
        and placement.length > config.coordinate_tolerance
        and placement.width > config.coordinate_tolerance
        and placement.height > config.height_tolerance
    )


def validate_layout(
    placements: Sequence[SupportPlacement],
    config: ReferencePointSupportConfig = DEFAULT_SUPPORT_CONFIG,
) -> tuple[SupportViolation, ...]:
    """Return every unsupported item; an empty tuple certifies S1 feasibility."""
    keys = [(placement.bin_id, placement.item_id) for placement in placements]
    if len(keys) != len(set(keys)):
        raise ValueError("item_id must be unique within each bin")

    violations = []
    for candidate in placements:
        result = evaluate_support(candidate, placements, config)
        if not result.is_supported:
            violations.append(
                SupportViolation(
                    candidate.bin_id,
                    candidate.item_id,
                    result.supported_points,
                    result.total_points,
                    result.required_points,
                )
            )
    return tuple(violations)


def cascade_remove_unsupported(
    placements: Sequence[SupportPlacement],
    removed_item_ids: Iterable[str],
    config: ReferencePointSupportConfig = DEFAULT_SUPPORT_CONFIG,
) -> CascadeResult:
    """Remove selected items, then repeatedly remove newly unsupported items.

    Destroy operators call this separately for each bin.  Simultaneous removals
    within a round make the result independent of input ordering.
    """
    bins = {placement.bin_id for placement in placements}
    if len(bins) > 1:
        raise ValueError("cascade removal accepts placements from one bin only")
    removal_ids = set(removed_item_ids)
    if len({placement.item_id for placement in placements}) != len(placements):
        raise ValueError("item_id must be unique within a bin")

    remaining = [placement for placement in placements if placement.item_id not in removal_ids]
    removed = [placement for placement in placements if placement.item_id in removal_ids]
    while True:
        unstable = [
            placement
            for placement in remaining
            if not is_supported(placement, remaining, config)
        ]
        if not unstable:
            return CascadeResult(tuple(remaining), tuple(removed))
        unstable_ids = {placement.item_id for placement in unstable}
        removed.extend(unstable)
        remaining = [
            placement for placement in remaining if placement.item_id not in unstable_ids
        ]


def _covers_point(
    supporter: SupportPlacement,
    point_x: float,
    point_y: float,
    config: ReferencePointSupportConfig,
) -> bool:
    tolerance = config.coordinate_tolerance
    return (
        supporter.x - tolerance <= point_x <= supporter.x1 + tolerance
        and supporter.y - tolerance <= point_y <= supporter.y1 + tolerance
    )


def _validate_placement(
    placement: SupportPlacement,
    config: ReferencePointSupportConfig,
) -> None:
    if not placement.bin_id or not placement.item_id:
        raise ValueError("bin_id and item_id must be non-empty")
    if min(placement.length, placement.width, placement.height) <= config.coordinate_tolerance:
        raise ValueError("placement dimensions must exceed the coordinate tolerance")
    if placement.z < -config.height_tolerance:
        raise ValueError("placement z coordinate cannot be below the bin floor")
