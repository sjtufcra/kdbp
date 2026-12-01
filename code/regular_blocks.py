

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from alns import EPS, ContainerType, PackingItem, Placement, RepairUnit


@dataclass(frozen=True)
class GridPattern:
    orientation: int
    nx: int
    ny: int
    nz: int
    count: int
    length: float
    width: float
    height: float
    aspect: float
    surface_ratio: float
    fit_loss: float

    @property
    def signature(self) -> tuple:
        return (
            self.orientation,
            self.nx,
            self.ny,
            self.nz,
            self.length,
            self.width,
            self.height,
        )


def group_items(items: Sequence[PackingItem]) -> list[tuple[PackingItem, ...]]:
    """Group exact dimensions and arrival sets; orientation compatibility stays explicit."""
    groups: dict[tuple, list[PackingItem]] = {}
    for item in items:
        key = (
            item.length,
            item.width,
            item.height,
            tuple(item.arrival_dates_h),
            tuple(item.allowed_orientations),
        )
        groups.setdefault(key, []).append(item)
    return [
        tuple(sorted(group, key=lambda item: (-item.weight_kg, item.part_id, item.item_id)))
        for _, group in sorted(groups.items(), key=lambda pair: pair[0])
    ]


def _patterns(
    members: Sequence[PackingItem],
    containers: Sequence[ContainerType],
    limit: int,
) -> list[GridPattern]:
    item = members[0]
    weights = sorted((member.weight_kg for member in members), reverse=True)
    prefix_weight = [0.0]
    for weight in weights:
        prefix_weight.append(prefix_weight[-1] + weight)

    max_length = max(container.length for container in containers)
    max_width = max(container.width for container in containers)
    max_height = max(container.height for container in containers)
    patterns: list[GridPattern] = []
    for orientation in item.allowed_orientations:
        length, width, height = item.oriented_dimensions(orientation)
        max_nx = min(limit, int((max_length + EPS) // length))
        for nx in range(1, max_nx + 1):
            max_ny = min(limit // nx, int((max_width + EPS) // width))
            for ny in range(1, max_ny + 1):
                max_nz = min(limit // (nx * ny), int((max_height + EPS) // height))
                for nz in range(1, max_nz + 1):
                    count = nx * ny * nz
                    block_length = nx * length
                    block_width = ny * width
                    block_height = nz * height
                    block_weight = prefix_weight[count]
                    feasible = [
                        container
                        for container in containers
                        if block_length <= container.length + EPS
                        and block_width <= container.width + EPS
                        and block_height <= container.height + EPS
                        and block_weight <= container.max_weight_kg + EPS
                    ]
                    if not feasible:
                        continue
                    volume = block_length * block_width * block_height
                    smallest = min(block_length, block_width, block_height)
                    aspect = max(block_length, block_width, block_height) / smallest
                    surface_ratio = (
                        block_length * block_width
                        + block_length * block_height
                        + block_width * block_height
                    ) / (3.0 * volume ** (2.0 / 3.0))
                    fit_loss = min(
                        0.7 * (1.0 - volume / (container.length * container.width * container.height))
                        + 0.3
                        * (
                            (container.length - block_length) / container.length
                            + (container.width - block_width) / container.width
                            + (container.height - block_height) / container.height
                        )
                        / 3.0
                        for container in feasible
                    )
                    patterns.append(
                        GridPattern(
                            orientation,
                            nx,
                            ny,
                            nz,
                            count,
                            block_length,
                            block_width,
                            block_height,
                            aspect,
                            surface_ratio,
                            fit_loss,
                        )
                    )
    if not patterns:
        raise ValueError(f"no feasible regular block for group headed by {item.item_id}")
    return patterns


def container_fit_partition(
    members: Sequence[PackingItem], containers: Sequence[ContainerType]
) -> tuple[GridPattern, ...]:
    """Scheme 3: bounded container-aware patterns plus exact count partitioning."""
    count = len(members)
    by_count: dict[int, list[GridPattern]] = {}
    for pattern in _patterns(members, containers, count):
        by_count.setdefault(pattern.count, []).append(pattern)
    candidates = [
        pattern
        for amount in sorted(by_count)
        for pattern in sorted(
            by_count[amount],
            key=lambda value: (
                value.fit_loss,
                value.aspect,
                value.surface_ratio,
                value.signature,
            ),
        )[:3]
    ]

    # Cost 1 per block keeps the partition small; fit and compactness break useful splits.
    dp: list[tuple[float, tuple[GridPattern, ...]] | None] = [None] * (count + 1)
    dp[0] = (0.0, ())
    for amount in range(1, count + 1):
        best: tuple[tuple, float, tuple[GridPattern, ...]] | None = None
        for pattern in candidates:
            if pattern.count > amount or dp[amount - pattern.count] is None:
                continue
            prior_cost, prior_patterns = dp[amount - pattern.count]
            cost = (
                prior_cost
                + 1.0
                + pattern.fit_loss
                + 0.05 * (pattern.aspect - 1.0)
                + 0.02 * (pattern.surface_ratio - 1.0)
            )
            sequence = (*prior_patterns, pattern)
            key = (
                round(cost, 12),
                len(sequence),
                tuple(value.signature for value in sequence),
            )
            if best is None or key < best[0]:
                best = (key, cost, sequence)
        if best is None:
            raise ValueError(f"cannot partition {amount} items into feasible regular blocks")
        dp[amount] = (best[1], best[2])
    assert dp[count] is not None
    return dp[count][1]


def _unit(
    members: Sequence[PackingItem], pattern: GridPattern, block_id: str
) -> RepairUnit:
    placements: list[Placement] = []
    length, width, height = members[0].oriented_dimensions(pattern.orientation)
    cursor = 0
    for iz in range(pattern.nz):
        for iy in range(pattern.ny):
            for ix in range(pattern.nx):
                item = members[cursor]
                placements.append(
                    Placement(
                        item,
                        ix * length,
                        iy * width,
                        iz * height,
                        length,
                        width,
                        height,
                        pattern.orientation,
                        block_id,
                    )
                )
                cursor += 1
    return RepairUnit(tuple(members), block_id, tuple(placements))


def build_units(
    items: Sequence[PackingItem],
    containers: Sequence[ContainerType],
    scheme: str,
) -> tuple[RepairUnit, ...]:
    if scheme != "container_fit":
        raise ValueError("only the proposed container_fit block scheme is included")
    partition = container_fit_partition
    units: list[RepairUnit] = []
    for group_number, members in enumerate(group_items(items), 1):
        cursor = 0
        for block_number, pattern in enumerate(partition(members, containers), 1):
            chunk = members[cursor : cursor + pattern.count]
            cursor += pattern.count
            units.append(_unit(chunk, pattern, f"{scheme}:{group_number}:{block_number}"))
        if cursor != len(members):
            raise AssertionError("block partition did not consume its item group")
    return tuple(
        sorted(
            units,
            key=lambda unit: (
                -unit.volume_m3,
                unit.items[0].arrival_dates_h,
                unit.unit_id,
            ),
        )
    )
