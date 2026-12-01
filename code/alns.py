

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field, replace
from time import perf_counter
from typing import Callable, Iterable, Mapping, Sequence

from arrival_solver import ArrivalItem, ArrivalSolution, CachedArrivalSolver
from support import (
    DEFAULT_SUPPORT_CONFIG,
    SupportPlacement,
    cascade_remove_unsupported,
    is_supported,
    validate_layout,
)


EPS = 1e-9


class _DeadlineReached(RuntimeError):
    pass


@dataclass(frozen=True)
class PackingItem:
    """One Stage-1 item; dimensions are mm, volume is m3, weight is kg."""

    item_id: str
    part_id: str
    length: float
    width: float
    height: float
    volume_m3: float
    arrival_dates_h: tuple[int, ...]
    weight_kg: float = 0.0
    allowed_orientations: tuple[int, ...] = (1, 2, 3, 4, 5, 6)

    def oriented_dimensions(self, orientation: int) -> tuple[float, float, float]:
        dimensions = {
            1: (self.length, self.width, self.height),
            2: (self.length, self.height, self.width),
            3: (self.width, self.length, self.height),
            4: (self.width, self.height, self.length),
            5: (self.height, self.length, self.width),
            6: (self.height, self.width, self.length),
        }
        if orientation not in self.allowed_orientations or orientation not in dimensions:
            raise ValueError(f"orientation {orientation} is not allowed for {self.item_id}")
        return dimensions[orientation]


@dataclass(frozen=True)
class ContainerType:
    """A secondary-package type; dimensions are mm and weight is kg."""

    code: str
    length: float
    width: float
    height: float
    max_weight_kg: float = float("inf")

    @property
    def volume(self) -> float:
        return self.length * self.width * self.height / 1_000_000_000.0


@dataclass(frozen=True)
class Placement:
    item: PackingItem
    x: float
    y: float
    z: float
    length: float
    width: float
    height: float
    orientation: int
    block_id: str | None = None

    @property
    def x1(self) -> float:
        return self.x + self.length

    @property
    def y1(self) -> float:
        return self.y + self.width

    @property
    def z1(self) -> float:
        return self.z + self.height


@dataclass
class PackingBin:
    bin_id: str
    container_type: ContainerType
    placements: list[Placement] = field(default_factory=list)

    @property
    def items(self) -> list[PackingItem]:
        return [placement.item for placement in self.placements]

    @property
    def used_volume(self) -> float:
        return sum(item.volume_m3 for item in self.items)

    @property
    def utilization(self) -> float:
        return self.used_volume / self.container_type.volume

    @property
    def used_weight_kg(self) -> float:
        return sum(item.weight_kg for item in self.items)


@dataclass
class Topology:
    bins: list[PackingBin] = field(default_factory=list)

    def clone(self) -> "Topology":
        return Topology(
            [PackingBin(bin_.bin_id, bin_.container_type, list(bin_.placements)) for bin_ in self.bins]
        )

    @property
    def items(self) -> list[PackingItem]:
        return [item for bin_ in self.bins for item in bin_.items]

    @property
    def eta(self) -> float:
        capacity = sum(bin_.container_type.volume for bin_ in self.bins)
        return sum(item.volume_m3 for item in self.items) / capacity if capacity else 0.0


@dataclass(frozen=True)
class LoadingBlock:
    cluster_id: int
    part_id: str
    members: tuple[PackingItem, ...]
    type_date_feature_h: float

    @property
    def volume_m3(self) -> float:
        return sum(item.volume_m3 for item in self.members)


@dataclass(frozen=True)
class RepairUnit:
    """An intact loading block, or one loose item when ``block_id`` is absent."""

    items: tuple[PackingItem, ...]
    block_id: str | None = None
    relative_layout: tuple[Placement, ...] = ()

    @property
    def unit_id(self) -> str:
        return self.block_id or self.items[0].item_id

    @property
    def volume_m3(self) -> float:
        return sum(item.volume_m3 for item in self.items)


@dataclass(frozen=True)
class ObjectiveValue:
    value: float
    eta: float
    volume_hours: float
    normalized_volume_hours: float
    arrival: ArrivalSolution


@dataclass
class ALNSConfig:
    lambda_space: float = 0.25
    max_iterations: int = 500
    time_limit_seconds: float | None = None
    destroy_fraction: float = 0.15
    start_temperature_factor: float = 0.05
    cooling_rate: float = 0.995
    segment_length: int = 50
    no_improvement_limit: int | None = None
    reaction_factor: float = 0.10
    score_global_best: float = 10.0
    score_improved: float = 5.0
    score_accepted: float = 1.0
    log_every: int = 10
    seed: int = 42
    initial_type_clusters: int | None = None
    beam_width: int = 3
    beam_candidate_count: int = 4

    def __post_init__(self) -> None:
        if not 0.0 <= self.lambda_space <= 1.0:
            raise ValueError("lambda_space must be in [0, 1]")
        if self.max_iterations < 0 or self.segment_length <= 0 or self.log_every <= 0:
            raise ValueError("iteration and logging parameters must be positive")
        if self.beam_width <= 0 or self.beam_candidate_count <= 0:
            raise ValueError("beam width and candidate count must be positive")
        if self.no_improvement_limit is not None and self.no_improvement_limit <= 0:
            raise ValueError("no_improvement_limit must be positive")
        if not 0.0 < self.destroy_fraction <= 1.0:
            raise ValueError("destroy_fraction must be in (0, 1]")
        if not 0.0 < self.cooling_rate <= 1.0:
            raise ValueError("cooling_rate must be in (0, 1]")
        if not 0.0 <= self.reaction_factor <= 1.0:
            raise ValueError("reaction_factor must be in [0, 1]")


@dataclass(frozen=True)
class ALNSResult:
    topology: Topology
    objective: ObjectiveValue
    initial_objective: ObjectiveValue
    log: tuple[dict, ...]
    destroy_weights: dict[str, float]
    repair_weights: dict[str, float]
    elapsed_seconds: float
    iterations: int
    support_violations: int
    arrival_solver_calls: int
    arrival_cache_hits: int
    arrival_solver_seconds: float


def validate_problem(items: Sequence[PackingItem], container_types: Sequence[ContainerType]) -> None:
    if not items:
        raise ValueError("at least one item is required")
    if not container_types:
        raise ValueError("at least one container type is required")
    seen: set[str] = set()
    dates_by_type: dict[str, tuple[int, ...]] = {}
    for item in items:
        if not item.item_id or item.item_id in seen:
            raise ValueError(f"duplicate or empty item_id: {item.item_id!r}")
        seen.add(item.item_id)
        numeric = (item.length, item.width, item.height, item.volume_m3, item.weight_kg)
        if (
            not item.part_id
            or not all(math.isfinite(value) for value in numeric)
            or min(item.length, item.width, item.height, item.volume_m3) <= 0
            or item.weight_kg < 0
        ):
            raise ValueError(f"invalid item: {item.item_id}")
        dates = tuple(sorted(set(item.arrival_dates_h)))
        if not dates or dates != item.arrival_dates_h:
            raise ValueError(f"arrival dates must be a non-empty sorted unique tuple: {item.item_id}")
        if dates_by_type.setdefault(item.part_id, dates) != dates:
            raise ValueError(f"inconsistent dates within type {item.part_id}")
        if not item.allowed_orientations or not set(item.allowed_orientations) <= set(range(1, 7)):
            raise ValueError(f"invalid orientations for {item.item_id}")
    for container in container_types:
        numeric = (container.length, container.width, container.height, container.max_weight_kg)
        if (
            not container.code
            or any(math.isnan(value) for value in numeric)
            or min(container.length, container.width, container.height, container.max_weight_kg) <= 0
        ):
            raise ValueError("container codes and dimensions must be valid")
    if len({container.code for container in container_types}) != len(container_types):
        raise ValueError("container type codes must be unique")
    for item in items:
        if not any(
            item.weight_kg <= container.max_weight_kg + EPS
            and any(
                all(
                    dimension <= limit + EPS
                    for dimension, limit in zip(
                        item.oriented_dimensions(orientation),
                        (container.length, container.width, container.height),
                    )
                )
                for orientation in item.allowed_orientations
            )
            for container in container_types
        ):
            raise ValueError(f"item {item.item_id} fits no container type")


def build_type_clusters(
    items: Sequence[PackingItem], cluster_count: int | None = None
) -> dict[int, list[PackingItem]]:
    """Cluster whole part types; a type is never split between clusters."""
    groups: dict[str, list[PackingItem]] = {}
    for item in items:
        groups.setdefault(item.part_id, []).append(item)
    count = cluster_count or max(1, round(math.sqrt(len(groups))))
    count = min(count, len(groups))

    def signature(pair: tuple[str, list[PackingItem]]) -> tuple[float, float, float, str]:
        part_id, members = pair
        dates = members[0].arrival_dates_h
        date_midpoint = (dates[0] + dates[-1]) / 2.0
        volume = sum(item.volume_m3 for item in members)
        shape = sum(max(item.length, item.width, item.height) / min(item.length, item.width, item.height)
                    for item in members) / len(members)
        return date_midpoint, shape, -volume, part_id

    clusters = {cluster: [] for cluster in range(count)}
    for position, (_, members) in enumerate(sorted(groups.items(), key=signature)):
        clusters[position % count].extend(sorted(members, key=lambda item: -item.volume_m3))
    return clusters


def build_loading_blocks(clusters: Mapping[int, Sequence[PackingItem]]) -> list[LoadingBlock]:
    """Build homogeneous blocks; no obsolete within-type waiting penalty is used."""
    blocks: list[LoadingBlock] = []
    for cluster_id, members in clusters.items():
        groups: dict[tuple, list[PackingItem]] = {}
        for item in members:
            key = (
                item.part_id,
                item.length,
                item.width,
                item.height,
                item.allowed_orientations,
            )
            groups.setdefault(key, []).append(item)
        for group in groups.values():
            dates = group[0].arrival_dates_h
            blocks.append(
                LoadingBlock(
                    cluster_id,
                    group[0].part_id,
                    tuple(sorted(group, key=lambda item: (-item.volume_m3, item.item_id))),
                    (dates[0] + dates[-1]) / 2.0,
                )
            )
    return sorted(
        blocks,
        key=lambda block: (
            block.cluster_id,
            block.type_date_feature_h,
            -block.volume_m3,
            block.part_id,
        ),
    )


class VolumeTimeEvaluator:
    def __init__(self, all_items: Sequence[PackingItem], lambda_space: float):
        self.lambda_space = lambda_space
        self.total_volume = sum(item.volume_m3 for item in all_items)
        dates = [day for item in all_items for day in item.arrival_dates_h]
        self.date_span_h = max(dates) - min(dates)
        self.normalizer = self.total_volume * self.date_span_h
        self.arrival_solver = CachedArrivalSolver()

    @staticmethod
    def arrival_topology(topology: Topology) -> dict[str, tuple[ArrivalItem, ...]]:
        return {
            bin_.bin_id: tuple(
                ArrivalItem(item.item_id, item.part_id, item.volume_m3, item.arrival_dates_h)
                for item in bin_.items
            )
            for bin_ in topology.bins
            if bin_.placements
        }

    def evaluate(self, topology: Topology) -> ObjectiveValue:
        arrival = self.arrival_solver.solve(self.arrival_topology(topology))
        normalized = arrival.volume_hours / self.normalizer if self.normalizer > EPS else 0.0
        value = self.lambda_space * (1.0 - topology.eta) + (1.0 - self.lambda_space) * normalized
        return ObjectiveValue(value, topology.eta, arrival.volume_hours, normalized, arrival)


def _support_placement(bin_id: str, placement: Placement) -> SupportPlacement:
    return SupportPlacement(
        bin_id,
        placement.item.item_id,
        placement.x,
        placement.y,
        placement.z,
        placement.length,
        placement.width,
        placement.height,
    )


def support_violations(topology: Topology) -> tuple:
    return tuple(
        violation
        for bin_ in topology.bins
        for violation in validate_layout(
            [_support_placement(bin_.bin_id, placement) for placement in bin_.placements]
        )
    )


def validate_topology(topology: Topology) -> tuple[str, ...]:
    problems: list[str] = []
    item_ids = [item.item_id for item in topology.items]
    if len(item_ids) != len(set(item_ids)):
        problems.append("duplicate item")
    for bin_ in topology.bins:
        container = bin_.container_type
        if bin_.used_weight_kg > container.max_weight_kg + EPS:
            problems.append(f"{bin_.bin_id}: overweight")
        for placement in bin_.placements:
            if (
                placement.x < -EPS
                or placement.y < -EPS
                or placement.z < -EPS
                or placement.x1 > container.length + EPS
                or placement.y1 > container.width + EPS
                or placement.z1 > container.height + EPS
            ):
                problems.append(f"{bin_.bin_id}: {placement.item.item_id} out of bounds")
        for index, first in enumerate(bin_.placements):
            for second in bin_.placements[index + 1 :]:
                if _overlaps(first, second):
                    problems.append(
                        f"{bin_.bin_id}: overlap {first.item.item_id}/{second.item.item_id}"
                    )
    problems.extend(
        f"{violation.bin_id}: unsupported {violation.item_id}" for violation in support_violations(topology)
    )
    return tuple(problems)


def _overlaps(first: Placement, second: Placement) -> bool:
    return (
        first.x < second.x1 - EPS
        and second.x < first.x1 - EPS
        and first.y < second.y1 - EPS
        and second.y < first.y1 - EPS
        and first.z < second.z1 - EPS
        and second.z < first.z1 - EPS
    )


def _candidate_coordinates(bin_: PackingBin) -> Iterable[tuple[float, float, float]]:
    points = {(0.0, 0.0, 0.0)}
    for placement in bin_.placements:
        points.update(
            {
                (placement.x1, placement.y, placement.z),
                (placement.x, placement.y1, placement.z),
                (placement.x, placement.y, placement.z1),
            }
        )
    container = bin_.container_type

    def occupied(point: tuple[float, float, float]) -> bool:
        x, y, z = point
        return any(
            placement.x - EPS <= x < placement.x1 - EPS
            and placement.y - EPS <= y < placement.y1 - EPS
            and placement.z - EPS <= z < placement.z1 - EPS
            for placement in bin_.placements
        )

    feasible = (
        point
        for point in points
        if point[0] < container.length - EPS
        and point[1] < container.width - EPS
        and point[2] < container.height - EPS
        and not occupied(point)
    )
    return tuple(sorted(feasible, key=lambda point: (point[2], point[1], point[0])))


def _best_geometric_placement(bin_: PackingBin, item: PackingItem) -> Placement | None:
    if bin_.used_weight_kg + item.weight_kg > bin_.container_type.max_weight_kg + EPS:
        return None
    support_layout = [_support_placement(bin_.bin_id, placement) for placement in bin_.placements]
    coordinates = _candidate_coordinates(bin_)
    best: tuple[tuple[float, float, float, int], Placement] | None = None
    for orientation in item.allowed_orientations:
        length, width, height = item.oriented_dimensions(orientation)
        for x, y, z in coordinates:
            candidate = Placement(item, x, y, z, length, width, height, orientation)
            container = bin_.container_type
            if candidate.x1 > container.length + EPS or candidate.y1 > container.width + EPS:
                continue
            if candidate.z1 > container.height + EPS:
                continue
            if any(_overlaps(candidate, existing) for existing in bin_.placements):
                continue
            support_candidate = _support_placement(bin_.bin_id, candidate)
            if not is_supported(support_candidate, [*support_layout, support_candidate]):
                continue
            score = (candidate.z1, candidate.y1, candidate.x1, orientation)
            if best is None or score < best[0]:
                best = (score, candidate)
    return best[1] if best else None


class SingleStageALNS:
    def __init__(
        self,
        items: Sequence[PackingItem],
        container_types: Sequence[ContainerType],
        config: ALNSConfig | None = None,
    ) -> None:
        self.items = tuple(items)
        self.container_types = tuple(container_types)
        self.config = config or ALNSConfig()
        validate_problem(self.items, self.container_types)
        self.item_by_id = {item.item_id: item for item in self.items}
        self.rng = random.Random(self.config.seed)
        self.initial_rng = random.Random(self.config.seed ^ 0x9E3779B9)
        self._deadline: float | None = None
        self.evaluator = VolumeTimeEvaluator(self.items, self.config.lambda_space)
        self.destroy_operators: dict[
            str, Callable[[Topology, ObjectiveValue], list[RepairUnit]]
        ] = {
            "random": self._destroy_random,
            "low_utilization": self._destroy_low_utilization,
            "volume_hour_bottleneck": self._destroy_volume_hour_bottleneck,
            "loading_block_disassembly": self._destroy_loading_block_disassembly,
            "type_correlation": self._destroy_type_correlation,
        }
        self.repair_operators: dict[str, Callable[[Topology, list[RepairUnit]], None]] = {
            "exact_greedy": self._repair_exact_greedy,
            "low_utilization_insertion": self._repair_low_utilization_insertion,
            "spatiotemporal_greedy": self._repair_spatiotemporal_greedy,
            "type_aware_exact": self._repair_type_aware_exact,
        }

    def build_initial_solution(self) -> Topology:
        clusters = build_type_clusters(self.items, self.config.initial_type_clusters)
        blocks = build_loading_blocks(clusters)
        topology = Topology()
        for block_number, block in enumerate(blocks, 1):
            for item in block.members:
                self._insert_initial(topology, item)
            self._mark_initial_blocks(
                topology, {item.item_id for item in block.members}, block_number
            )
        self._assert_complete(topology)
        return topology

    def _mark_initial_blocks(
        self, topology: Topology, member_ids: set[str], block_number: int
    ) -> None:
        for bin_ in topology.bins:
            by_shape: dict[tuple[float, float, float, int], list[Placement]] = {}
            for placement in bin_.placements:
                if placement.item.item_id in member_ids:
                    key = (
                        placement.length,
                        placement.width,
                        placement.height,
                        placement.orientation,
                    )
                    by_shape.setdefault(key, []).append(placement)
            components: list[list[Placement]] = []
            for placements in by_shape.values():
                unseen = set(range(len(placements)))
                while unseen:
                    stack = [unseen.pop()]
                    component = []
                    while stack:
                        index = stack.pop()
                        component.append(placements[index])
                        neighbours = {
                            other
                            for other in unseen
                            if self._face_adjacent(placements[index], placements[other])
                        }
                        unseen.difference_update(neighbours)
                        stack.extend(neighbours)
                    relative = self._relative_layout(component)
                    layout = [_support_placement(bin_.bin_id, p) for p in relative]
                    components.extend([component] if not validate_layout(layout) else [[p] for p in component])
            for component_number, component in enumerate(components, 1):
                block_id = f"LB{block_number}:{bin_.bin_id}:{component_number}"
                ids = {p.item.item_id for p in component}
                bin_.placements = [
                    replace(p, block_id=block_id) if p.item.item_id in ids else p
                    for p in bin_.placements
                ]

    @staticmethod
    def _face_adjacent(first: Placement, second: Placement) -> bool:
        overlap_x = min(first.x1, second.x1) - max(first.x, second.x) > EPS
        overlap_y = min(first.y1, second.y1) - max(first.y, second.y) > EPS
        overlap_z = min(first.z1, second.z1) - max(first.z, second.z) > EPS
        return (
            ((abs(first.x1 - second.x) <= EPS or abs(second.x1 - first.x) <= EPS) and overlap_y and overlap_z)
            or ((abs(first.y1 - second.y) <= EPS or abs(second.y1 - first.y) <= EPS) and overlap_x and overlap_z)
            or ((abs(first.z1 - second.z) <= EPS or abs(second.z1 - first.z) <= EPS) and overlap_x and overlap_y)
        )

    def solve(self) -> ALNSResult:
        started = perf_counter()
        current = self.build_initial_solution()
        self._deadline = (
            started + self.config.time_limit_seconds
            if self.config.time_limit_seconds is not None
            else None
        )
        current_value = self.evaluator.evaluate(current)
        initial_value = current_value
        best, best_value = current.clone(), current_value
        temperature = max(EPS, current_value.value * self.config.start_temperature_factor)

        destroy_names = tuple(self.destroy_operators)
        repair_names = tuple(self.repair_operators)
        destroy_weights = {name: 1.0 for name in destroy_names}
        repair_weights = {name: 1.0 for name in repair_names}
        scores_d = {name: 0.0 for name in destroy_names}
        scores_r = {name: 0.0 for name in repair_names}
        uses_d = {name: 0 for name in destroy_names}
        uses_r = {name: 0 for name in repair_names}
        log: list[dict] = []
        completed = 0
        no_improvement_iterations = 0

        for iteration in range(1, self.config.max_iterations + 1):
            if (
                self.config.time_limit_seconds is not None
                and perf_counter() - started >= self.config.time_limit_seconds
            ):
                break
            completed = iteration
            destroy_name = self._roulette(destroy_weights)
            repair_name = self._roulette(repair_weights)
            uses_d[destroy_name] += 1
            uses_r[repair_name] += 1
            candidate = current.clone()
            try:
                removed = self.destroy_operators[destroy_name](candidate, current_value)
                self.repair_operators[repair_name](candidate, removed)
            except _DeadlineReached:
                completed -= 1
                break
            candidate.bins = [bin_ for bin_ in candidate.bins if bin_.placements]
            problems = validate_topology(candidate)
            improved_best = False
            if problems:
                accepted = False
                candidate_value = None
            else:
                self._assert_complete(candidate)
                candidate_value = self.evaluator.evaluate(candidate)
                delta = candidate_value.value - current_value.value
                accepted = delta < -EPS or (
                    temperature > EPS and self.rng.random() < math.exp(-max(0.0, delta) / temperature)
                )
                if accepted:
                    current, current_value = candidate, candidate_value
                    if candidate_value.value < best_value.value - EPS:
                        best, best_value = candidate.clone(), candidate_value
                        improved_best = True
                        reward = self.config.score_global_best
                    elif delta < -EPS:
                        reward = self.config.score_improved
                    else:
                        reward = self.config.score_accepted
                    scores_d[destroy_name] += reward
                    scores_r[repair_name] += reward

            if iteration % self.config.segment_length == 0:
                self._update_weights(destroy_weights, scores_d, uses_d)
                self._update_weights(repair_weights, scores_r, uses_r)
            no_improvement_iterations = 0 if improved_best else no_improvement_iterations + 1
            temperature *= self.config.cooling_rate
            if iteration == 1 or iteration % self.config.log_every == 0:
                log.append(
                    {
                        "iteration": iteration,
                        "elapsed_seconds": round(perf_counter() - started, 6),
                        "initial_f": initial_value.value,
                        "initial_eta": initial_value.eta,
                        "initial_volume_hours": initial_value.volume_hours,
                        "destroy": destroy_name,
                        "repair": repair_name,
                        "removed_items": sum(len(unit.items) for unit in removed),
                        "removed_units": len(removed),
                        "accepted": accepted,
                        "candidate_support_violations": len(problems),
                        "candidate_f": candidate_value.value if candidate_value else None,
                        "candidate_eta": candidate_value.eta if candidate_value else None,
                        "candidate_volume_hours": candidate_value.volume_hours if candidate_value else None,
                        "current_f": current_value.value,
                        "current_eta": current_value.eta,
                        "current_volume_hours": current_value.volume_hours,
                        "best_f": best_value.value,
                        "best_eta": best_value.eta,
                        "best_volume_hours": best_value.volume_hours,
                        "temperature": temperature,
                        "arrival_solver_calls": self.evaluator.arrival_solver.calls,
                        "arrival_cache_hits": self.evaluator.arrival_solver.cache_hits,
                        "no_improvement_iterations": no_improvement_iterations,
                    }
                )
            if (
                self.config.no_improvement_limit is not None
                and no_improvement_iterations >= self.config.no_improvement_limit
            ):
                break

        final_problems = validate_topology(best)
        if final_problems:
            raise AssertionError(f"best topology is invalid: {final_problems[:3]}")
        self._assert_complete(best)
        # Re-evaluate so that returned seal times and shared type dates match the final topology.
        best_value = self.evaluator.evaluate(best)
        solver = self.evaluator.arrival_solver
        self._deadline = None
        return ALNSResult(
            best,
            best_value,
            initial_value,
            tuple(log),
            destroy_weights,
            repair_weights,
            perf_counter() - started,
            completed,
            len(final_problems),
            solver.calls,
            solver.cache_hits,
            solver.total_seconds,
        )

    def _check_deadline(self) -> None:
        if self._deadline is not None and perf_counter() >= self._deadline:
            raise _DeadlineReached

    def _assert_complete(self, topology: Topology) -> None:
        actual = sorted(item.item_id for item in topology.items)
        expected = sorted(self.item_by_id)
        if actual != expected:
            raise AssertionError("topology must contain every item exactly once")

    def _roulette(self, weights: Mapping[str, float]) -> str:
        total = sum(weights.values())
        draw = self.rng.random() * total
        cumulative = 0.0
        for name, weight in weights.items():
            cumulative += weight
            if draw <= cumulative:
                return name
        return next(reversed(weights))

    def _update_weights(
        self, weights: dict[str, float], scores: dict[str, float], uses: dict[str, int]
    ) -> None:
        reaction = self.config.reaction_factor
        for name in weights:
            if uses[name]:
                weights[name] = (1.0 - reaction) * weights[name] + reaction * (
                    scores[name] / uses[name]
                )
            scores[name] = 0.0
            uses[name] = 0

    def _remove_bin_count(self, topology: Topology) -> int:
        return min(
            len(topology.bins),
            max(1, math.ceil(self.config.destroy_fraction * len(topology.bins))),
        )

    def _remove_bins(
        self, topology: Topology, selected_bin_ids: Iterable[str]
    ) -> list[RepairUnit]:
        selected = set(selected_bin_ids)
        removed: list[RepairUnit] = []
        for bin_ in topology.bins:
            if bin_.bin_id not in selected:
                continue
            blocks: dict[str, list[Placement]] = {}
            for placement in bin_.placements:
                if placement.block_id is None:
                    removed.append(RepairUnit((placement.item,)))
                else:
                    blocks.setdefault(placement.block_id, []).append(placement)
            removed.extend(
                RepairUnit(
                    tuple(p.item for p in sorted(placements, key=lambda p: p.item.item_id)),
                    block_id,
                    self._relative_layout(placements),
                )
                for block_id, placements in blocks.items()
            )
        topology.bins = [bin_ for bin_ in topology.bins if bin_.bin_id not in selected]
        return sorted(removed, key=lambda unit: unit.unit_id)

    @staticmethod
    def _relative_layout(placements: Sequence[Placement]) -> tuple[Placement, ...]:
        x0 = min(p.x for p in placements)
        y0 = min(p.y for p in placements)
        z0 = min(p.z for p in placements)
        return tuple(
            replace(p, x=p.x - x0, y=p.y - y0, z=p.z - z0)
            for p in sorted(placements, key=lambda p: p.item.item_id)
        )

    def _remove_items(self, topology: Topology, selected_ids: Iterable[str]) -> list[PackingItem]:
        selected = set(selected_ids)
        removed_ids: set[str] = set()
        for bin_ in topology.bins:
            support_items = [_support_placement(bin_.bin_id, p) for p in bin_.placements]
            result = cascade_remove_unsupported(support_items, selected)
            cascade_ids = {placement.item_id for placement in result.removed}
            if cascade_ids:
                removed_ids.update(cascade_ids)
                bin_.placements = [
                    placement
                    for placement in bin_.placements
                    if placement.item.item_id not in cascade_ids
                ]
        topology.bins = [bin_ for bin_ in topology.bins if bin_.placements]
        return [self.item_by_id[item_id] for item_id in sorted(removed_ids)]

    def _destroy_random(self, topology: Topology, _: ObjectiveValue) -> list[RepairUnit]:
        selected = self.rng.sample(topology.bins, self._remove_bin_count(topology))
        return self._remove_bins(topology, [bin_.bin_id for bin_ in selected])

    def _destroy_low_utilization(
        self, topology: Topology, _: ObjectiveValue
    ) -> list[RepairUnit]:
        selected = sorted(
            topology.bins, key=lambda candidate: (candidate.utilization, candidate.bin_id)
        )[: self._remove_bin_count(topology)]
        return self._remove_bins(topology, [bin_.bin_id for bin_ in selected])

    def _destroy_volume_hour_bottleneck(
        self, topology: Topology, value: ObjectiveValue
    ) -> list[RepairUnit]:
        def contribution(bin_: PackingBin) -> float:
            return sum(
                item.volume_m3 * value.arrival.item_waits_h[item.item_id] for item in bin_.items
            )

        selected = sorted(
            topology.bins, key=lambda bin_: (-contribution(bin_), bin_.bin_id)
        )[: self._remove_bin_count(topology)]
        return self._remove_bins(topology, [bin_.bin_id for bin_ in selected])

    def _destroy_loading_block_disassembly(
        self, topology: Topology, _: ObjectiveValue
    ) -> list[RepairUnit]:
        selected_bins = self.rng.sample(topology.bins, self._remove_bin_count(topology))
        selected_ids = {bin_.bin_id for bin_ in selected_bins}
        removed = [
            RepairUnit((placement.item,))
            for bin_ in topology.bins
            if bin_.bin_id in selected_ids
            for placement in bin_.placements
        ]
        topology.bins = [bin_ for bin_ in topology.bins if bin_.bin_id not in selected_ids]
        return sorted(removed, key=lambda unit: unit.unit_id)

    def _destroy_type_correlation(
        self, topology: Topology, _: ObjectiveValue
    ) -> list[RepairUnit]:
        seed = self.rng.choice(topology.bins)
        seed_types = {item.part_id for item in seed.items}
        seed_midpoint = sum(
            (item.arrival_dates_h[0] + item.arrival_dates_h[-1]) / 2.0 for item in seed.items
        ) / len(seed.items)
        global_dates = [day for item in topology.items for day in item.arrival_dates_h]
        span = max(global_dates) - min(global_dates) or 1

        def relatedness(bin_: PackingBin) -> tuple[int, float, float, float, str]:
            types = {item.part_id for item in bin_.items}
            type_distance = 1.0 - len(types & seed_types) / len(types | seed_types)
            midpoint = sum(
                (item.arrival_dates_h[0] + item.arrival_dates_h[-1]) / 2.0
                for item in bin_.items
            ) / len(bin_.items)
            return (
                0 if bin_.bin_id == seed.bin_id else 1,
                type_distance,
                abs(midpoint - seed_midpoint) / span,
                abs(bin_.utilization - seed.utilization),
                bin_.bin_id,
            )

        selected = sorted(topology.bins, key=relatedness)[: self._remove_bin_count(topology)]
        return self._remove_bins(topology, [bin_.bin_id for bin_ in selected])

    def _insertion_options(
        self,
        topology: Topology,
        item: PackingItem,
        new_container_types: Sequence[ContainerType] | None = None,
    ) -> list[tuple[float, Topology, ObjectiveValue]]:
        return self._unit_insertion_options(
            topology, RepairUnit((item,)), new_container_types
        )

    @staticmethod
    def _place_unit(bin_: PackingBin, unit: RepairUnit) -> bool:
        if unit.relative_layout:
            if (
                bin_.used_weight_kg + sum(item.weight_kg for item in unit.items)
                > bin_.container_type.max_weight_kg + EPS
            ):
                return False
            candidates: list[tuple[tuple[float, float, float], list[Placement]]] = []
            for x, y, z in _candidate_coordinates(bin_):
                translated = [
                    replace(p, x=p.x + x, y=p.y + y, z=p.z + z)
                    for p in unit.relative_layout
                ]
                container = bin_.container_type
                if any(
                    p.x1 > container.length + EPS
                    or p.y1 > container.width + EPS
                    or p.z1 > container.height + EPS
                    or any(_overlaps(p, existing) for existing in bin_.placements)
                    for p in translated
                ):
                    continue
                combined = [
                    *(_support_placement(bin_.bin_id, p) for p in bin_.placements),
                    *(_support_placement(bin_.bin_id, p) for p in translated),
                ]
                if validate_layout(combined):
                    continue
                score = (
                    max(p.z1 for p in translated),
                    max(p.y1 for p in translated),
                    max(p.x1 for p in translated),
                )
                candidates.append((score, translated))
            if not candidates:
                return False
            bin_.placements.extend(min(candidates, key=lambda value: value[0])[1])
            return True
        for item in unit.items:
            placement = _best_geometric_placement(bin_, item)
            if placement is None:
                return False
            bin_.placements.append(replace(placement, block_id=unit.block_id))
        return True

    def _unit_insertion_options(
        self,
        topology: Topology,
        unit: RepairUnit,
        new_container_types: Sequence[ContainerType] | None = None,
    ) -> list[tuple[float, Topology, ObjectiveValue]]:
        options: list[tuple[float, Topology, ObjectiveValue]] = []
        for index, _ in enumerate(topology.bins):
            self._check_deadline()
            candidate = topology.clone()
            if not self._place_unit(candidate.bins[index], unit):
                continue
            value = self.evaluator.evaluate(candidate)
            options.append((value.value, candidate, value))
        for container_type in new_container_types or self.container_types:
            self._check_deadline()
            new_bin = PackingBin(self._next_bin_id(topology), container_type)
            if not self._place_unit(new_bin, unit):
                continue
            candidate = topology.clone()
            candidate.bins.append(new_bin)
            value = self.evaluator.evaluate(candidate)
            options.append((value.value, candidate, value))
        return sorted(options, key=lambda option: (option[0], len(option[1].bins)))

    @staticmethod
    def _next_bin_id(topology: Topology) -> str:
        used = {bin_.bin_id for bin_ in topology.bins}
        number = 1
        while f"B{number}" in used:
            number += 1
        return f"B{number}"

    def _insert_best(self, topology: Topology, item: PackingItem) -> None:
        options = self._insertion_options(topology, item)
        if not options:
            raise ValueError(f"item {item.item_id} fits no feasible container placement")
        topology.bins = options[0][1].bins

    def _insert_best_unit(self, topology: Topology, unit: RepairUnit) -> None:
        options = self._unit_insertion_options(topology, unit)
        if not options:
            raise ValueError(f"repair unit {unit.unit_id} has no feasible placement")
        topology.bins = options[0][1].bins

    def _insert_initial(self, topology: Topology, item: PackingItem) -> None:
        feasible_types = []
        for container_type in self.container_types:
            empty = PackingBin(self._next_bin_id(topology), container_type)
            if _best_geometric_placement(empty, item) is not None:
                feasible_types.append(container_type)
        if not feasible_types:
            raise ValueError(f"item {item.item_id} fits no container type")
        selected_type = self.initial_rng.choice(feasible_types)
        options = self._insertion_options(topology, item, (selected_type,))
        if not options:
            raise ValueError(f"item {item.item_id} has no feasible initial placement")
        topology.bins = options[0][1].bins

    @staticmethod
    def _as_units(removed: Sequence[RepairUnit | PackingItem]) -> list[RepairUnit]:
        return [value if isinstance(value, RepairUnit) else RepairUnit((value,)) for value in removed]

    def _space_options(self, topology: Topology, unit: RepairUnit) -> list[tuple[float, Topology]]:
        options: list[tuple[float, Topology]] = []
        for index, _ in enumerate(topology.bins):
            self._check_deadline()
            candidate = topology.clone()
            if not self._place_unit(candidate.bins[index], unit):
                continue
            options.append((1.0 - candidate.eta, candidate))
        for container_type in self.container_types:
            self._check_deadline()
            new_bin = PackingBin(self._next_bin_id(topology), container_type)
            if not self._place_unit(new_bin, unit):
                continue
            candidate = topology.clone()
            candidate.bins.append(new_bin)
            options.append((1.0 - candidate.eta, candidate))
        return sorted(options, key=lambda option: (option[0], len(option[1].bins)))

    def _repair_exact_greedy(
        self, topology: Topology, removed: list[RepairUnit] | list[PackingItem]
    ) -> None:
        for unit in sorted(
            self._as_units(removed), key=lambda candidate: (-candidate.volume_m3, candidate.unit_id)
        ):
            self._check_deadline()
            self._insert_best_unit(topology, unit)

    def _repair_low_utilization_insertion(
        self, topology: Topology, removed: list[RepairUnit] | list[PackingItem]
    ) -> None:
        for unit in sorted(
            self._as_units(removed), key=lambda value: (-value.volume_m3, value.unit_id)
        ):
            self._check_deadline()
            for bin_ in sorted(topology.bins, key=lambda value: (value.utilization, value.bin_id)):
                if self._place_unit(bin_, unit):
                    break
            else:
                options = self._space_options(topology, unit)
                if not options:
                    raise ValueError(f"repair unit {unit.unit_id} has no spatial insertion option")
                topology.bins = options[0][1].bins

    def _repair_type_aware_exact(
        self, topology: Topology, removed: list[RepairUnit] | list[PackingItem]
    ) -> None:
        units = self._as_units(removed)
        counts: dict[str, int] = {}
        for unit in units:
            for item in unit.items:
                counts[item.part_id] = counts.get(item.part_id, 0) + 1
        ordered = sorted(
            units,
            key=lambda unit: (
                -max(counts[item.part_id] for item in unit.items),
                unit.items[0].part_id,
                -unit.volume_m3,
                unit.unit_id,
            ),
        )
        for unit in ordered:
            self._check_deadline()
            self._insert_best_unit(topology, unit)

    @staticmethod
    def _spatiotemporal_order(item: PackingItem) -> tuple[float, float, str, str]:
        exposure = item.volume_m3 * (item.arrival_dates_h[-1] - item.arrival_dates_h[0])
        return -exposure, -item.volume_m3, item.part_id, item.item_id

    @staticmethod
    def _unit_spatiotemporal_order(unit: RepairUnit) -> tuple[float, float, str]:
        exposure = sum(
            item.volume_m3 * (item.arrival_dates_h[-1] - item.arrival_dates_h[0])
            for item in unit.items
        )
        return -exposure, -unit.volume_m3, unit.unit_id

    def _repair_spatiotemporal_greedy(
        self, topology: Topology, removed: list[RepairUnit] | list[PackingItem]
    ) -> None:
        for unit in sorted(self._as_units(removed), key=self._unit_spatiotemporal_order):
            self._check_deadline()
            self._insert_best_unit(topology, unit)

    def _repair_beam_search(
        self, topology: Topology, removed: list[RepairUnit] | list[PackingItem]
    ) -> None:
        units = self._as_units(removed)
        if not units:
            return
        states: list[tuple[Topology, tuple[RepairUnit, ...], ObjectiveValue]] = [
            (topology.clone(), tuple(units), self.evaluator.evaluate(topology))
        ]
        while states[0][1]:
            self._check_deadline()
            expansions: list[
                tuple[tuple[float, int, str, int], Topology, tuple[PackingItem, ...], ObjectiveValue]
            ] = []
            serial = 0
            for state_topology, pending, _ in states:
                local = []
                shortlist = sorted(pending, key=self._unit_spatiotemporal_order)[
                    : self.config.beam_candidate_count
                ]
                for unit in shortlist:
                    for _, candidate, value in self._unit_insertion_options(state_topology, unit):
                        remaining = list(pending)
                        remaining.remove(unit)
                        local.append(
                            (
                                (value.value, len(candidate.bins), unit.unit_id, serial),
                                candidate,
                                tuple(remaining),
                                value,
                            )
                        )
                        serial += 1
                local.sort(key=lambda row: row[0])
                expansions.extend(local[: self.config.beam_candidate_count])
            if not expansions:
                raise ValueError("beam search found no feasible insertion")
            expansions.sort(key=lambda row: row[0])
            states = [
                (candidate, remaining, value)
                for _, candidate, remaining, value in expansions[: self.config.beam_width]
            ]
        topology.bins = states[0][0].bins


def solve_single_stage(
    items: Sequence[PackingItem],
    container_types: Sequence[ContainerType],
    config: ALNSConfig | None = None,
) -> ALNSResult:
    return SingleStageALNS(items, container_types, config).solve()
