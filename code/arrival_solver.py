
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from itertools import product
from math import isfinite
from time import perf_counter
from typing import Iterable, Mapping, Sequence


EPS = 1e-10


@dataclass(frozen=True)
class ArrivalItem:
    item_id: str
    part_id: str
    volume_m3: float
    arrival_dates_h: tuple[int, ...]


@dataclass(frozen=True)
class ArrivalSolution:
    volume_hours: float
    type_arrivals_h: dict[str, int]
    seal_times_h: dict[str, int]
    item_waits_h: dict[str, int]
    algorithm: str
    exact: bool
    solve_seconds: float


@dataclass(frozen=True)
class _Problem:
    bins: dict[str, tuple[ArrivalItem, ...]]
    dates: dict[str, tuple[int, ...]]
    type_volume: dict[str, float]
    bin_type_volume: dict[str, dict[str, float]]
    global_dates: tuple[int, ...]


def _normalise(topology: Mapping[str, Sequence[ArrivalItem]]) -> _Problem:
    bins: dict[str, tuple[ArrivalItem, ...]] = {}
    dates: dict[str, tuple[int, ...]] = {}
    type_volume: dict[str, float] = {}
    bin_type_volume: dict[str, dict[str, float]] = {}
    seen_items: set[str] = set()

    for bin_id, raw_items in topology.items():
        members = tuple(raw_items)
        if not members:
            continue
        if not str(bin_id):
            raise ValueError("bin_id must be non-empty")
        aggregates: dict[str, float] = {}
        for item in members:
            if not item.item_id or item.item_id in seen_items:
                raise ValueError(f"duplicate or empty item_id: {item.item_id!r}")
            seen_items.add(item.item_id)
            if not item.part_id:
                raise ValueError(f"item {item.item_id} has no part_id")
            if not isfinite(item.volume_m3) or item.volume_m3 <= 0:
                raise ValueError(f"item {item.item_id} has invalid volume")
            choices = tuple(sorted(set(item.arrival_dates_h)))
            if not choices:
                raise ValueError(f"type {item.part_id} has no arrival date")
            if any(isinstance(day, bool) or not isinstance(day, int) for day in choices):
                raise ValueError("arrival dates must be integer hours")
            prior = dates.setdefault(item.part_id, choices)
            if prior != choices:
                raise ValueError(f"inconsistent dates within type {item.part_id}")
            type_volume[item.part_id] = type_volume.get(item.part_id, 0.0) + item.volume_m3
            aggregates[item.part_id] = aggregates.get(item.part_id, 0.0) + item.volume_m3
        bins[str(bin_id)] = members
        bin_type_volume[str(bin_id)] = aggregates

    global_dates = tuple(sorted({day for choices in dates.values() for day in choices}))
    return _Problem(bins, dates, type_volume, bin_type_volume, global_dates)


def _indicator_node(
    part_id: str, choices: tuple[int, ...], threshold: int
) -> tuple[str, str, int] | int:
    """Return 1/0 or the closure node for [a_g >= threshold]."""
    if threshold <= choices[0]:
        return 1
    if threshold > choices[-1]:
        return 0
    rank = bisect_left(choices, threshold)
    return ("x", part_id, rank)


class _Dinic:
    def __init__(self, size: int):
        self.graph: list[list[list[float | int]]] = [[] for _ in range(size)]

    def add_edge(self, source: int, target: int, capacity: float) -> None:
        forward: list[float | int] = [target, capacity, len(self.graph[target])]
        reverse: list[float | int] = [source, 0.0, len(self.graph[source])]
        self.graph[source].append(forward)
        self.graph[target].append(reverse)

    def max_flow(self, source: int, sink: int) -> float:
        total = 0.0
        size = len(self.graph)
        while True:
            level = [-1] * size
            level[source] = 0
            queue = [source]
            for vertex in queue:
                for target, capacity, _ in self.graph[vertex]:
                    if capacity > EPS and level[int(target)] < 0:
                        level[int(target)] = level[vertex] + 1
                        queue.append(int(target))
            if level[sink] < 0:
                return total
            cursor = [0] * size

            def send(vertex: int, available: float) -> float:
                if vertex == sink:
                    return available
                while cursor[vertex] < len(self.graph[vertex]):
                    edge = self.graph[vertex][cursor[vertex]]
                    target, capacity, reverse = int(edge[0]), float(edge[1]), int(edge[2])
                    if capacity > EPS and level[target] == level[vertex] + 1:
                        pushed = send(target, min(available, capacity))
                        if pushed > EPS:
                            edge[1] = capacity - pushed
                            back = self.graph[target][reverse]
                            back[1] = float(back[1]) + pushed
                            return pushed
                    cursor[vertex] += 1
                return 0.0

            while True:
                pushed = send(source, float("inf"))
                if pushed <= EPS:
                    break
                total += pushed

    def reachable(self, source: int) -> set[int]:
        reached = {source}
        stack = [source]
        while stack:
            vertex = stack.pop()
            for target, capacity, _ in self.graph[vertex]:
                target = int(target)
                if capacity > EPS and target not in reached:
                    reached.add(target)
                    stack.append(target)
        return reached


def _minimum_weight_closure(
    coefficients: Mapping[tuple, float], implications: Iterable[tuple[tuple, tuple]]
) -> set[tuple]:
    nodes = set(coefficients)
    arcs = set(implications)
    for source, target in arcs:
        nodes.add(source)
        nodes.add(target)
    ordered = sorted(nodes, key=repr)
    index = {node: position for position, node in enumerate(ordered)}
    source, sink = len(ordered), len(ordered) + 1
    network = _Dinic(len(ordered) + 2)
    finite_capacity = sum(abs(coefficients.get(node, 0.0)) for node in ordered)
    infinity = 2.0 * finite_capacity + 1.0

    # Minimise c*x by maximising node profit -c over an implication-closed set.
    for node in ordered:
        profit = -coefficients.get(node, 0.0)
        if profit > EPS:
            network.add_edge(source, index[node], profit)
        elif profit < -EPS:
            network.add_edge(index[node], sink, -profit)
    for antecedent, consequent in arcs:
        network.add_edge(index[antecedent], index[consequent], infinity)
    network.max_flow(source, sink)
    reached = network.reachable(source)
    return {node for node in ordered if index[node] in reached}


def _solve_closure(problem: _Problem) -> dict[str, int]:
    if not problem.dates:
        return {}
    coefficients: dict[tuple, float] = {}
    implications: set[tuple[tuple, tuple]] = set()

    # A type selecting a later option implies selection of every earlier threshold.
    for part_id, choices in problem.dates.items():
        for rank in range(2, len(choices)):
            implications.add((("x", part_id, rank), ("x", part_id, rank - 1)))

    for earlier, threshold in zip(problem.global_dates, problem.global_dates[1:]):
        width = threshold - earlier
        type_indicators = {
            part_id: _indicator_node(part_id, choices, threshold)
            for part_id, choices in problem.dates.items()
        }
        for part_id, indicator in type_indicators.items():
            contribution = -width * problem.type_volume[part_id]
            if isinstance(indicator, tuple):
                coefficients[indicator] = coefficients.get(indicator, 0.0) + contribution

        for bin_id, type_volumes in problem.bin_type_volume.items():
            indicators = {type_indicators[part_id] for part_id in type_volumes}
            if 1 in indicators or indicators == {0}:
                continue  # Constant box-threshold terms do not affect the argmin.
            variables = {value for value in indicators if isinstance(value, tuple)}
            if not variables:
                continue
            seal_node = ("y", bin_id, threshold)
            bin_volume = sum(type_volumes.values())
            coefficients[seal_node] = coefficients.get(seal_node, 0.0) + width * bin_volume
            implications.update((variable, seal_node) for variable in variables)

    selected = _minimum_weight_closure(coefficients, implications)
    arrivals: dict[str, int] = {}
    for part_id, choices in problem.dates.items():
        rank = sum(("x", part_id, position) in selected for position in range(1, len(choices)))
        arrivals[part_id] = choices[rank]
    return arrivals


def _materialise(
    problem: _Problem,
    arrivals: Mapping[str, int],
    algorithm: str,
    exact: bool,
    started: float,
) -> ArrivalSolution:
    if set(arrivals) != set(problem.dates):
        raise ValueError("one arrival date is required for every type")
    for part_id, day in arrivals.items():
        if day not in problem.dates[part_id]:
            raise ValueError(f"date {day} is not allowed for type {part_id}")

    seal_times: dict[str, int] = {}
    item_waits: dict[str, int] = {}
    volume_hours = 0.0
    for bin_id, items in problem.bins.items():
        seal = max(arrivals[item.part_id] for item in items)
        seal_times[bin_id] = seal
        for item in items:
            wait = seal - arrivals[item.part_id]
            if wait < 0:
                raise AssertionError("negative waiting time")
            item_waits[item.item_id] = wait
            volume_hours += item.volume_m3 * wait
    return ArrivalSolution(
        volume_hours=volume_hours,
        type_arrivals_h=dict(arrivals),
        seal_times_h=seal_times,
        item_waits_h=item_waits,
        algorithm=algorithm,
        exact=exact,
        solve_seconds=perf_counter() - started,
    )


def solve_exact(topology: Mapping[str, Sequence[ArrivalItem]]) -> ArrivalSolution:
    """Solve the fixed-topology subproblem exactly by one minimum cut."""
    started = perf_counter()
    problem = _normalise(topology)
    arrivals = _solve_closure(problem)
    return _materialise(problem, arrivals, "minimum_weight_closure", True, started)


def solve_bruteforce(
    topology: Mapping[str, Sequence[ArrivalItem]], max_assignments: int = 1_000_000
) -> ArrivalSolution:
    """Independent exact oracle for unit tests and small pre-experiments only."""
    started = perf_counter()
    problem = _normalise(topology)
    types = sorted(problem.dates)
    combinations = 1
    for part_id in types:
        combinations *= len(problem.dates[part_id])
    if combinations > max_assignments:
        raise ValueError(f"{combinations} assignments exceed the oracle limit")

    best: ArrivalSolution | None = None
    for values in product(*(problem.dates[part_id] for part_id in types)):
        candidate = _materialise(
            problem, dict(zip(types, values)), "complete_enumeration", True, started
        )
        if best is None or candidate.volume_hours < best.volume_hours - EPS:
            best = candidate
    assert best is not None or not types
    return best or _materialise(problem, {}, "complete_enumeration", True, started)




class CachedArrivalSolver:
    """Exact solver with a topology-structure cache and timing counters."""

    def __init__(self) -> None:
        self._cache: dict[tuple, dict[str, int]] = {}
        self.calls = 0
        self.cache_hits = 0
        self.total_seconds = 0.0

    @staticmethod
    def _key(problem: _Problem) -> tuple:
        return (
            tuple(sorted(problem.dates.items())),
            tuple(
                (bin_id, tuple(sorted(type_volumes.items())))
                for bin_id, type_volumes in sorted(problem.bin_type_volume.items())
            ),
        )

    def solve(self, topology: Mapping[str, Sequence[ArrivalItem]]) -> ArrivalSolution:
        started = perf_counter()
        problem = _normalise(topology)
        key = self._key(problem)
        self.calls += 1
        if key in self._cache:
            self.cache_hits += 1
            arrivals = self._cache[key]
            algorithm = "minimum_weight_closure_cache_hit"
        else:
            arrivals = _solve_closure(problem)
            self._cache[key] = arrivals.copy()
            algorithm = "minimum_weight_closure"
        solution = _materialise(problem, arrivals, algorithm, True, started)
        self.total_seconds += solution.solve_seconds
        return solution
