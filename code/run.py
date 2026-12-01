
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from alns import ALNSConfig, ContainerType, PackingItem, validate_problem, validate_topology
from proposed_alns import solve_proposed


ROOT = Path(__file__).resolve().parent.parent
INSTANCE_NAMES = tuple(f"{group}{number}" for group in "SML" for number in range(1, 6))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_inputs(instance: str) -> tuple[tuple[PackingItem, ...], tuple[ContainerType, ...]]:
    if instance == "case":
        item_file = ROOT / "data/case_study/items.csv"
        bin_file = ROOT / "data/case_study/bin_types.csv"
    elif instance in INSTANCE_NAMES:
        item_file = ROOT / "data/instances" / f"{instance}.csv"
        bin_file = ROOT / "data/bin_types.csv"
    else:
        raise ValueError(f"unknown instance: {instance}")
    items = tuple(
        PackingItem(
            row["item_id"], row["part_id"], float(row["length_mm"]),
            float(row["width_mm"]), float(row["height_mm"]), float(row["volume_m3"]),
            tuple(map(int, row["arrival_dates_h"].split("|"))), float(row["weight_kg"]),
            tuple(map(int, row["allowed_orientations"].split("|"))),
        ) for row in read_csv(item_file)
    )
    containers = tuple(
        ContainerType(
            row["code"], float(row["length_mm"]), float(row["width_mm"]),
            float(row["height_mm"]),
            float(row["max_weight_kg"]) if row["max_weight_kg"] else math.inf,
        ) for row in read_csv(bin_file)
    )
    validate_problem(items, containers)
    return items, containers


def run_one(instance: str, config: ALNSConfig, output: Path) -> dict:
    items, containers = load_inputs(instance)
    target = output / instance / f"lambda_{config.lambda_space:g}" / str(config.seed)
    target.mkdir(parents=True, exist_ok=False)
    result = solve_proposed(items, containers, config)
    actual_ids = Counter(item.item_id for item in result.topology.items)
    if actual_ids != Counter(item.item_id for item in items):
        raise AssertionError("solution does not contain each input item exactly once")
    problems = validate_topology(result.topology)
    if problems:
        raise AssertionError(problems)
    objective = result.objective
    row = {
        "instance": instance, "algorithm": "Proposed ALNS", "seed": config.seed,
        "lambda_space": config.lambda_space, "objective_f": objective.value,
        "utilization_eta": objective.eta, "volume_hours_h": objective.volume_hours,
        "normalized_volume_hours": objective.normalized_volume_hours,
        "box_count": len(result.topology.bins), "iterations": result.iterations,
        "runtime_seconds": result.elapsed_seconds, "feasible": True,
        "arrival_exact": objective.arrival.exact,
        "arrival_solver_calls": result.arrival_solver_calls,
        "arrival_cache_hits": result.arrival_cache_hits,
    }
    placements, bins = [], []
    for bin_ in result.topology.bins:
        seal = objective.arrival.seal_times_h[bin_.bin_id]
        bins.append({
            "bin_id": bin_.bin_id, "code": bin_.container_type.code,
            "rated_volume_m3": bin_.container_type.volume,
            "used_volume_m3": bin_.used_volume, "weight_kg": bin_.used_weight_kg,
            "seal_time_h": seal,
        })
        for p in bin_.placements:
            arrival = objective.arrival.type_arrivals_h[p.item.part_id]
            placements.append({
                "bin_id": bin_.bin_id, "item_id": p.item.item_id, "part_id": p.item.part_id,
                "x_mm": p.x, "y_mm": p.y, "z_mm": p.z,
                "length_mm": p.length, "width_mm": p.width, "height_mm": p.height,
                "orientation": p.orientation, "block_id": p.block_id,
                "arrival_h": arrival, "seal_h": seal, "wait_h": seal - arrival,
            })
    topology = asdict(result.topology)
    for bin_ in topology["bins"]:
        if not math.isfinite(bin_["container_type"]["max_weight_kg"]):
            bin_["container_type"]["max_weight_kg"] = None
    write_json(target / "solution.json", {
        "summary": row, "config": asdict(config), "topology": topology,
        "type_arrivals_h": objective.arrival.type_arrivals_h,
        "seal_times_h": objective.arrival.seal_times_h,
    })
    write_json(target / "summary.json", row)
    write_csv(target / "iteration_log.csv", list(result.log))
    write_csv(target / "placements.csv", placements)
    write_csv(target / "bins.csv", bins)
    print(f"{instance} seed={config.seed} lambda={config.lambda_space:g} "
          f"F={objective.value:.8f} eta={objective.eta:.6f} H={objective.volume_hours:.6f}", flush=True)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", nargs="+", default=["S1"], choices=(*INSTANCE_NAMES, "all", "case"))
    parser.add_argument("--seed", type=int, action="append", help="repeat to run several seeds")
    parser.add_argument("--all-seeds", action="store_true", help="use the ten paper seeds")
    parser.add_argument("--lambda-space", type=float, nargs="+", help="one or more space weights")
    parser.add_argument("--weight-grid", action="store_true", help="use all six paper weights")
    parser.add_argument("--iterations", type=int, help="override iteration cap for a quick check")
    parser.add_argument("--time-limit", type=float, help="override wall-clock cap in seconds")
    parser.add_argument("--output", type=Path, help="new result folder (must not already exist)")
    args = parser.parse_args()
    if args.seed and args.all_seeds:
        parser.error("choose --seed or --all-seeds")
    if args.lambda_space and args.weight_grid:
        parser.error("choose --lambda-space or --weight-grid")
    if args.time_limit is not None and args.time_limit <= 0:
        parser.error("--time-limit must be positive")
    if args.iterations is not None and args.iterations < 0:
        parser.error("--iterations must be non-negative")
    settings = json.loads((ROOT / "code/config.json").read_text(encoding="utf-8"))
    seeds = settings["paired_seeds"] if args.all_seeds else (args.seed or settings["paired_seeds"][:1])
    weights = settings["weight_grid"] if args.weight_grid else (args.lambda_space or [settings["alns"]["lambda_space"]])
    if any(not 0 <= weight <= 1 for weight in weights):
        parser.error("space weights must be between 0 and 1")
    instances = list(dict.fromkeys(name for value in args.instance for name in (INSTANCE_NAMES if value == "all" else [value])))
    if len(set(seeds)) != len(seeds) or len(set(weights)) != len(weights):
        parser.error("seeds and weights must not contain duplicates")
    output = args.output or ROOT / "results" / datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for instance in instances:
        for weight in weights:
            for seed in seeds:
                values = {**settings["alns"], "seed": seed, "lambda_space": weight}
                if args.iterations is not None:
                    values["max_iterations"] = args.iterations
                if args.time_limit is not None:
                    values["time_limit_seconds"] = args.time_limit
                rows.append(run_one(instance, ALNSConfig(**values), output))
                write_csv(output / "runs.csv", rows)
    print(f"Saved {len(rows)} run(s) to {output.resolve()}")


if __name__ == "__main__":
    main()
