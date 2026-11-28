"""Evaluate timing policies on paired batches drawn from timing inputs."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import beta as beta_distribution

from core import execute, replay, scores, starts
from vendor_inverse import tolerance_index
from .prepare import write_result


def positive_vector(values):
    vector = np.asarray(values, dtype=float)
    if vector.ndim != 1 or not vector.size or not np.all(np.isfinite(vector) & (vector > 0)):
        raise ValueError("Timing pools must be nonempty vectors of positive finite values.")
    return vector


def timing_pools(data, name):
    if not data[name]:
        raise ValueError(f"At least one timing pool is required in {name}.")
    return [positive_vector(values) for values in data[name].values()]


def draw_services(rng, pools, groups):
    actual = np.empty(groups.shape)
    nominal = np.empty(groups.shape)
    upper = np.empty(groups.shape)
    for group, values in enumerate(pools):
        mask = groups == group
        nominal[mask] = np.median(values)
        actual[mask] = rng.choice(values, size=mask.sum())
        upper[mask] = values.max()
    return actual, nominal, upper


def robot_batch(processing, services, seed, count, jobs):
    rng = np.random.default_rng(seed)
    shape = (count, jobs)
    protocol = rng.integers(0, len(processing), shape)
    route = rng.integers(0, len(services), shape)
    duration, prediction = np.empty(shape), np.empty(shape)
    for group, values in enumerate(processing):
        mask = protocol == group
        duration[mask] = rng.choice(values, size=mask.sum())
        prediction[mask] = np.median(values)
    motion, nominal, slots = draw_services(rng, services, route)
    return prediction, duration, nominal, motion, slots


def reservation_plans(nominal, slots, services):
    medians = np.array([np.median(values) for values in services])
    catalog_slot = max(values.max() for values in services)
    return {
        "route_nominal": nominal,
        "batch_max_nominal": np.broadcast_to(nominal.max(axis=1, keepdims=True), nominal.shape),
        "catalog_max_nominal": np.full_like(nominal, medians.max()),
        "route_paced": slots,
        "batch_max_paced": np.broadcast_to(slots.max(axis=1, keepdims=True), slots.shape),
        "catalog_max_paced": np.full_like(slots, catalog_slot),
        "catalog_mean": np.full_like(nominal, medians.mean()),
    }


def evaluate(prediction, duration, plan, service, margin, limit):
    launch = starts(prediction, margin, plan, limit)
    cycle, dwell, _, pickup = execute(duration, launch, service)
    count = len(cycle)
    unsafe = int(np.count_nonzero(dwell.max(axis=1) > limit + 1e-8))
    for i in {0, count // 2, count - 1}:
        replay_cycle, replay_dwell, replay_pickup = replay(duration[i], launch[i], service[i])
        np.testing.assert_allclose(replay_cycle, cycle[i], rtol=0, atol=1e-7)
        np.testing.assert_allclose(replay_dwell, dwell[i], rtol=0, atol=1e-7)
        np.testing.assert_allclose(replay_pickup, pickup[i], rtol=0, atol=1e-7)
    row = {
        "margin": margin,
        "mean_cycle": float(cycle.mean()),
        "unsafe_batches": unsafe,
        "test_batches": count,
        "violation_rate": unsafe / count,
        "violation_interval_99": [
            0.0 if unsafe == 0 else float(beta_distribution.ppf(.005, unsafe, count - unsafe + 1)),
            1.0 if unsafe == count else float(beta_distribution.ppf(.995, unsafe + 1, count - unsafe)),
        ],
    }
    return row, cycle, pickup


def rank_margin(values, rank):
    return float(np.partition(values, rank - 1)[rank - 1])


def robot_test(data, config):
    processing = timing_pools(data, "processing_pools")
    services = timing_pools(data, "service_pools")
    pm, dm, nm, _, tm = robot_batch(
        processing, services, config.calibration_seed, config.calibration_batches, config.jobs,
    )
    pt, dt, nt, motion, tt = robot_batch(
        processing, services, config.test_seed, config.test_batches, config.jobs,
    )
    calibration = reservation_plans(nm, tm, services)
    test = reservation_plans(nt, tt, services)
    rank, bound = tolerance_index(len(dm), config.target_risk, config.failure_probability)
    rows = []
    for policy, cal_plan in calibration.items():
        values = scores(pm, dm, cal_plan, config.limit)["exact"]
        margin = rank_margin(values, rank)
        paced = policy.endswith("_paced")
        execution_service = test[policy] if paced else nt
        row, _, pickup = evaluate(pt, dt, test[policy], execution_service, margin, config.limit)
        row.update(
            policy=policy,
            calibration_rank=rank,
            calibration_failure_bound=bound,
            matched_service_model=bool(paced or policy == "route_nominal"),
        )
        if paced:
            row["mean_motion_finish"] = float(np.mean(pickup[:, -1] + motion[:, -1]))
            row["mean_reserved_padding"] = float(np.sum(execution_service - motion, axis=1).mean())
        rows.append(row)
    return rows


def thermal_batch(services, cooling, lower, upper, seed, count, jobs):
    rng = np.random.default_rng(seed)
    shape = (count, jobs)
    temperature = rng.uniform(lower, upper, shape)
    rates = positive_vector(cooling["cooling_rates"])
    rate = rng.integers(0, len(rates), shape)
    phase = rng.uniform(0, 1, shape)
    ambient = float(cooling["ambient_temperature"])
    threshold = float(cooling["threshold_temperature"])
    confirmation = float(cooling["confirmation_seconds"])
    route = rng.integers(0, len(services), shape)
    motion, _, service = draw_services(rng, services, route)
    feature = np.log((temperature - ambient) / (threshold - ambient))
    base = feature / rates[rate] + confirmation
    return feature, phase, base, service, motion


def feature_matrix(value, predictor):
    if predictor == "physical_contrast":
        return value[..., None]
    return np.stack([value, value**2, value**3], axis=-1)


def fit_predictor(feature, duration, predictor):
    if predictor == "state_blind":
        return np.empty(0), float(duration.mean())
    f = feature_matrix(feature, predictor)
    x = (f - f.mean(axis=1, keepdims=True)).reshape(-1, f.shape[-1])
    y = (duration - duration.mean(axis=1, keepdims=True)).ravel()
    ridge = 0.0 if predictor == "physical_contrast" else .001
    coefficients = np.linalg.solve(x.T @ x + ridge * np.eye(x.shape[1]), x.T @ y)
    offset = float(np.mean(duration - np.einsum("bif,f->bi", f, coefficients)))
    return coefficients, offset


def predict(feature, model, predictor):
    coefficients, offset = model
    if predictor == "state_blind":
        return np.full_like(feature, offset)
    return np.einsum("bif,f->bi", feature_matrix(feature, predictor), coefficients) + offset


def thermal_test(data, cooling, config):
    temperatures = (
        cooling["ambient_temperature"], cooling["threshold_temperature"],
        config.lower_temperature, config.upper_temperature,
    )
    intervals = (cooling["confirmation_seconds"], config.poll_period)
    if not np.all(np.isfinite(temperatures + intervals)) or not (
        cooling["ambient_temperature"] < cooling["threshold_temperature"]
        < config.lower_temperature < config.upper_temperature
        and cooling["confirmation_seconds"] >= 0
        and config.poll_period >= 0
    ):
        raise ValueError("Check temperature limits, confirmation time and polling period.")
    services = timing_pools(data, "service_pools")
    splits = [
        (config.training_seed, config.training_batches),
        (config.calibration_seed, config.calibration_batches),
        (config.test_seed, config.test_batches),
    ]
    batches = [
        thermal_batch(services, cooling, config.lower_temperature, config.upper_temperature,
                      seed, count, config.jobs)
        for seed, count in splits
    ]
    train, cal, test = batches
    train_time, cal_time, test_time = [
        base + config.poll_period * phase for _, phase, base, _, _ in batches
    ]
    model = fit_predictor(train[0], train_time, config.predictor)
    pm = predict(cal[0], model, config.predictor)
    pt = predict(test[0], model, config.predictor)
    if np.any(pm <= 0) or np.any(pt <= 0):
        raise ValueError("The fitted predictor returned a nonpositive time.")
    rank, bound = tolerance_index(len(cal_time), config.target_risk, config.failure_probability)
    cal_scores = scores(pm, cal_time, cal[3], config.limit)
    rows, cycles = [], {}
    for score, values in cal_scores.items():
        margin = rank_margin(values, rank)
        row, cycle, pickup = evaluate(pt, test_time, test[3], test[3], margin, config.limit)
        row.update(
            score=score,
            predictor=config.predictor,
            calibration_rank=rank,
            calibration_failure_bound=bound,
            mean_motion_finish=float(np.mean(pickup[:, -1] + test[4][:, -1])),
            mean_reserved_padding=float(np.sum(test[3] - test[4], axis=1).mean()),
        )
        rows.append(row)
        cycles[score] = cycle
    if np.any(cycles["exact"] > cycles["directed_range"] + 1e-7) or np.any(
        cycles["directed_range"] > cycles["symmetric_range"] + 1e-7
    ):
        raise AssertionError("The paired cycle times violate score ordering.")
    return rows


def add_controls(parser):
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--calibration-batches", type=int, default=250)
    parser.add_argument("--test-batches", type=int, default=200)
    parser.add_argument("--calibration-seed", type=int, default=2)
    parser.add_argument("--test-seed", type=int, default=3)
    parser.add_argument("--target-risk", type=float, default=.05)
    parser.add_argument("--failure-probability", type=float, default=.01)
    parser.add_argument("--limit", type=float, required=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def smoke(output_dir):
    pools = {
        "processing_pools": {"short": [6.0, 6.4, 6.8], "long": [9.0, 9.2, 9.8]},
        "service_pools": {"near": [1.1, 1.2, 1.3], "far": [1.6, 1.9, 2.1]},
    }
    cooling = {
        "cooling_rates": [.07, .08, .09],
        "ambient_temperature": 18.0,
        "threshold_temperature": 35.0,
        "confirmation_seconds": 4.0,
    }
    config = SimpleNamespace(
        jobs=3, calibration_batches=160, test_batches=80, training_batches=100,
        training_seed=1, calibration_seed=2, test_seed=3, limit=1.5,
        target_risk=.05, failure_probability=.01, lower_temperature=38.0,
        upper_temperature=43.0, poll_period=1.0, predictor="physical_contrast",
    )
    write_result(output_dir, "trace-smoke.json", {
        "data": "synthetic",
        "robot": robot_test(pools, config),
        "thermal": thermal_test(pools, cooling, config),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    synthetic = modes.add_parser("smoke", help="Run both experiments on synthetic timing pools.")
    synthetic.add_argument("--output-dir", type=Path, required=True)
    for mode in ("robot", "thermal"):
        case = modes.add_parser(mode)
        case.add_argument("--pools", type=Path, required=True)
        case.add_argument("--output-dir", type=Path, required=True)
        add_controls(case)
        if mode == "thermal":
            case.add_argument("--cooling", type=Path, required=True)
            case.add_argument("--lower-temperature", type=float, required=True)
            case.add_argument("--upper-temperature", type=float, required=True)
            case.add_argument("--poll-period", type=float, required=True)
            case.add_argument("--training-batches", type=int, default=250)
            case.add_argument("--training-seed", type=int, default=1)
            case.add_argument("--predictor", default="physical_contrast",
                              choices=("physical_contrast", "polynomial_contrast", "state_blind"))
    args = parser.parse_args()
    if args.mode == "smoke":
        smoke(args.output_dir)
        return
    if (args.jobs < 2 or min(args.calibration_batches, args.test_batches) < 2
            or not 0 < args.target_risk < 1 or not 0 < args.failure_probability < 1
            or not np.isfinite(args.limit) or args.limit <= 0):
        parser.error("Check batch counts, risk probabilities and the waiting-time limit.")
    seeds = [args.calibration_seed, args.test_seed]
    if args.mode == "thermal":
        seeds.append(args.training_seed)
        if args.training_batches < 2:
            parser.error("At least two training batches are required.")
    if min(seeds) < 0 or len(set(seeds)) != len(seeds):
        parser.error("Use distinct nonnegative seeds for different data splits.")
    pools = read_json(args.pools)
    rows = robot_test(pools, args) if args.mode == "robot" else thermal_test(
        pools, read_json(args.cooling), args,
    )
    settings = {key: value for key, value in vars(args).items() if not isinstance(value, Path)}
    write_result(args.output_dir, f"{args.mode}-summary.json", {"settings": settings, "policies": rows})


if __name__ == "__main__":
    main()
