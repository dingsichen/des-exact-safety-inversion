"""Measure offline inversion and online prediction and planning separately."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from vendor_inverse import last_unsafe_margin


def _starts_per_batch(prediction, margin, tau, delta):
    starts = np.zeros_like(prediction)
    for i in range(1, prediction.shape[1]):
        terms = starts[:, :i] + prediction[:, :i] - prediction[:, i:i+1]
        terms += margin[:, None] + (i - np.arange(i)) * tau - delta
        starts[:, i] = np.maximum(0.0, terms.max(axis=1))
    return starts


def _max_wait(duration, starts, tau):
    completion = duration + starts
    pickup = np.empty_like(completion)
    pickup[:, 0] = completion[:, 0]
    for i in range(1, completion.shape[1]):
        pickup[:, i] = np.maximum(completion[:, i], pickup[:, i-1] + tau)
    return (pickup - completion).max(axis=1)


def grid_score(prediction, duration, intervals=512, tau=2.0, delta=5.0):
    """Return a safe-tail score using a Lipschitz-certified uniform grid.

    Arrays have shape (batches, jobs), with at least two jobs. The
    directed residual range bounds each batch's search interval. The
    maximum wait is Lipschitz in the margin with constant jobs - 1.
    Each grid point covers the half interval on either side.
    """
    if intervals < 1:
        raise ValueError("intervals must be positive")
    batches, jobs = prediction.shape
    error = duration - prediction
    prefix = np.maximum.accumulate(error, axis=1)
    cap = np.maximum(0.0, np.max(prefix[:, :-1] - error[:, 1:], axis=1))
    spacing = cap / intervals
    half_spacing = spacing / 2
    threshold = np.zeros(batches)
    marked_any = np.zeros(batches, dtype=bool)
    for index in range(intervals + 1):
        margin = index * spacing
        starts = _starts_per_batch(prediction, margin, tau, delta)
        marked = _max_wait(duration, starts, tau) > delta - (jobs - 1) * half_spacing
        threshold = np.where(marked, margin + half_spacing, threshold)
        marked_any |= marked
    return np.where(marked_any, np.minimum(cap, threshold), 0.0)


def benchmark(prediction, duration, predict, online_batches, margin, *,
              tau=2.0, delta=5.0, intervals=(32, 128, 512),
              exact_repeats=3, warmup=20, samples=130):
    """Time one calibration group and a sequence of single-batch inputs.

    Offline times are wall-clock milliseconds for the entire calibration
    group. Each grid runs once. The exact time is the median of its
    repeats. Online times include the predictor callback and release-plan
    calculation for one batch. Loading inputs and models occurs before
    calling this function.
    """
    prediction = np.asarray(prediction, dtype=float)
    duration = np.asarray(duration, dtype=float)
    if (prediction.ndim != 2 or prediction.shape != duration.shape
            or prediction.shape[0] == 0 or prediction.shape[1] < 2):
        raise ValueError("calibration arrays must match and contain at least two jobs per batch")
    if (not np.all(np.isfinite(prediction)) or not np.all(np.isfinite(duration))
            or np.any(duration <= 0)):
        raise ValueError("calibration inputs must be finite with positive durations")
    if not np.all(np.isfinite((tau, delta, margin))) or tau <= 0 or min(delta, margin) < 0:
        raise ValueError("require positive service time and nonnegative wait limit and margin")
    if exact_repeats < 1 or warmup < 0 or samples < 1:
        raise ValueError("invalid timing repeat, warmup, or sample count")
    if len(online_batches) < warmup + samples:
        raise ValueError("too few online batches for the requested timing run")
    if not intervals or any(count < 1 for count in intervals):
        raise ValueError("provide positive grid interval counts")

    exact_seconds = []
    for _ in range(exact_repeats):
        begin = time.perf_counter()
        exact = last_unsafe_margin(prediction, duration, tau=tau, delta=delta)
        exact_seconds.append(time.perf_counter() - begin)
    exact_median = float(np.median(exact_seconds))

    grids = []
    for count in intervals:
        begin = time.perf_counter()
        grid = grid_score(prediction, duration, count, tau=tau, delta=delta)
        elapsed = time.perf_counter() - begin
        excess = grid - exact
        if np.min(excess) < -1e-8:
            raise RuntimeError("grid score fell below the exact score")
        grids.append({
            "intervals": count,
            "sampled_points": count + 1,
            "wall_ms": 1000 * elapsed,
            "grid_to_exact_time_ratio": elapsed / exact_median,
            "mean_margin_excess": float(np.mean(excess)),
        })

    timings = []
    margin_array = np.array([margin])
    for index, batch in enumerate(online_batches[:warmup + samples]):
        begin = time.perf_counter()
        estimate = predict(batch)
        if estimate.shape != (1, prediction.shape[1]):
            raise ValueError("online prediction must have shape (1, jobs)")
        _starts_per_batch(estimate, margin_array, tau, delta)
        elapsed = time.perf_counter() - begin
        if index >= warmup:
            timings.append(1000 * elapsed)

    return {
        "jobs": prediction.shape[1],
        "service_time": tau,
        "wait_limit": delta,
        "margin": margin,
        "offline": {
            "calibration_batches": prediction.shape[0],
            "exact_repeats": exact_repeats,
            "exact_median_wall_ms": 1000 * exact_median,
            "grid_runs_per_interval_count": 1,
            "grids": grids,
        },
        "online": {
            "warmup_batches": warmup,
            "measured_batches": samples,
            "mean_wall_ms_per_batch": float(np.mean(timings)),
            "p95_wall_ms_per_batch": float(np.quantile(timings, 0.95)),
        },
    }


def _load_model(folder, name):
    if name != "mlp":
        import joblib

        return joblib.load(folder / (name + ".joblib"))

    import os
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    from controlled.predictors import ContrastMLP

    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    record = torch.load(folder / (name + ".pt"), map_location="cpu", weights_only=False)
    model = ContrastMLP(record["configuration"]["seed"])
    model.mean = record["input_mean"]
    model.scale = record["input_scale"]
    model.output_scale = record["output_scale"]
    model.configuration = record["configuration"]
    model.device = "cuda" if torch.cuda.is_available() else "cpu"
    model.net = torch.nn.Sequential(
        torch.nn.Linear(len(model.mean), 64), torch.nn.SiLU(),
        torch.nn.Linear(64, 64), torch.nn.SiLU(), torch.nn.Linear(64, 1),
    ).to(model.device)
    model.net.load_state_dict(record["state"])
    model.net.eval()
    return model


def _case_inputs(folder, calibration_batches, online_batches, risk):
    from controlled.processes import Batch, cvd_time, model_names

    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    domain = summary["domain"]
    selected = summary["selected_predictor"]
    if selected not in model_names(domain):
        raise ValueError("unknown predictor in case summary")
    model = _load_model(folder, selected)
    with np.load(folder / "trajectories.npz") as arrays:
        prediction = arrays[selected + "_calibration_prediction"][:calibration_batches]
        duration = arrays["calibration_duration"][:calibration_batches]
        # Match the predictor's batch inference size when checking stored values.
        check_batches = max(512, online_batches)
        features = arrays["test_x"][:check_batches]
        truth = arrays["test_duration"][:check_batches]
        expected = arrays[selected + "_test_prediction"][:check_batches]
    recipe = 50 * features[..., 0]
    prior = cvd_time(features) if domain.startswith("cvd") else recipe.copy()
    data = Batch(features, truth, recipe, prior)
    np.testing.assert_allclose(model.predict(data), expected, rtol=0.0, atol=1e-7)
    cases = [
        Batch(features[i:i+1], truth[i:i+1], recipe[i:i+1], prior[i:i+1])
        for i in range(min(len(truth), online_batches))
    ]
    margin = summary["policies"][f"{selected}|{risk}|inverse"]["margin"]
    return prediction, duration, model.predict, cases, margin, {
        "source": "controlled_case",
        "domain": domain,
        "predictor": selected,
        "device": getattr(model, "device", "cpu"),
        "risk_target": risk,
    }


def _demo_inputs(jobs, calibration_batches, online_batches, seed):
    rng = np.random.default_rng(seed)
    prediction = rng.uniform(20.0, 70.0, (calibration_batches, jobs))
    duration = np.maximum(1.0, prediction + rng.normal(0.0, 3.0, prediction.shape))
    value = rng.uniform(20.0, 70.0, (online_batches, jobs))
    slope = rng.uniform(-1.0, 1.0, value.shape)
    features = np.stack((value, slope), axis=-1)

    def predict(batch):
        return batch[..., 0] + batch[..., 1]

    cases = [features[i:i+1] for i in range(online_batches)]
    return prediction, duration, predict, cases, 2.0, {
        "source": "synthetic_demo",
        "predictor": "sum_of_two_features",
        "device": "cpu",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", type=Path, help="local output from the controlled study")
    parser.add_argument("--risk", type=float, choices=(0.01, 0.05), default=0.01)
    parser.add_argument("--jobs", type=int, default=8, help="job count for the synthetic demo")
    parser.add_argument("--seed", type=int, default=6419, help="seed for the synthetic demo")
    parser.add_argument("--calibration-batches", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--samples", type=int, default=130)
    parser.add_argument("--intervals", type=int, nargs="+", default=[32, 128, 512])
    parser.add_argument("--output", type=Path, help="optional JSON output path")
    args = parser.parse_args()
    if args.jobs < 2 or args.calibration_batches < 1 or args.warmup < 0 or args.samples < 1:
        parser.error("require at least two jobs, positive batch counts, and nonnegative warmup")
    if any(count < 1 for count in args.intervals):
        parser.error("grid interval counts must be positive")

    online_batches = args.warmup + args.samples
    if args.case_dir is None:
        inputs = _demo_inputs(args.jobs, args.calibration_batches, online_batches, args.seed)
    else:
        inputs = _case_inputs(args.case_dir, args.calibration_batches, online_batches, args.risk)
    prediction, duration, predict, cases, margin, context = inputs
    result = benchmark(prediction, duration, predict, cases, margin,
                       intervals=args.intervals, warmup=args.warmup, samples=args.samples)
    text = json.dumps({**context, **result}, indent=2)
    if args.output is None:
        print(text)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
