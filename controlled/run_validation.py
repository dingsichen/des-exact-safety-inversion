"""Train predictors and evaluate calibrated margins on synthetic batches."""

import argparse
from importlib.util import find_spec
import json
import math
from pathlib import Path
import time

import joblib
import numpy as np
from scipy.stats import binom

from core import execute, replay, starts
from vendor_inverse import last_unsafe_margin, tolerance_index

from .predictors import fit_predictor, loss
from .processes import DOMAINS, generate, model_names


SEEDS = (17013, 28021, 39031)
SIZES = (8, 32)
TARGETS = (.01, .05)
FAMILIES = ("inverse", "directed_range", "range")
COUNTS = {"train": 5000, "dev": 2000, "calibration": 10000,
          "selection": 8000, "test": 20000}
SMOKE_COUNTS = {"train": 80, "dev": 100, "calibration": 1300,
                "selection": 1200, "test": 160}
OFFSETS = {"train": 101, "dev": 211, "calibration": 307,
           "selection": 419, "test": 521}
FACTOR_GRID = np.arange(1.3, .299, -.025).round(6)
POLICIES = sum(len(model_names(d)) for d in DOMAINS) * len(SEEDS) * len(SIZES) * len(TARGETS) * len(FAMILIES)
TUNED_SEQUENCES = len(DOMAINS) * len(SEEDS) * len(SIZES) * len(TARGETS) * len(FAMILIES)
BASE_BETA = .005 / POLICIES
TUNED_BETA = .005 / TUNED_SEQUENCES
TAU, DELTA = 2., 5.


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def score_arrays(prediction, truth):
    error = truth - prediction
    prefix = np.maximum.accumulate(error, axis=1)
    directed = np.maximum(0., np.max(prefix[:, :-1] - error[:, 1:], axis=1))
    exact = last_unsafe_margin(prediction, truth, tau=TAU, delta=DELTA)
    residual_range = np.ptp(error, axis=1)
    assert np.all(exact <= directed + 1e-8)
    assert np.all(directed <= residual_range + 1e-8)
    return {"inverse": exact, "directed_range": directed, "range": residual_range}


def wilson(count, total, z=1.959963984540054):
    rate = count / total
    den = 1 + z * z / total
    mid = (rate + z * z / (2 * total)) / den
    radius = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / den
    return [max(0., mid - radius), min(1., mid + radius)]


def evaluate(prediction, truth, margin):
    service = np.full_like(truth, TAU)
    launch = starts(prediction, margin, service, DELTA)
    cycle, dwell, _, _ = execute(truth, launch, service)
    failed = np.any(dwell > DELTA + 1e-8, axis=1)
    count = int(failed.sum())
    measured = {
        "batches": len(cycle), "unsafe_batches": count, "unsafe_rate": float(failed.mean()),
        "unsafe_rate_wilson95": wilson(count, len(cycle)), "mean_cycle": float(cycle.mean()),
        "p95_cycle": float(np.quantile(cycle, .95)),
        "throughput_per_time": float(dwell.shape[1] / cycle.mean()),
        "max_dwell": float(dwell.max()), "mean_max_dwell": float(dwell.max(axis=1).mean()),
        "mean_max_start": float(launch.max(axis=1).mean()),
    }
    return measured, cycle, dwell, launch


def select_family(predictions, dev):
    """Use the first half of development for a margin and the rest for selection."""
    split = len(dev.y) // 2
    rank = math.ceil((split + 1) * (1 - .05))
    records = {}
    for name, pred in predictions.items():
        scores = last_unsafe_margin(pred[:split], dev.y[:split], tau=TAU, delta=DELTA)
        margin = np.partition(scores, rank - 1)[rank - 1]
        measured, _, _, _ = evaluate(pred[split:], dev.y[split:], margin)
        records[name] = {
            "selection_cycle": measured["mean_cycle"],
            "selection_risk": measured["unsafe_rate"],
            "dev_contrast_mse": loss(pred, dev.y),
            "objective": measured["mean_cycle"] * (1 + 10 * max(0., measured["unsafe_rate"] - .05)),
        }
    return min(records, key=lambda name: records[name]["objective"]), records


def tuned_margin(prediction, truth, base, target):
    """Test margin factors in order and stop at the first failed test."""
    selected, history = None, []
    for factor in FACTOR_GRID:
        measured, _, _, _ = evaluate(prediction, truth, base * factor)
        failed = measured["unsafe_batches"]
        p_value = float(binom.cdf(failed, len(truth), target))
        accept = p_value <= TUNED_BETA
        history.append({
            "factor": float(factor), "failed": failed, "p_value": p_value,
            "accepted": accept, "cycle": measured["mean_cycle"], "risk": measured["unsafe_rate"],
        })
        if not accept:
            break
        selected = float(factor)
    return selected, history


def save_model(model, folder, name):
    if name == "mlp":
        import torch
        torch.save({
            "state": {key: value.cpu() for key, value in model.net.state_dict().items()},
            "input_mean": model.mean, "input_scale": model.scale,
            "output_scale": model.output_scale, "configuration": model.configuration,
        }, folder / (name + ".pt"))
    else:
        joblib.dump(model, folder / (name + ".joblib"), compress=3)


def run_case(output, domain, seed, n, counts, names):
    folder = output / f"{domain}_{seed}_n{n}"
    folder.mkdir()
    t0 = time.perf_counter()
    seed_base = 20000000 + 1000000 * DOMAINS.index(domain) + 10 * seed + 100 * n
    data = {split: generate(domain, seed_base + OFFSETS[split], counts[split], n)
            for split in ("train", "dev")}
    models, fit_times, dev_predictions = {}, {}, {}
    for name in names:
        model, seconds = fit_predictor(name, data["train"], data["dev"], seed)
        models[name], fit_times[name] = model, seconds
        dev_predictions[name] = model.predict(data["dev"])
        save_model(model, folder, name)
    selected, development = select_family(dev_predictions, data["dev"])
    configurations = {name: model.configuration for name, model in models.items()}
    dump(folder / "selection_frozen.json", {
        "selected_predictor": selected, "development": development, "configurations": configurations,
    })

    holdout = ("calibration", "selection", "test")
    data.update({split: generate(domain, seed_base + OFFSETS[split], counts[split], n)
                 for split in holdout})
    row = {
        "domain": domain, "seed": seed, "n": n, "selected_predictor": selected,
        "development": development, "configurations": configurations, "fit_seconds": fit_times,
        "policies": {}, "tuned": {}, "ranks": {}, "event_replays": 0,
        "calibration_seconds": {}, "test_contrast_rmse": {}, "nominal_ablation": {},
    }
    raw = {}
    for split in holdout:
        raw[split + "_x"] = data[split].x
        raw[split + "_duration"] = data[split].y

    test = data["test"].y
    ranks = {target: tolerance_index(counts["calibration"], target, BASE_BETA) for target in TARGETS}
    service = np.full(n, TAU)
    for name, model in models.items():
        started = time.perf_counter()
        pc, pe = model.predict(data["calibration"]), model.predict(data["test"])
        scores = score_arrays(pc, data["calibration"].y)
        row["calibration_seconds"][name] = time.perf_counter() - started
        raw[name + "_test_prediction"] = pe
        raw[name + "_calibration_prediction"] = pc
        row["test_contrast_rmse"][name] = loss(pe, test) ** .5
        for family, values in scores.items():
            raw[name + "_" + family + "_score"] = values
        row["nominal_ablation"][name] = evaluate(pe, test, 0.)[0]
        if name == selected:
            ps = model.predict(data["selection"])
            raw[name + "_selection_prediction"] = ps
        for target in TARGETS:
            rank, bound = ranks[target]
            row["ranks"][str(target)] = {"index": rank, "failure_bound": bound}
            q = {family: float(np.partition(values, rank - 1)[rank - 1])
                 for family, values in scores.items()}
            assert q["inverse"] <= q["directed_range"] + 1e-8 <= q["range"] + 2e-8
            paired = {}
            for family in FAMILIES:
                measured, cycle, dwell, launch = evaluate(pe, test, q[family])
                key = f"{name}|{target}|{family}"
                row["policies"][key] = {**measured, "margin": q[family]}
                raw[key + "_cycle"], raw[key + "_max_dwell"] = cycle, dwell.max(1)
                paired[family] = cycle
                for i in np.linspace(0, len(cycle) - 1, 5).astype(int):
                    rc, rd, _ = replay(test[i], launch[i], service)
                    assert abs(rc - cycle[i]) < 1e-8
                    assert np.max(np.abs(rd - dwell[i])) < 1e-8
                    row["event_replays"] += 1
            assert np.all(paired["inverse"] <= paired["directed_range"] + 1e-8)
            assert np.all(paired["directed_range"] <= paired["range"] + 1e-8)
            if name == selected:
                for family in FAMILIES:
                    factor, history = tuned_margin(ps, data["selection"].y, q[family], target)
                    record = {"base_margin": q[family], "factor": factor, "selection": history}
                    key = f"{target}|{family}"
                    if factor is not None:
                        measured, cycle, dwell, _ = evaluate(pe, test, factor * q[family])
                        record["confirmation"] = measured
                        raw[f"tuned|{key}_cycle"] = cycle
                        raw[f"tuned|{key}_max_dwell"] = dwell.max(1)
                    row["tuned"][key] = record

    row["seconds"] = time.perf_counter() - t0
    np.savez_compressed(folder / "trajectories.npz", **raw)
    dump(folder / "summary.json", row)
    print(json.dumps({"case": folder.name, "selected": selected, "seconds": row["seconds"]}), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New or empty directory for local outputs.")
    parser.add_argument("--domain", choices=DOMAINS, help="Run one synthetic mechanism.")
    parser.add_argument("--smoke", action="store_true", help="Run one small case without PyTorch.")
    parser.add_argument("--no-mlp", action="store_true", help="Skip neural predictors.")
    args = parser.parse_args()
    neural = not (args.smoke or args.no_mlp)
    if neural and find_spec("torch") is None:
        parser.error("Install PyTorch for MLP training, or use --no-mlp.")

    domains = (args.domain,) if args.domain else (("cvd_mixed",) if args.smoke else DOMAINS)
    seeds = (90417,) if args.smoke else SEEDS
    sizes = (8,) if args.smoke else SIZES
    counts = SMOKE_COUNTS if args.smoke else COUNTS
    names = {d: [m for m in model_names(d) if neural or m != "mlp"] for d in domains}
    settings = {
        "domains": domains, "seeds": seeds, "sizes": sizes, "counts": counts,
        "targets": TARGETS, "families": FAMILIES, "predictors": names, "split_offsets": OFFSETS,
        "tau": TAU, "delta": DELTA, "base_beta_per_policy": BASE_BETA,
        "tuned_beta_per_sequence": TUNED_BETA, "selection_factor_grid": FACTOR_GRID.tolist(),
    }
    output = args.output_dir
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("--output-dir must be new or empty.")
    output.mkdir(parents=True, exist_ok=True)
    dump(output / "run_contract.json", settings)
    rows = [run_case(output, domain, seed, n, counts, names[domain])
            for domain in domains for seed in seeds for n in sizes]
    dump(output / "summary.json", {"contract": settings, "cases": rows})


if __name__ == "__main__":
    main()
