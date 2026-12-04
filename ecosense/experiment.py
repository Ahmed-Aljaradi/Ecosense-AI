"""Train a partial model and benchmark acquisition policies on held-out rows."""

import argparse
import hashlib
from itertools import product
import json
import platform
from time import perf_counter_ns

import joblib
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .data import (
    ARTIFACT, CLASSES, DATA, FEATURES, REPORT, SENSORS, TARGET, TIMESTAMP,
    RecordedRow, chronological_split, load_data,
)
from .model import MISSING, calibrate, fit_model
from .policy import Engine, POLICIES

OPERATING_CONFIDENCE = .80
SWEEP = (.50, .60, .70, .75, .80, .85, .90, .95, .99)
RANDOM_SEEDS = (17, 29, 43, 61, 79)
SCENARIOS = {
    "Nominal": {},
    "Light outage": {"failed": (1,)},
    "Measurement shift": {"shifted": True},
}


def select_model(train, validation):
    scores, candidates = {}, {}
    y = validation[TARGET].to_numpy()
    for leaf_limit in (3, 5):
        model = fit_model(train, max_leaves=leaf_limit)
        candidates[leaf_limit] = model
        table = model.table()
        codes = np.array(model.encode_frame(validation))
        mask_scores = []
        for mask in product((False, True), repeat=len(SENSORS)):
            if not any(mask):
                continue
            states = np.where(np.asarray(mask)[:, None], codes, MISSING).T
            predicted = np.argmax([table[tuple(state)][0] for state in states], axis=1)
            mask_scores.append(f1_score(y, predicted, labels=CLASSES, average="macro",
                                        zero_division=0))
        scores[leaf_limit] = float(np.mean(mask_scores))
    selected = max(scores, key=scores.get)
    return candidates[selected], {"leaf_limit": selected, "validation_mask_macro_f1": scores}


def summarize(y, final, accepted, latency=None):
    y = np.asarray(y)
    accepted = np.asarray(accepted, dtype=bool)
    predicted = np.asarray([step.prediction for step, _ in final])
    correct = predicted == y
    result = {
        "accuracy": float(correct.mean()),
        "macro_f1": float(f1_score(y, predicted, labels=CLASSES, average="macro", zero_division=0)),
        "cost": float(np.mean([step.cost for step, _ in final])),
        "sensors": float(np.mean([count for _, count in final])),
        "coverage": float(accepted.mean()),
        "selective_risk": float(1 - correct[accepted].mean()) if accepted.any() else None,
        "correct_and_accepted": float((correct & accepted).mean()),
    }
    if latency is not None:
        result["latency_ms"] = float(np.mean(latency) / 1e6)
        result["p95_latency_ms"] = float(np.percentile(latency, 95) / 1e6)
    return result


def evaluate(engine, test, policy, confidence, *, failed=(), shifted=False, sweep=False):
    rows = test.to_dict("records")
    seeds = RANDOM_SEEDS if policy == "Random" else RANDOM_SEEDS[:1]
    targets, final, accepted, latency, traces = [], [], [], [], []
    for seed in seeds:
        for row_index, row in enumerate(rows):
            read = RecordedRow(row, shifted=shifted).read
            options = {"policy": policy, "failed": failed, "seed": seed + row_index}
            start = perf_counter_ns()
            decision = engine.run(read, confidence=confidence, **options)
            latency.append(perf_counter_ns() - start)
            final.append((decision.final, len(decision.steps) - 1))
            accepted.append(decision.accepted)
            targets.append(row[TARGET])
            if sweep:
                traces.append(engine.run(read, confidence=1.01, **options).steps)
    curve = []
    for threshold in SWEEP if sweep else ():
        selected, covered = [], []
        for trace in traces:
            end = len(trace) - 1
            if policy != "Full":
                end = next((i for i, step in enumerate(trace[1:], start=1)
                            if step.confidence >= threshold), end)
            selected.append((trace[end], end))
            covered.append(end > 0 and trace[end].confidence >= threshold)
        curve.append({"threshold": threshold, "policy": policy,
                      **summarize(targets, selected, covered)})
    return summarize(targets, final, accepted, latency), curve


def describe(splits):
    summary = {}
    for name, frame in splits.items():
        summary[name] = {
            "rows": len(frame),
            "start": str(frame[TIMESTAMP].iloc[0]),
            "end": str(frame[TIMESTAMP].iloc[-1]),
            "classes": {str(c): int((frame[TARGET] == c).sum()) for c in CLASSES},
        }
    train = splits["train"]
    return {
        "splits": summary,
        "training_feature_ranges": {
            column: [float(train[column].min()), float(train[column].max())]
            for column in FEATURES
        },
        "median_gap_seconds": float(train[TIMESTAMP].diff().dt.total_seconds().median()),
    }


def dataset_hash():
    return hashlib.sha256(DATA.read_bytes()).hexdigest()


def fit_partial_model(splits):
    train, validation, calibration = (splits[name] for name in
                                      ("train", "validation", "calibration"))
    model, selection = select_model(train, validation)
    return model, selection, calibrate(model, calibration)


def train_model(splits):
    model, selection, calibration_stats = fit_partial_model(splits)
    train = splits["train"]
    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=400))
    logistic.fit(train[list(FEATURES)], train[TARGET])
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    temporary = ARTIFACT.with_suffix(".tmp")
    joblib.dump({
        "model": model, "logistic": logistic, "dataset_sha256": dataset_hash(),
        "selection": selection, "calibration": calibration_stats,
    }, temporary, compress=3)
    temporary.replace(ARTIFACT)
    print(f"Trained and calibrated model at {ARTIFACT}")


def benchmark(splits):
    if not ARTIFACT.exists():
        raise SystemExit("Run python -m ecosense.experiment train first.")
    artifact = joblib.load(ARTIFACT)
    if artifact["dataset_sha256"] != dataset_hash():
        raise SystemExit("Dataset changed. Retrain before benchmarking.")
    engine = Engine(artifact["model"])
    test = splits["test"]
    # Warm encoder and policy paths before collecting inference timing.
    for row in test.head(8).to_dict("records"):
        for policy in POLICIES:
            engine.run(RecordedRow(row).read, policy=policy, confidence=OPERATING_CONFIDENCE)

    scenarios, curves = {}, []
    for scenario, options in SCENARIOS.items():
        scenarios[scenario] = {}
        for policy in POLICIES:
            result, curve = evaluate(engine, test, policy, OPERATING_CONFIDENCE,
                                     sweep=scenario == "Nominal", **options)
            scenarios[scenario][policy] = result
            curves.extend(curve)
        print(f"Evaluated {scenario}", flush=True)
    logistic = artifact["logistic"].predict(test[list(FEATURES)])
    report = {
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "cpu": platform.processor(), "scikit_learn": sklearn.__version__},
        "dataset_sha256": artifact["dataset_sha256"],
        "eda": describe(splits),
        "operating_confidence": OPERATING_CONFIDENCE,
        "random_seeds": RANDOM_SEEDS,
        "sensor_costs": {sensor.name: sensor.cost for sensor in SENSORS},
        "fixed_order": [SENSORS[i].name for i in engine.fixed_order],
        "selection": artifact["selection"],
        "calibration": artifact["calibration"],
        "scenarios": scenarios,
        "threshold_sweep": curves,
        "full_logistic_diagnostic": {
            "accuracy": float(np.mean(logistic == test[TARGET])),
            "macro_f1": float(f1_score(test[TARGET], logistic, labels=CLASSES,
                                       average="macro", zero_division=0)),
        },
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    temporary = REPORT.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(REPORT)
    print(f"Wrote {REPORT}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "benchmark", "all"))
    args = parser.parse_args()
    splits = chronological_split(load_data())
    with threadpool_limits(limits=1):
        if args.command in ("train", "all"):
            train_model(splits)
        if args.command in ("benchmark", "all"):
            benchmark(splits)


if __name__ == "__main__":
    main()
