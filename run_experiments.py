"""Запуск исследования: подготовка → TRAIN-CV → TEST → экспорт результатов."""

import argparse
import json
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ensemble_models import (
    CANDIDATES, SELECTED_MODEL, calculate_metrics, classify, make_model,
    predict_positive, run_ensemble_experiment,
)
from grader_contracts.ensembles import EnsembleInput
from experiment_output import save_figures, render_report

ROOT = Path(__file__).resolve().parent
SEED = 42
METRICS = ("roc_auc", "accuracy", "precision", "recall", "f1")


def prepare_data():
    frame = pd.read_csv(ROOT / "german.csv", sep=";")
    if frame.columns[0] != "Creditability":
        raise ValueError("Unexpected target column")
    features = frame.iloc[:, 1:].to_numpy(dtype=float)
    labels = frame["Creditability"].to_numpy()
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=SEED, stratify=labels,
    )
    return EnsembleInput(x_train, y_train, x_test, y_test, random_seed=SEED), frame


def threshold_metric(target, probability, metric):
    """Сохранённый вспомогательный интерфейс для пороговых метрик."""
    return calculate_metrics(target, classify(probability), probability)[metric]


def _score_fold(estimator, features, labels):
    # Один расчёт вероятностей на все метрики одного validation-fold.
    probabilities = predict_positive(estimator, features)
    return calculate_metrics(labels, classify(probabilities), probabilities)


def select_on_train(data):
    """Сравнивает все конфигурации, не обращаясь к test."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=data.random_seed)
    experiments = []
    for model_name, parameters in CANDIDATES.items():
        started = time.perf_counter()
        scores = cross_validate(
            make_model(model_name, data.random_seed),
            data.train_features,
            data.train_target,
            cv=cv,
            scoring=_score_fold,
            n_jobs=1,
            error_score="raise",
        )
        fold_auc = scores["test_roc_auc"]
        row = {
            "model": model_name,
            "parameters": parameters,
            "cv_mean": {name: float(scores[f"test_{name}"].mean()) for name in METRICS},
            "cv_roc_auc_std": float(fold_auc.std()),
            "fold_roc_auc": fold_auc.tolist(),
            "cv_seconds": time.perf_counter() - started,
        }
        experiments.append(row)
        print(f"{model_name}: CV AUC={row['cv_mean']['roc_auc']:.6f}", flush=True)

    winner = max(experiments, key=lambda row: row["cv_mean"]["roc_auc"])
    return winner["model"], experiments


def _evaluate_candidates(data, rows, selected):
    """Оценивает зафиксированные модели; победитель повторно не обучается."""
    for row in rows:
        if row["model"] == SELECTED_MODEL:
            probabilities = selected.probabilities
        else:
            pipeline = make_model(row["model"], data.random_seed)
            pipeline.fit(data.train_features, data.train_target)
            probabilities = predict_positive(pipeline, data.test_features)
        row["test"] = calculate_metrics(data.test_target, classify(probabilities), probabilities)


def _evaluate_baseline(data):
    baseline = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000, random_state=data.random_seed),
    )
    baseline.fit(data.train_features, data.train_target)
    probabilities = predict_positive(baseline, data.test_features)
    scores = calculate_metrics(data.test_target, classify(probabilities), probabilities)
    return probabilities, scores


def _write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _make_payload(data, rows, selected, baseline_metrics, elapsed):
    return {
        "model_name": selected.model_name,
        **{name: float(getattr(selected, name)) for name in METRICS},
        "selected_model": SELECTED_MODEL,
        "parameters": CANDIDATES[SELECTED_MODEL],
        "selection_criterion": "max mean train-only stratified 5-fold ROC-AUC",
        "random_seed": data.random_seed,
        "train_rows": len(data.train_target),
        "test_rows": len(data.test_target),
        "experiments": rows,
        "logistic_baseline": baseline_metrics,
        "predictions": selected.predictions.tolist(),
        "probabilities": selected.probabilities.tolist(),
        "runtime_seconds": elapsed,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
        },
    }


def run(output_dir=ROOT, show=False, select_only=False):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    data, frame = prepare_data()

    with threadpool_limits(limits=1):
        winner, rows = select_on_train(data)
        if select_only:
            _write_json(output_dir / "selection.json", {"winner": winner, "experiments": rows})
            print("TRAIN-ONLY WINNER:", winner)
            return winner
        if winner != SELECTED_MODEL:
            raise RuntimeError(
                f"Training-CV winner is {winner}, but fixed contract model is {SELECTED_MODEL}. "
                "Resolve using training data before evaluating test."
            )
        selected = run_ensemble_experiment(data)
        _evaluate_candidates(data, rows, selected)
        baseline_probabilities, baseline_metrics = _evaluate_baseline(data)

    elapsed = time.perf_counter() - started
    payload = _make_payload(data, rows, selected, baseline_metrics, elapsed)
    _write_json(output_dir / "experiment_results.json", payload)

    matrix = confusion_matrix(data.test_target, selected.predictions, labels=[0, 1])
    curves = [
        (winner, *roc_curve(data.test_target, selected.probabilities)[:2], selected.roc_auc),
        ("LogisticRegression", *roc_curve(data.test_target, baseline_probabilities)[:2],
         baseline_metrics["roc_auc"]),
    ]
    save_figures(output_dir, rows, winner, curves, matrix, show=show)
    report = render_report(frame, data, payload, matrix, METRICS)
    (output_dir / "REPORT.md").write_text(report, encoding="utf-8")

    print(json.dumps({"selected_model": winner, **{m: payload[m] for m in METRICS}}, indent=2))
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true", help="Показать графики")
    parser.add_argument("--select-only", action="store_true", help="Остановиться после TRAIN-CV")
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    run(output_dir=args.output_dir, show=args.show, select_only=args.select_only)


if __name__ == "__main__":
    main()
