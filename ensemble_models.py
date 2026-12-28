"""Модели ансамблей и единый интерфейс вычисления качества классификации."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import make_pipeline

from grader_contracts.ensembles import EnsembleInput, EnsembleResult


SELECTED_MODEL = "random_forest_leaf3"
# Имена моделей и параметры сохранены для сопоставимости экспериментов.
CANDIDATES = {
    "random_forest_leaf1": {"n_estimators": 250, "min_samples_leaf": 1, "max_features": "sqrt"},
    "random_forest_leaf3": {"n_estimators": 250, "min_samples_leaf": 3, "max_features": "sqrt"},
    "extra_trees_leaf1": {"n_estimators": 300, "min_samples_leaf": 1, "max_features": "sqrt"},
    "extra_trees_leaf2": {"n_estimators": 300, "min_samples_leaf": 2, "max_features": "sqrt"},
    "gradient_boosting_depth1": {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 1},
    "gradient_boosting_depth2": {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 2},
    "hist_gradient_boosting": {
        "max_iter": 150, "learning_rate": 0.05, "max_leaf_nodes": 15,
        "l2_regularization": 2.0, "early_stopping": False,
    },
}
MODEL_FAMILIES = {
    "random_forest": (RandomForestClassifier, {"n_jobs": 1}),
    "extra_trees": (ExtraTreesClassifier, {"n_jobs": 1}),
    "gradient_boosting": (GradientBoostingClassifier, {}),
    "hist_gradient_boosting": (HistGradientBoostingClassifier, {}),
}
DECISION_THRESHOLD = 0.5


def make_model(name: str, seed: int):
    """Создаёт независимый pipeline для одного запуска."""
    settings = CANDIDATES[name]
    family = next(key for key in MODEL_FAMILIES if name.startswith(key))
    estimator_type, execution_args = MODEL_FAMILIES[family]
    classifier = estimator_type(**settings, **execution_args, random_state=seed)
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        classifier,
    )


def predict_positive(model, features):
    """Берёт вероятность класса 1 независимо от позиции класса в classes_."""
    column = list(model.classes_).index(1)
    return model.predict_proba(features)[:, column]


def classify(probabilities):
    return (np.asarray(probabilities) >= DECISION_THRESHOLD).astype(int)


def calculate_metrics(target, predictions, probabilities):
    target = np.asarray(target).reshape(-1)
    if set(np.unique(target)) != {0, 1}:
        raise ValueError("ROC-AUC requires both classes 0 and 1 in test_target")
    label_metrics = {
        "accuracy": lambda: accuracy_score(target, predictions),
        "precision": lambda: precision_score(target, predictions, zero_division=0),
        "recall": lambda: recall_score(target, predictions, zero_division=0),
        "f1": lambda: f1_score(target, predictions, zero_division=0),
    }
    return {
        "roc_auc": float(roc_auc_score(target, probabilities)),
        **{name: float(score()) for name, score in label_metrics.items()},
    }


def _target_vector(values):
    array = np.asarray(values)
    if array.ndim == 2 and array.shape[1] == 1:
        return array[:, 0]
    return array


def _validate_split(data):
    """Проверяет вход перед обучением, не меняя исходные массивы."""
    x_train = np.asarray(data.train_features, dtype=float)
    x_test = np.asarray(data.test_features, dtype=float)
    y_train = _target_vector(data.train_target)
    y_test = _target_vector(data.test_target)

    if any(x.ndim != 2 for x in (x_train, x_test)) or any(
        y.ndim != 1 for y in (y_train, y_test)
    ):
        raise ValueError("Features must be matrices and targets must be vectors")
    if (
        x_train.size == 0 or x_test.size == 0
        or x_train.shape[1] != x_test.shape[1]
        or len(x_train) != len(y_train) or len(x_test) != len(y_test)
    ):
        raise ValueError("Empty data or incompatible dimensions")
    if any(np.isinf(x).any() for x in (x_train, x_test)):
        raise ValueError("Infinite feature values are not supported")
    if any(set(np.unique(y)) != {0, 1} for y in (y_train, y_test)):
        raise ValueError("Train and test targets must contain both binary classes 0 and 1")
    return x_train, y_train, x_test, y_test


def run_ensemble_experiment(data: EnsembleInput) -> EnsembleResult:
    """Обучает фиксированную по CV модель и оценивает её на test."""
    x_train, y_train, x_test, y_test = _validate_split(data)
    pipeline = make_model(SELECTED_MODEL, data.random_seed)
    pipeline.fit(x_train, y_train)
    probabilities = predict_positive(pipeline, x_test)
    predictions = classify(probabilities)
    estimator = pipeline.steps[-1][1]
    return EnsembleResult(
        model_name=f"{type(estimator).__name__} ({SELECTED_MODEL})",
        probabilities=probabilities,
        predictions=predictions,
        **calculate_metrics(y_test, predictions, probabilities),
    )
