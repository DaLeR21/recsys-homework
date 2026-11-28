"""Единый протокол подбора и финального сравнения всех пяти моделей."""

import gc
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from models.item_knn import ItemKNN
from models.implicit_als import ImplicitALS
from models.ease import EASE
from models.fm import FactorizationMachine
from models.custom_als import CustomALS
from evaluation import evaluate


SEED = 42
K = 10
PRIMARY_METRIC = "NDCG@10"  # Фиксирую до подбора параметров.

# Небольшой заранее заданный поиск, чтобы работу можно было повторить на CPU.
# Обе ALS имеют одинаковое пространство поиска и одинаковый confidence.
ALS_GRID = [
    {"factors": 16, "reg": 1.0, "alpha": 10.0, "iterations": 10, "random_state": SEED},
    {"factors": 32, "reg": 1.0, "alpha": 10.0, "iterations": 10, "random_state": SEED},
    {"factors": 32, "reg": 10.0, "alpha": 20.0, "iterations": 10, "random_state": SEED},
]
SEARCH_SPACE = {
    "ItemKNN": [{"k": k, "shrinkage": shrinkage} for k, shrinkage in [(50, 0.0), (100, 10.0), (200, 30.0)]],
    "iALS": [dict(p) for p in ALS_GRID],
    "EASE": [{"reg": value} for value in [50.0, 200.0, 1000.0]],
    "FM": [{"n_factors": 16, "learning_rate": lr, "n_epochs": 6, "batch_size": 2048,
             "negative_ratio": 2, "reg": 0.0001, "random_state": SEED} for lr in [0.01, 0.03]],
    "CustomALS": [dict(p) for p in ALS_GRID],
}
CLASSES = {"ItemKNN": ItemKNN, "iALS": ImplicitALS, "EASE": EASE,
           "FM": FactorizationMachine, "CustomALS": CustomALS}


def fit_model(name, params, training, use_metadata=True):
    model = CLASSES[name](**params)
    if name == "FM":
        model.fit(training.counts, training.item_features if use_metadata else None)
    elif name == "CustomALS":
        model.fit(training.counts, training.targets)
    else:
        model.fit(training.counts)
    return model


def tune(training, users, relevant, output_dir="results"):
    """Validation только выбирает настройки. Доступа к test у функции нет."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows, best_params, losses = [], {}, {}
    for name, parameter_sets in SEARCH_SPACE.items():
        best_value = -np.inf
        for trial, params in enumerate(parameter_sets, start=1):
            started = time.perf_counter()
            model = fit_model(name, params, training)
            train_seconds = time.perf_counter() - started
            metrics, _, _ = evaluate(model, training.counts, users, relevant, k=K)
            rows.append({"model": name, "trial": trial, **metrics, "train_seconds": train_seconds,
                         "parameters": json.dumps(params, sort_keys=True)})
            print(f"{name:10s} {trial}/{len(parameter_sets)} | "
                  f"validation NDCG@10={metrics[PRIMARY_METRIC]:.5f}, "
                  f"Recall@10={metrics['Recall@10']:.5f}, fit={train_seconds:.1f}s", flush=True)
            if metrics[PRIMARY_METRIC] > best_value:
                best_value = metrics[PRIMARY_METRIC]
                best_params[name] = dict(params)
            if name == "FM":
                losses[f"trial_{trial}"] = getattr(model, "loss_history_", [])
            del model
            gc.collect()
            pd.DataFrame(rows).to_csv(output / "validation_search.csv", index=False)
        (output / "best_params.json").write_text(json.dumps(best_params, ensure_ascii=False, indent=2), encoding="utf-8")
    return pd.DataFrame(rows), best_params, losses


def final_evaluation(training, users, relevant, best_params, output_dir="results"):
    """Параметры уже заморожены. Test не управляет обучением и подбором."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows, per_user, recommendations, losses = [], {}, {}, {}
    for name in SEARCH_SPACE:
        started = time.perf_counter()
        model = fit_model(name, best_params[name], training)
        elapsed = time.perf_counter() - started
        metrics, individual, recs = evaluate(model, training.counts, users, relevant, k=K)
        rows.append({"model": name, **metrics, "train_seconds": elapsed,
                     "parameters": json.dumps(best_params[name], sort_keys=True)})
        per_user[name], recommendations[name] = individual, recs
        individual.to_csv(output / f"per_user_{name}.csv", index=False)
        if name == "FM":
            losses[name] = getattr(model, "loss_history_", [])
        print(f"TEST {name:10s} | NDCG@10={metrics[PRIMARY_METRIC]:.5f}, "
              f"Recall@10={metrics['Recall@10']:.5f}, fit={elapsed:.1f}s", flush=True)
        del model
        gc.collect()
    table = pd.DataFrame(rows)
    table.to_csv(output / "test_results.csv", index=False)

    # Эти две проверки также объявлены до просмотра test.
    # Они оценивают вклад метаданных и таргета при фиксированной конфигурации.
    checks = []
    for label, name, params, metadata in [
        ("FM_without_metadata", "FM", best_params["FM"], False),
        ("CustomALS_same_as_iALS", "CustomALS", best_params["iALS"], True),
    ]:
        if label == "CustomALS_same_as_iALS" and params == best_params["CustomALS"]:
            source = table.loc[table.model == "CustomALS"].iloc[0]
            metrics = {key: float(source[key]) for key in ["NDCG@10", "Recall@10", "Precision@10", "Coverage@10"]}
            individual = per_user["CustomALS"].copy()
            elapsed = 0.0
        else:
            started = time.perf_counter()
            model = fit_model(name, params, training, use_metadata=metadata)
            elapsed = time.perf_counter() - started
            metrics, individual, _ = evaluate(model, training.counts, users, relevant, k=K)
            del model
            gc.collect()
        per_user[label] = individual
        individual.to_csv(output / f"per_user_{label}.csv", index=False)
        checks.append({"model": label, **metrics, "train_seconds": elapsed,
                       "parameters": json.dumps(params, sort_keys=True)})
        print(f"ABLATION {label} | NDCG@10={metrics[PRIMARY_METRIC]:.5f}", flush=True)
    ablations = pd.DataFrame(checks)
    ablations.to_csv(output / "ablations.csv", index=False)
    return table, ablations, per_user, recommendations, losses
