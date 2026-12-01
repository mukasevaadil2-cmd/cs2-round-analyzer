"""Сравнить прогноз без координат и с координатами: python train_position_model.py."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from position_features import BASE_FEATURES, POSITION_FEATURES


ROOT = Path(__file__).resolve().parent
df = pd.read_parquet(ROOT / "data" / "position_states.parquet")
train, test = df[df.split == "train"], df[df.split == "test"]
if train.demo_filename.nunique() < 2 or test.demo_filename.nunique() < 1:
    raise SystemExit("Нужно хотя бы 2 обучающие и 1 проверочная демка")
assert set(train.demo_filename).isdisjoint(test.demo_filename)

metrics = {}
for name, features in (("Без позиций", BASE_FEATURES),
                       ("С позициями", BASE_FEATURES + POSITION_FEATURES)):
    candidates = {
        "Логистическая регрессия": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)),
        "Случайный лес": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=10, random_state=42, n_jobs=-1),
    }
    validation = {}
    for label, candidate in candidates.items():
        scores = []
        for fit, val in LeaveOneGroupOut().split(
                train[features], train.ct_win, groups=train.demo_filename):
            trial = clone(candidate).fit(train.iloc[fit][features], train.iloc[fit].ct_win)
            probability = trial.predict_proba(train.iloc[val][features])[:, 1]
            scores.append(brier_score_loss(train.iloc[val].ct_win, probability))
        validation[label] = round(float(sum(scores) / len(scores)), 3)
    selected = min(validation, key=validation.get)
    model = candidates[selected]
    model.fit(train[features], train.ct_win)
    probability = model.predict_proba(test[features])[:, 1]
    result = {
        "algorithm": selected, "validation_brier": validation,
        "accuracy": round(float(accuracy_score(test.ct_win, probability >= 0.5)), 3),
        "brier": round(float(brier_score_loss(test.ct_win, probability)), 3),
    }
    first = test.sort_values("tick").drop_duplicates(["demo_filename", "round"])
    first_probability = model.predict_proba(first[features])[:, 1]
    result["round_start_accuracy"] = round(float(accuracy_score(
        first.ct_win, first_probability >= 0.5)), 3)
    metrics[name] = result
    filename = "position_model.joblib" if name == "С позициями" else "position_baseline_model.joblib"
    joblib.dump({"model": model, "features": features, "feature_source": "snapshot",
                 "metrics": {**result, "test_accuracy": result["accuracy"],
                             "test_matches": int(test.demo_filename.nunique())},
                 "name": name}, ROOT / filename)

report = {"train_demos": int(train.demo_filename.nunique()),
          "test_demos": int(test.demo_filename.nunique()),
          "train_states": len(train), "test_states": len(test), "models": metrics}
(ROOT / "position_model_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=2))
