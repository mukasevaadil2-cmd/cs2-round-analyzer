"""Сохранить историю фактических результатов, отдельно от общей проверки.

Первый результат 69,1% взят из оригинального отчёта пилота, без пересчёта.
Запуск: python record_experiment_history.py.
"""

import hashlib
import json
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "experiment_history.json"
ORIGINAL = ROOT / "data" / "history" / "position_metrics_8demos.json"
CURRENT = ROOT / "position_model_metrics.json"


def run_identity(run):
    keys = ("dataset_demos", "train_demos", "test_demos", "train_states", "test_states",
            "algorithm", "accuracy", "brier", "dataset_sha256")
    values = {key: run[key] for key in keys}
    return hashlib.sha256(json.dumps(values, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def make_run(path, label, accuracy_digits, brier_digits, commit=None):
    raw = path.read_bytes()
    report = json.loads(raw)
    result = report["models"]["С позициями"]
    run = {
        "label": label,
        "dataset_demos": report["train_demos"] + report["test_demos"],
        "train_demos": report["train_demos"], "test_demos": report["test_demos"],
        "train_states": report["train_states"], "test_states": report["test_states"],
        "algorithm": result["algorithm"], "accuracy": result["accuracy"], "brier": result["brier"],
        "accuracy_digits": accuracy_digits, "brier_digits": brier_digits,
        "source_file": path.relative_to(ROOT).as_posix(), "source_commit": commit,
        "dataset_sha256": report.get("dataset_sha256"),
    }
    run["id"] = run_identity(run)
    return run


def plot_history(report):
    runs = report["runs"]
    labels = [f"Этап {i + 1}: {r['dataset_demos']} демо\nМатчей в проверке: {r['test_demos']}"
              for i, r in enumerate(runs)]
    colors = ["#9AA8B6"] * (len(runs) - 1) + ["#336B87"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    fig.suptitle("История результатов проекта", fontsize=17, fontweight="bold", y=.98)
    fig.text(.5, .88, "Сохранены исходные результаты каждого этапа · модель с позициями", ha="center", fontsize=10)
    for ax, field, title in zip(axes, ("accuracy", "brier"), ("Accuracy ↑", "Brier ↓")):
        values = [100 * r[field] if field == "accuracy" else r[field] for r in runs]
        texts = [f"{value:.{r['accuracy_digits']}f}%" if field == "accuracy"
                 else f"{value:.{r['brier_digits']}f}" for r, value in zip(runs, values)]
        bars = ax.bar(labels, values, color=colors, width=.5)
        ax.bar_label(bars, labels=texts, padding=5, fontsize=12)
        ax.set(title=title, ylabel="Верных прогнозов, %" if field == "accuracy" else "Ошибка вероятностей")
        ax.set_ylim(0, 100 if field == "accuracy" else max(values) * 1.3)
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(.5, .035, "Проверочные выборки и подготовка данных различаются. Это история запусков;\n"
             "влияние расширения отдельно проверяется на одинаковых контрольных матчах.",
             ha="center", fontsize=9, color="#52606D")
    fig.tight_layout(rect=(0, .12, 1, .84))
    fig.savefig(ROOT / "experiment_history.png", dpi=170, facecolor="white")
    plt.close(fig)


def main():
    original = make_run(ORIGINAL, "Первый пилот", 1, 3, "2176db8")
    if REPORT.exists():
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        for run in report["runs"]:
            run["id"] = run_identity(run)
        if report["runs"][0] != original:
            raise ValueError("Архив первого результата изменился")
    else:
        report = {"schema_version": 1, "comparison_type": "historical runs with different evaluations",
                  "note": "Original published metrics; changes in test sets, preprocessing and weights prevent causal attribution to dataset size.",
                  "runs": [original]}
    try:
        commit = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", CURRENT.name],
                                         cwd=ROOT, text=True).strip() or None
    except (OSError, subprocess.CalledProcessError):
        commit = None
    current = make_run(CURRENT, "После расширения", 2, 4, commit)
    if current["id"] not in {run["id"] for run in report["runs"]}:
        report["runs"].append(current)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_history(report)
    print("Historical runs:", len(report["runs"]))


if __name__ == "__main__":
    main()
