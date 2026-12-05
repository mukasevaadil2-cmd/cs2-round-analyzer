"""Compact current-model comparison with optional details and a lazy archive."""

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from equipment_replay import HGB_POSITION_70, equipment_model_path


MODEL_DEFINITIONS = [
    ("baseline/classic", "LR · исходные параметры", "classic/position_model_metrics.json", "Исходные"),
    ("baseline/gru", "GRU · исходные параметры", "event_gru/metrics.json", "Исходные"),
    ("baseline/mlp", "MLP · исходные параметры", "mlp/metrics.json", "Исходные"),
    ("tuned/classic", "LR · подбор", "tuning/classic/position_model_metrics.json", "Подбор"),
    ("tuned/gru", "GRU · подбор", "tuning/event_gru/metrics.json", "Подбор"),
    ("tuned/mlp", "MLP · подбор", "tuning/mlp/metrics.json", "Подбор"),
    ("hgb", "HistGradientBoosting · новый этап", "hgb/position_model_metrics.json", "Новый этап"),
]
METRICS = {"Accuracy, %": "accuracy", "Brier ↓": "brier", "Brier (раунды) ↓": "round_weighted_brier"}
CONTROL_NINE = "9 контрольных матчей"
CONTROL_FIVE = "5 дополнительных контрольных матчей"


def _read(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def read_hgb_report(root):
    return _read(equipment_model_path(root, HGB_POSITION_70).parent / "position_model_metrics.json")


def _current_results(root):
    base = Path(root) / "data/position_dataset_70/tactical"
    hgb = _read(base / "hgb/monitoring_evaluation.json")
    report = hgb if hgb is not None else _read(base / "tuning/monitoring_evaluation.json")
    if report is None:
        return None, []
    definitions = MODEL_DEFINITIONS if hgb is not None else MODEL_DEFINITIONS[:-1]
    expected = {definition[0] for definition in definitions}
    if (set(report.get("monitoring9_models", {})) != expected or set(report.get("models", {})) != expected
            or report.get("monitoring_used_for_selection") is not False
            or report.get("baseline_predictions_reused") is not True):
        return None, []
    return report, definitions


def render_compact_analysis(root):
    root = Path(root)
    st.subheader("Сравнение моделей")
    report, definitions = _current_results(root)
    if report is None:
        st.info("Итоговые результаты моделей пока готовятся.")
        _render_archive(root)
        return
    base = root / "data/position_dataset_70/tactical"
    context = _read(base / definitions[-1][2]) or {}
    registry = _read(root / "data/position_dataset_70/position_demos.json") or []
    features = context.get("state_features")
    if not isinstance(features, list):
        saved_features = context.get("features", {})
        features = saved_features.get("С позициями", []) if isinstance(saved_features, dict) else saved_features
    a, b, c = st.columns(3)
    a.metric("Демо в наборе", context.get("dataset_demos", len(registry)))
    b.metric("Для обучения", context.get("train_demos", sum(item.get("split") == "train" for item in registry)))
    c.metric("Признаков состояния", len(features or []))
    st.caption("Позиции, экипировка, зоны Mirage и C4; GRU также получает события. "
               "Параметры выбраны на обучающих матчах, порог класса — 0.5. Оба контрольных набора уже использовались.")
    controls, metric_control = st.columns([1.9, 1])
    with controls:
        control = st.radio("Контрольный набор", [CONTROL_NINE, CONTROL_FIVE], horizontal=True,
                           key="compact_control")
    with metric_control:
        metric = st.selectbox("Показатель графика", list(METRICS), key="compact_chart_metric")
    section = "monitoring9_models" if control == CONTROL_NINE else "models"
    records = report[section]
    demos = report.get("monitoring9_demos", 9) if section == "monitoring9_models" else report["monitoring_demos"]
    states = report.get("monitoring9_states") if section == "monitoring9_models" else report["monitoring_states"]
    st.caption(f"{demos} контрольных матчей · {states:,} состояний · повторная оценка сохранённых моделей")
    rows = []
    for key, label, _, series in definitions:
        score = records[key]
        rows.append({"Модель": label, "Accuracy, %": 100 * score["accuracy"],
                     "Brier ↓": score["brier"], "Brier (раунды) ↓": score["round_weighted_brier"], "Серия": series})
    frame = pd.DataFrame(rows)
    graph_panel, table_panel = st.columns([1.1, 1.2], gap="large")
    with graph_panel:
        scale = alt.Scale(domain=[0, 100]) if metric == "Accuracy, %" else alt.Scale(zero=True)
        chart = alt.Chart(frame).mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y("Модель:N", sort=[row[1] for row in definitions], title=None,
                    axis=alt.Axis(labelLimit=230)),
            x=alt.X(f"{metric}:Q", scale=scale),
            color=alt.Color("Серия:N", legend=None, scale=alt.Scale(
                domain=["Исходные", "Подбор", "Новый этап"], range=["#8395ab", "#55bfff", "#65dca8"])),
            tooltip=["Модель", alt.Tooltip("Accuracy, %:Q", format=".2f"),
                     alt.Tooltip("Brier ↓:Q", format=".5f"), alt.Tooltip("Brier (раунды) ↓:Q", format=".5f")],
        ).properties(height=285)
        st.altair_chart(chart, width="stretch")
    with table_panel:
        visible = frame.drop(columns="Серия")
        highlighted = visible.style.apply(lambda row: ["background-color: #173f32; color: #e6fff3; font-weight: 600" if
                                                       row["Модель"] == MODEL_DEFINITIONS[-1][1] else ""] * len(row), axis=1)
        st.dataframe(highlighted, hide_index=True, width="stretch", column_config={
            "Accuracy, %": st.column_config.NumberColumn(format="%.2f"),
            "Brier ↓": st.column_config.NumberColumn(format="%.5f"),
            "Brier (раунды) ↓": st.column_config.NumberColumn(format="%.5f"),
        })
    st.caption("Порядок: исходные параметры → подбор → новый эксперимент HGB. "
               "Accuracy — доля верных состояний; меньше Brier — точнее вероятности. "
               "Brier по раундам даёт каждому раунду одинаковый суммарный вес.")
    if len(definitions) < 7:
        st.caption("HGB появится после завершения обучения и отдельной оценки.")
    _render_details(root, definitions, records, control)
    _render_archive(root)


def _render_details(root, definitions, records, control):
    with st.expander("Подробности модели", expanded=False):
        labels = [definition[1] for definition in definitions]
        label = st.selectbox("Модель для подробностей", labels, index=len(labels) - 1, key="compact_detail_model")
        key, _, relative, _ = next(definition for definition in definitions if definition[1] == label)
        score = records[key]
        model_report = _read(Path(root) / "data/position_dataset_70/tactical" / relative) or {}
        st.caption(f"{control} · {score['algorithm']} · сохранённые результаты, без повторного расчёта прогнозов")
        matrix = score.get("confusion_matrix")
        classification = score.get("classification_report", {})
        if matrix:
            st.markdown("**Confusion matrix** · строки — факт, столбцы — прогноз")
            st.dataframe(pd.DataFrame(matrix, index=["Факт T", "Факт CT"], columns=["Прогноз T", "Прогноз CT"]), width="stretch")
        if classification:
            st.markdown("**Classification report**")
            st.dataframe(pd.DataFrame({name: value for name, value in classification.items()
                                       if isinstance(value, dict)}).T, width="stretch", column_config={
                "precision": st.column_config.NumberColumn(format="%.3f"),
                "recall": st.column_config.NumberColumn(format="%.3f"),
                "f1-score": st.column_config.NumberColumn(format="%.3f"),
                "support": st.column_config.NumberColumn(format="%d"),
            })
        params = model_report.get("selected_parameters", {})
        if params:
            st.markdown("**Параметры выбранной конфигурации**")
            st.dataframe(pd.DataFrame([{"Параметр": name, "Значение": json.dumps(value, ensure_ascii=False)}
                                       for name, value in params.items()]), hide_index=True, width="stretch")
        candidates = []
        candidate_records = model_report.get("validation_candidates", {})
        candidate_items = candidate_records.items() if isinstance(candidate_records, dict) else []
        for name, result in candidate_items:
            if isinstance(result, dict) and "accuracy" in result:
                candidates.append({"Кандидат": name, "OOF accuracy, %": 100 * result["accuracy"],
                                   "OOF Brier (раунды) ↓": result.get("round_weighted_brier"),
                                   "Выбран": name == model_report.get("selected_candidate")})
        if candidates:
            st.markdown("**OOF-проверки на обучающих матчах**")
            st.caption("Основной критерий подбора — OOF accuracy при пороге 0.5; "
                       "при равенстве учитывается Brier с равным весом раундов.")
            st.dataframe(pd.DataFrame(candidates), hide_index=True, width="stretch", column_config={
                "OOF accuracy, %": st.column_config.NumberColumn(format="%.2f"),
                "OOF Brier (раунды) ↓": st.column_config.NumberColumn(format="%.5f"),
            })
        if key == "hgb":
            image = Path(root) / "data/position_dataset_70/tactical/hgb/comparison.png"
            if image.is_file():
                st.download_button("Скачать сравнение HGB (PNG)", image.read_bytes(), file_name="hgb_comparison.png", mime="image/png")


def _render_archive(root):
    with st.expander("Архив экспериментов и полная история", expanded=False):
        choice = st.selectbox("Раздел архива", ["Не показывать", "Полная история экспериментов", "Рост датасета: первые этапы",
                             "Базовые модели: позиции", "GRU: первый эксперимент", "Снаряжение: до и после",
                             "MLP: первый эксперимент", "50 → 70 демо", "Зоны и C4", "Подбор параметров", "Исходный набор 271 демка"],
                              key="compact_archive")
        if choice == "Полная история экспериментов":
            from dataset_progress_view import _render_history
            history = _read(Path(root) / "experiment_history.json") or {}
            if history.get("runs"):
                _render_history(root, history["runs"])
            else:
                st.info("История пока недоступна.")
        elif choice == "Рост датасета: первые этапы":
            from dataset_progress_view import _render_controlled_progress
            _render_controlled_progress(root)
        elif choice == "Базовые модели: позиции":
            _render_position_baseline(root)
        elif choice == "GRU: первый эксперимент":
            from event_gru_view import render_event_gru_comparison
            render_event_gru_comparison(root)
        elif choice == "Снаряжение: до и после":
            from equipment_view import render_equipment_comparison
            render_equipment_comparison(root)
        elif choice == "MLP: первый эксперимент":
            from state_mlp_view import render_state_mlp_comparison
            render_state_mlp_comparison(root)
        elif choice == "50 → 70 демо":
            from stage_comparison_view import render_stage_comparison, render_fresh_holdout
            render_stage_comparison(root)
            render_fresh_holdout(root)
        elif choice == "Зоны и C4":
            from tactical_view import render_tactical_comparison
            render_tactical_comparison(root)
        elif choice == "Подбор параметров":
            from tuning_view import render_tuning_comparison
            render_tuning_comparison(root)
        elif choice == "Исходный набор 271 демка":
            st.subheader("Исходная модель на 271 демке")
            results = _read(Path(root) / "results.json") or {}
            st.dataframe(pd.DataFrame([{"Алгоритм": name, "Accuracy, %": 100 * score["accuracy"],
                                       "Brier ↓": score["brier"], "Выбран на обучении": score.get("selected", False)}
                                      for name, score in results.items()]), hide_index=True, width="stretch")
            st.caption("Сохранённый результат исходного прототипа; его тестовый набор отличается от нынешних 9 и 5 матчей.")
            st.dataframe(pd.read_parquet(Path(root) / "data/cs2-round-states.parquet").head(50), hide_index=True, width="stretch")


def _render_position_baseline(root):
    pilot = _read(Path(root) / "position_model_metrics.json")
    if pilot is None:
        st.info("Сохранённый отчёт отсутствует.")
        return
    st.subheader("Первые модели с позициями и без них")
    rows = [{"Признаки": name, "Алгоритм": score["algorithm"], "Accuracy, %": 100 * score["accuracy"],
             "Brier ↓": score["brier"]} for name, score in pilot["models"].items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(f"Сохранённая проверка на {pilot['test_demos']} контрольных демках; обучающих демок: {pilot['train_demos']}.")
    candidates = []
    for variant, score in pilot["models"].items():
        for algorithm, result in score.get("candidate_test_metrics", {}).items():
            candidates.append({"Признаки": variant, "Алгоритм": algorithm,
                               "Brier валидации ↓": score["validation_brier"][algorithm],
                               "Accuracy, %": 100 * result["accuracy"], "Brier ↓": result["brier"],
                               "Выбран": algorithm == score["algorithm"]})
    if candidates:
        st.dataframe(pd.DataFrame(candidates), hide_index=True, width="stretch")
