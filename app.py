"""Первый интерфейс: реальные тестовые состояния и прогноз нашей модели."""

import base64
import json
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from predict_replay import predict_replay
from dataset_progress_view import render_dataset_progress
from event_gru_view import read_gru_report, render_event_gru_comparison, render_event_round_log
from event_replay import (GRU_MODEL_KEY, EventReplayUnavailable, artifact_folder,
                          artifact_revision, artifacts_ready, predict_event_match,
                          replay_model_metrics, source_metadata)
from equipment_replay import (EQUIPMENT_BASE, EQUIPMENT_POSITION, EQUIPMENT_GRU, EQUIPMENT_MLP,
                              EQUIPMENT_BASE_70, EQUIPMENT_POSITION_70, EQUIPMENT_GRU_70, EQUIPMENT_MLP_70,
                              TACTICAL_POSITION_70, TACTICAL_GRU_70, TACTICAL_MLP_70, TACTICAL_KEYS,
                              TUNED_POSITION_70, TUNED_GRU_70, TUNED_MLP_70, TUNED_KEYS,
                              EQUIPMENT_KEYS, equipment_model_path, equipment_model_ready,
                              equipment_revision, predict_equipment_match, equipment_stage, equipment_kind,
                              equipment_dataset_folder, equipment_source_metadata, reserved_holdout_source)
from equipment_view import read_equipment_report, render_equipment_comparison
from state_mlp_view import read_state_mlp_report, render_state_mlp_comparison
from stage_comparison_view import render_stage_comparison, render_fresh_holdout
from tactical_view import read_tactical_report, render_tactical_comparison, add_tactical_overlay
from tuning_view import render_tuning_comparison, render_tuned_parameters


folder = Path(__file__).resolve().parent
st.set_page_config(page_title="CS2 Round Analyzer", page_icon="🎯", layout="wide")
st.markdown("""
<style>
    .stApp {background: #101722; color: #eaf0f7;}
    .block-container {max-width: 1200px; padding-top: 2rem;}
    .hero {padding: 1.2rem 1.5rem; border: 1px solid #2b3c53;
           border-radius: 18px; background: #172335; margin-bottom: 1.5rem;}
    .hero h1 {margin: 0 0 .25rem; font-size: 2rem;}
    .hero p {margin: 0; color: #aebcd0;}
</style>
""", unsafe_allow_html=True)

replay_root = folder / "data" / "local_replays"
sample_root = folder / "data" / "sample_replay"
replay_sources = []
for source in [sample_root, replay_root, *sorted(replay_root.glob("*/"))]:
    if (source / "radar.png").exists() and ((source / "index.json").exists()
                                           or (source / "replay.json").exists()):
        if source == sample_root:
            label = "Демонстрационный раунд · Aurora — Spirit"
        elif source == replay_root:
            label = "Исходная локальная демка"
        else:
            label = source.name
        index_path = source / "index.json"
        source_index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {}
        if reserved_holdout_source(folder, source_index.get("source_demo"), source_index.get("source_sha256")):
            continue
        if source not in (sample_root, replay_root) and index_path.exists():
            label = source_index.get("source_demo", label)
        replay_sources.append((label, source))


@st.cache_data(show_spinner="Считаем прогнозы по раундам...")
def load_match(replay_dir, index_updated, model_updated, model_file, event_revision=()):
    replay_folder = Path(replay_dir)
    index_file = replay_folder / "index.json"
    index = json.loads(index_file.read_text(encoding="utf-8"))
    bundle = None if model_file == GRU_MODEL_KEY or model_file in EQUIPMENT_KEYS else joblib.load(folder / model_file)
    replays = {}
    for item in index["rounds"]:
        replay = json.loads((replay_folder / item["file"]).read_text(encoding="utf-8"))
        replays[item["round"]] = replay if bundle is None else predict_replay(replay, bundle)
        if bundle is not None:
            replays[item["round"]]["model_metrics"] = bundle["metrics"]
    if model_file == GRU_MODEL_KEY:
        replays = predict_event_match(folder, index, replays,
                                     load_event_predictor(str(artifact_folder(folder)), event_revision))
        metrics = replay_model_metrics(read_gru_report(folder))
        for replay in replays.values():
            replay["model_metrics"] = metrics
    elif model_file in EQUIPMENT_KEYS:
        predictor = (load_event_predictor(str(equipment_model_path(folder, model_file).parent), event_revision)
                     if equipment_kind(model_file) == EQUIPMENT_GRU else
                     load_state_predictor(str(equipment_model_path(folder, model_file).parent), event_revision)
                     if equipment_kind(model_file) == EQUIPMENT_MLP else None)
        replays = predict_equipment_match(folder, index, replays, model_file,
                                         replay_dir=replay_folder, predictor=predictor)
    return index, replays


@st.cache_resource(show_spinner="Загружаем GRU...")
def load_event_predictor(model_dir, revision):
    # Обычные модели работают и без TensorFlow.
    from event_gru_predictor import EventGRUPredictor
    return EventGRUPredictor(model_dir).load()


@st.cache_resource(show_spinner="Загружаем MLP...")
def load_state_predictor(model_dir, revision):
    from state_mlp import StateMLPPredictor
    return StateMLPPredictor(model_dir).load()


if replay_sources:
    view = st.segmented_control("Раздел", ["Повтор матча", "Анализ модели"], default="Повтор матча")
    if view == "Повтор матча":
        labels = [label for label, _ in replay_sources]
        default_match = next((i for i, label in enumerate(labels) if "aurora-vs-spirit" in label), 0)
        selected_match = st.selectbox("Матч для повтора", labels, index=default_match)
        replay_folder = replay_sources[labels.index(selected_match)][1]
        index_file = replay_folder / "index.json"
        choices = {"Исходная модель · 271 демка": "replay_model.joblib"}
        if (folder / "position_model.joblib").exists() and (
                folder / "position_baseline_model.joblib").exists():
            position_metrics = json.loads((folder / "position_model_metrics.json").read_text(encoding="utf-8"))
            total_demos = position_metrics["train_demos"] + position_metrics["test_demos"]
            choices = {f"С позициями · {total_demos} демо": "position_model.joblib",
                       f"Без позиций · {total_demos} демо": "position_baseline_model.joblib",
                       **choices}
        if artifacts_ready(folder) and index_file.exists():
            replay_index = json.loads(index_file.read_text(encoding="utf-8"))
            try:
                source_metadata(folder, replay_index.get("source_demo"), replay_index.get("source_sha256"))
            except EventReplayUnavailable:
                st.caption("GRU пока доступна для повторов с полным журналом событий из набора 50 демок.")
            else:
                gru_report = read_gru_report(folder)
                if gru_report is not None:
                    count = gru_report["train_demos"] + gru_report["test_demos"]
                    choices[f"GRU · события + позиции · {count} демо"] = GRU_MODEL_KEY
        equipment_choices = [(label, key) for label, key in [
            ("С экипировкой и позициями · 50 демо", EQUIPMENT_POSITION),
            ("С экипировкой без позиций · 50 демо", EQUIPMENT_BASE),
            ("GRU · события + позиции + экипировка · 50 демо", EQUIPMENT_GRU),
            ("MLP · позиции + экипировка · 50 демо", EQUIPMENT_MLP),
        ] if equipment_model_ready(folder, key)]
        for text, key in [("С экипировкой и позициями", EQUIPMENT_POSITION_70),
                          ("С экипировкой без позиций", EQUIPMENT_BASE_70),
                          ("GRU · события + позиции + экипировка", EQUIPMENT_GRU_70),
                          ("MLP · позиции + экипировка", EQUIPMENT_MLP_70)]:
            if equipment_model_ready(folder, key):
                count = len(json.loads((equipment_dataset_folder(folder, 70) / "position_demos.json").read_text(encoding="utf-8")))
                equipment_choices.append((f"{text} · {count} демо", key))
        for text, key in [("LR · зоны + C4", TACTICAL_POSITION_70),
                          ("GRU · события + зоны + C4", TACTICAL_GRU_70),
                          ("MLP · зоны + C4", TACTICAL_MLP_70)]:
            if equipment_model_ready(folder, key):
                count = len(json.loads((equipment_dataset_folder(folder, 70) / "position_demos.json").read_text(encoding="utf-8")))
                equipment_choices.append((f"{text} · {count} демо", key))
        for text, key in [("LR · настроенные параметры · зоны + C4", TUNED_POSITION_70),
                          ("GRU · настроенные параметры · зоны + C4", TUNED_GRU_70),
                          ("MLP · настроенные параметры · зоны + C4", TUNED_MLP_70)]:
            if equipment_model_ready(folder, key):
                count = len(json.loads((equipment_dataset_folder(folder, 70) / "position_demos.json").read_text(encoding="utf-8")))
                equipment_choices.append((f"{text} · {count} демо", key))
        if index_file.exists() and equipment_choices:
            replay_index = json.loads(index_file.read_text(encoding="utf-8"))
            for label, key in equipment_choices:
                try:
                    equipment_source_metadata(folder, replay_index.get("source_demo"), replay_index.get("source_sha256"), equipment_stage(key))
                except EventReplayUnavailable:
                    continue
                else:
                    choices[label] = key
        choice = st.selectbox("Прогноз раунда", list(choices))
        model_file = choices[choice]
        if model_file == "position_model.joblib":
            pilot_metrics = json.loads((folder / "position_model_metrics.json").read_text(encoding="utf-8"))
            with_positions = pilot_metrics["models"]["С позициями"]["accuracy"]
            without_positions = pilot_metrics["models"]["Без позиций"]["accuracy"]
            st.caption(f"Проверка на {pilot_metrics['test_demos']} тестовых демках: "
                       f"с позициями {with_positions:.1%}, без них {without_positions:.1%}.")
            st.caption("Выбранная модель: " + pilot_metrics["models"]["С позициями"]["algorithm"])
        if model_file == GRU_MODEL_KEY:
            gru_report = read_gru_report(folder)
            gru_scores = gru_report["models"]["События + позиции"]
            st.caption(f"GRU: accuracy {gru_scores['accuracy']:.2%}, Brier {gru_scores['brier']:.5f} "
                       f"на тех же {gru_report['test_demos']} контрольных матчах. "
                       "Прогноз учитывает только события до выбранного кадра.")
        if model_file in EQUIPMENT_KEYS:
            stage, kind = equipment_stage(model_file), equipment_kind(model_file)
            report = (read_tactical_report(folder, kind, tuned=model_file in TUNED_KEYS) if model_file in TACTICAL_KEYS else
                      read_state_mlp_report(folder, stage) if kind == EQUIPMENT_MLP else
                      read_equipment_report(folder, neural=kind == EQUIPMENT_GRU, stage=stage))
            variant = "События + позиции" if kind == EQUIPMENT_GRU else (
                "Без позиций" if kind == EQUIPMENT_BASE else "С позициями")
            scores = report["models"][variant]
            prefix = "С зонами и C4 в дополнение к позициям и экипировке" if model_file in TACTICAL_KEYS else "С оружием, бронёй и гранатами"
            st.caption(f"{prefix}: {scores['algorithm']}; "
                       f"accuracy {scores['accuracy']:.2%}, Brier {scores['brier']:.5f} "
                       f"на тех же {report['test_demos']} контрольных матчах. Экипировка берётся на точном tick кадра.")
            if stage == 70:
                st.caption(f"В обучении {report['train_demos']} демок; отдельные 5 матчей уже оценивались "
                           "и используются для повторного мониторинга.")
            if kind == EQUIPMENT_MLP:
                st.caption(("MLP получает числовые признаки текущего состояния, включая зоны и C4. "
                            if model_file in TACTICAL_KEYS else "MLP получает 74 числовых признака текущего состояния. ") +
                           "Историю событий она не обрабатывает; этим она отличается от GRU.")
            if model_file in TACTICAL_KEYS:
                st.caption("Зоны — приближённая ручная 2D-разметка Mirage, без различения этажей. "
                           "Положение C4 берётся из текущего инвентаря или последнего уже наблюдавшегося события; "
                           "события после выбранного кадра не используются.")
            if model_file in TUNED_KEYS:
                render_tuned_parameters(report)
        if index_file.exists():
            revision = (equipment_revision(folder, model_file) if model_file in EQUIPMENT_KEYS else
                        artifact_revision(folder) if model_file == GRU_MODEL_KEY else ())
            model_path = (equipment_model_path(folder, model_file) if model_file in EQUIPMENT_KEYS else
                          artifact_folder(folder) / "model.keras" if model_file == GRU_MODEL_KEY else folder / model_file)
            try:
                index, replays = load_match(str(replay_folder), index_file.stat().st_mtime_ns,
                                            model_path.stat().st_mtime_ns, model_file, revision)
            except (EventReplayUnavailable, ImportError, RuntimeError, OSError) as error:
                if model_file != GRU_MODEL_KEY and model_file not in EQUIPMENT_KEYS:
                    raise
                st.error(f"Не удалось рассчитать выбранный прогноз: {error}")
                st.stop()
            rounds = [item["round"] for item in index["rounds"]]
            chosen = st.selectbox(f"Раунд демки · доступно {len(rounds)}", rounds,
                                  index=rounds.index(index["default_round"]))
            replay = replays[chosen]
            with st.expander("Сводка всех раундов: стартовый прогноз и крупнейший сдвиг"):
                st.dataframe(pd.DataFrame([{
                    "Раунд": number,
                    "Старт CT": f"{item['summary']['initial_ct_probability']:.0%}",
                    "Событие рядом со сдвигом": (item['summary']['biggest_event'] or {}).get("text", "—"),
                    "Сдвиг CT, п.п.": (item['summary']['biggest_event'] or {}).get("delta_pp"),
                } for number, item in replays.items()]), hide_index=True)
            if model_file == GRU_MODEL_KEY or equipment_kind(model_file) == EQUIPMENT_GRU:
                neural_dir = equipment_model_path(folder, model_file).parent if model_file in EQUIPMENT_KEYS else None
                dataset_dir = equipment_dataset_folder(folder, equipment_stage(model_file)) if model_file in EQUIPMENT_KEYS else None
                render_event_round_log(folder, replay["event_context"]["source_sha256"], chosen,
                                       model_dir=neural_dir, dataset_dir=dataset_dir)
        else:
            replay = json.loads((replay_folder / "replay.json").read_text(encoding="utf-8"))
            replay_model = joblib.load(folder / model_file)
            replay = predict_replay(replay, replay_model)
            replay["model_metrics"] = replay_model["metrics"]
        radar = base64.b64encode((replay_folder / "radar.png").read_bytes()).decode("ascii")
        payload = json.dumps(replay, ensure_ascii=False).replace("<", "\\u003c")
        html = (folder / "replay_ui.html").read_text(encoding="utf-8")
        if model_file in TACTICAL_KEYS:
            html = add_tactical_overlay(html)
        html = html.replace("__REPLAY_JSON__", payload).replace("__RADAR_BASE64__", radar)
        components.html(html, height=1050, scrolling=False)
        st.stop()

render_dataset_progress(folder)

if (folder / "position_model_metrics.json").exists():
    pilot = json.loads((folder / "position_model_metrics.json").read_text(encoding="utf-8"))
    st.subheader("Сравнение моделей с позициями и без них")
    comparison = pd.DataFrame({
        "Вариант": ["Без позиций", "С позициями"],
        "Точность, %": [100 * pilot["models"][name]["accuracy"]
                          for name in ("Без позиций", "С позициями")],
    }).set_index("Вариант")
    st.bar_chart(comparison, y="Точность, %")
    without_positions = pilot["models"]["Без позиций"]["accuracy"]
    with_positions = pilot["models"]["С позициями"]["accuracy"]
    st.caption(f"Проверка на {pilot['test_demos']} демках: без позиций — {without_positions:.1%}, "
               f"с позициями — {with_positions:.1%}. Обучающих демок: {pilot['train_demos']}.")
    candidate_rows = []
    for variant, result in pilot["models"].items():
        for algorithm, scores in result.get("candidate_test_metrics", {}).items():
            candidate_rows.append({"Признаки": variant, "Алгоритм": algorithm,
                "Brier на валидации ↓": result["validation_brier"][algorithm],
                "Accuracy тест": scores["accuracy"], "Brier тест ↓": scores["brier"],
                "Выбран": algorithm == result["algorithm"]})
    if candidate_rows:
        st.dataframe(pd.DataFrame(candidate_rows), hide_index=True)
        st.caption("Модель выбирается по Brier на проверках обучающих матчей. "
                   "Тестовые матчи в выборе не участвуют. Меньше Brier — точнее вероятности.")
    new_test = pilot["models"]["С позициями"].get("test_cohorts", {}).get("new_holdout")
    if new_test:
        st.info(f"Фиксированная проверка: {new_test['demos']} отдельных матчей, "
                f"accuracy {new_test['accuracy']:.1%}, Brier {new_test['brier']:.3f}. "
                "Они были отложены до извлечения данных и теперь используются для сравнения этапов.")

render_event_gru_comparison(folder)
render_equipment_comparison(folder)
render_state_mlp_comparison(folder)
render_stage_comparison(folder)
render_fresh_holdout(folder)
render_tactical_comparison(folder)
render_tuning_comparison(folder)


@st.cache_data
def read_states():
    return pd.read_parquet(folder / "data" / "cs2-round-states.parquet")


@st.cache_resource
def read_model(model_updated):
    return joblib.load(folder / "model.joblib")


df = read_states()
bundle = read_model((folder / "model.joblib").stat().st_mtime_ns)
test = df[df["split"] == "test"].copy()

# Кодирование должно быть точно таким же, как в train.py.
X = pd.get_dummies(test[bundle["features"]], dummy_na=True, dtype=int)
X = X.reindex(columns=bundle["columns"], fill_value=0)
X = X.fillna(bundle["fill_values"])
test["ct_probability"] = bundle["model"].predict_proba(X)[:, 1]

st.markdown("""
<div class="hero"><h1>CS2 Round Analyzer</h1>
<p>Как меняется оценка победы в раунде · первый прототип на реальных данных</p></div>
""", unsafe_allow_html=True)

matches = sorted(test["demo_filename"].unique())
default_match = "aurora-vs-spirit-m1-mirage.dem"
match = st.selectbox(
    "Тестовый матч", matches,
    index=matches.index(default_match) if default_match in matches else 0,
)
states = test[test["demo_filename"] == match].sort_values("tick").reset_index(drop=True)

# В данном выпуске набора каждый раунд содержит ровно 4 сохранённых состояния.
# Проверяем это по целевой метке, чтобы не смешать соседние раунды.
assert len(states) % 4 == 0
assert (states.groupby(states.index // 4)["round_end_reason"].nunique() == 1).all()
round_count = len(states) // 4
round_number = st.selectbox("Раунд в наборе данных", range(1, round_count + 1))
round_states = states.iloc[(round_number - 1) * 4:round_number * 4].copy()
round_states["step"] = range(1, 5)

if "step" not in st.session_state:
    st.session_state.step = 1
left, right = st.columns([1, 1])
with left:
    if st.button("← Предыдущее состояние", disabled=st.session_state.step == 1):
        st.session_state.step -= 1
with right:
    if st.button("Следующее состояние →", disabled=st.session_state.step == 4):
        st.session_state.step += 1
step = st.slider("Состояние внутри раунда", 1, 4, key="step")
row = round_states.iloc[step - 1]
ct_p = float(row["ct_probability"])

col_chart, col_state = st.columns([1.6, 1], gap="large")
with col_chart:
    st.subheader(f"Раунд {round_number}: оценка шансов")
    chart_data = pd.DataFrame({
        "Состояние": list(range(1, 5)) * 2,
        "Вероятность": list(round_states["ct_probability"]) +
                       list(1 - round_states["ct_probability"]),
        "Команда": ["CT"] * 4 + ["T"] * 4,
    })
    chart = alt.Chart(chart_data).mark_line(point=True, strokeWidth=3).encode(
        x=alt.X("Состояние:O", sort=[1, 2, 3, 4]),
        y=alt.Y("Вероятность:Q", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%")),
        color=alt.Color("Команда:N", scale=alt.Scale(
            domain=["CT", "T"], range=["#55bfff", "#f5ae51"]
        )),
        tooltip=["Состояние", "Команда", alt.Tooltip("Вероятность:Q", format=".1%")],
    ).properties(height=300)
    st.altair_chart(chart, width="stretch")
    if step > 1:
        previous = float(round_states.iloc[step - 2]["ct_probability"])
        change = (ct_p - previous) * 100
        st.info(f"Между состояниями {step-1} и {step} оценка CT изменилась "
                f"на {change:+.1f} процентного пункта. События между ними "
                "пока не известны: для этого нужна исходная .dem.")

with col_state:
    st.subheader(f"Состояние {step} из 4")
    a, b = st.columns(2)
    a.metric("Шанс CT", f"{ct_p:.1%}")
    b.metric("Шанс T", f"{1-ct_p:.1%}")
    st.progress(ct_p)
    a, b = st.columns(2)
    a.metric("CT живы", 5 - int(row["ct_dead"]))
    b.metric("T живы", 5 - int(row["t_dead"]))
    a, b = st.columns(2)
    a.metric("Здоровье CT", int(row["ct_live_hp"]))
    b.metric("Здоровье T", int(row["t_live_hp"]))
    phase = "Бомба установлена" if row["phase"] == "bomb_planted" else "До установки бомбы"
    st.write(f"**Фаза:** {phase}")
    if pd.notna(row["bombsite"]):
        st.write(f"**Плент:** {row['bombsite']}")
    if st.toggle("Показать фактический исход раунда"):
        reason = row["round_end_reason"]
        winner = "CT" if reason in {"bomb_defusal", "t_eliminated", "time_ran_out"} else "T"
        st.success(f"Победила команда {winner} · {reason}")

with st.expander("Откуда взялись эти числа?"):
    st.write("Это четыре выбранных автором датасета состояния раунда, а не непрерывное "
             "воспроизведение демки. Вероятности рассчитаны сохранённой моделью "
             "`model.joblib`. Положение игроков и точные события появятся после "
             "обработки исходной `.dem`.")
    st.write(f"**Карта:** {row['map']} · **tick:** {int(row['tick'])} · "
             f"**время текущей фазы:** {row['time_since_phase_start']:.1f} с")
