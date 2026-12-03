"""Показать сохранённое сравнение объёмов данных без обучения в интерфейсе."""

import json
import math
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st


def _stage_colors(count):
    start, end = (126, 145, 169), (85, 191, 255)
    return [
        "#" + "".join(f"{round(a + (b - a) * index / max(1, count - 1)):02x}"
                       for a, b in zip(start, end))
        for index in range(count)
    ]


def _comparison_chart(data, labels, field, title, maximum, number_format):
    base = alt.Chart(data).encode(
        x=alt.X("Этап:N", sort=labels,
                axis=alt.Axis(title=None, labelAngle=0, labelLimit=220)),
        y=alt.Y(f"{field}:Q", title=title,
                scale=alt.Scale(domain=[0, maximum], zero=True)),
        color=alt.Color("Этап:N", legend=None,
                        scale=alt.Scale(domain=labels, range=_stage_colors(len(labels)))),
        tooltip=[alt.Tooltip("Этап:N"), alt.Tooltip("Обучающих демок:Q", format="d"),
                 alt.Tooltip(f"{field}:Q", format=number_format)],
    )
    bars = base.mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, size=58)
    values = base.mark_text(dy=-9, color="#eaf0f7", fontSize=13).encode(
        text=alt.Text(f"{field}:Q", format=number_format))
    return (bars + values).properties(height=270, background="#172335").configure_view(
        strokeOpacity=0).configure_axis(
            labelColor="#c3cedd", titleColor="#eaf0f7", domainColor="#42536b",
            gridColor="#2b3c53", gridOpacity=0.5,
        )


def render_dataset_progress(folder):
    """Вызывается из app.py; читает только готовый dataset_progress.json."""
    path = Path(folder) / "dataset_progress.json"
    if not path.exists():
        return
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        st.caption("Сравнение расширения датасета обновляется.")
        return
    stages = report.get("stages", [])
    if report.get("schema_version") != 1 or len(stages) < 2:
        return

    protocol = report["protocol"]
    benchmark = protocol["benchmark"]
    first, last = stages[0], stages[-1]
    labels = [stage["label"] for stage in stages]
    data = pd.DataFrame([{
        "Этап": stage["label"],
        "Демок в датасете": stage["dataset_demos"],
        "Обучающих демок": stage["train_demos"],
        "Обучающих раундов": stage["train_rounds"],
        "Обучающих состояний": stage["train_states"],
        "Accuracy, %": 100 * stage["metrics"]["accuracy"],
        "Brier": stage["metrics"]["brier"],
    } for stage in stages])

    st.subheader("Как расширение данных изменило прогноз")
    total_col, train_col = st.columns(2)
    with total_col, st.container(border=True):
        st.metric("Демок в датасете", f"{first['dataset_demos']} → {last['dataset_demos']}")
        st.caption("Общий объём вместе с проверочными матчами.")
    with train_col, st.container(border=True):
        st.metric("Демок для обучения", f"{first['train_demos']} → {last['train_demos']}")
        st.caption("Эти матчи действительно участвовали в обучении.")

    st.caption(
        f"Все этапы заново проверены на одном тесте: {benchmark['demos']} матчей, "
        f"{benchmark['rounds']} раундов и {benchmark['states']:,} состояний. "
        f"Ретроспективное сравнение: {protocol['algorithm']}, "
        f"одни и те же {len(protocol['features'])} признака и одинаковая подготовка данных."
    )

    accuracy_col, brier_col = st.columns(2)
    with accuracy_col:
        st.markdown("**Accuracy на одинаковом тесте**")
        st.altair_chart(_comparison_chart(
            data, labels, "Accuracy, %", "Верных прогнозов, %", 100, ".1f"
        ), width="stretch")
        difference = 100 * (last["metrics"]["accuracy"] - first["metrics"]["accuracy"])
        st.metric("Accuracy последнего этапа", f"{last['metrics']['accuracy']:.1%}",
                  delta=f"{difference:+.1f} п.п.")
    with brier_col:
        st.markdown("**Brier: меньше — точнее вероятности**")
        maximum = max(0.05, math.ceil(float(data["Brier"].max()) * 1.25 * 100) / 100)
        st.altair_chart(_comparison_chart(
            data, labels, "Brier", "Ошибка вероятностей Brier", maximum, ".3f"
        ), width="stretch")
        difference = last["metrics"]["brier"] - first["metrics"]["brier"]
        st.metric("Brier последнего этапа", f"{last['metrics']['brier']:.3f}",
                  delta=f"{difference:+.3f}", delta_color="inverse")
    st.caption("Изменения указаны относительно первого этапа. У accuracy лучше больше, у Brier — меньше.")

    st.dataframe(data, hide_index=True, width="stretch", column_config={
        "Accuracy, %": st.column_config.NumberColumn(format="%.1f"),
        "Brier": st.column_config.NumberColumn(format="%.3f"),
    })
    with st.expander("Условия сравнения"):
        st.write("**Обучение:** каждому раунду дан одинаковый суммарный вес, "
                 "чтобы длинные раунды с большим числом кадров не перевешивали короткие.")
        st.write("**Алгоритм и подготовка:** для всех этапов применена одна "
                 "конфигурация модели и текущая обработка признаков. "
                 "Проверочные матчи в обучение не входят.")
        st.write("**Оценка:** обычная accuracy по состояниям и обычный Brier. "
                 "Соседние состояния одного раунда связаны между собой.")
        st.write("**Признаки:** время раунда, бомба, число живых игроков, здоровье, "
                 "экипировка и расположение команд.")
        st.write("Шесть общих проверочных матчей не входили в первоначальный набор из восьми. "
                 "Старый этап пересчитан на текущей подготовке данных для сопоставимости.")
    image = Path(folder) / "dataset_progress.png"
    if image.exists():
        st.download_button("Скачать сравнение (PNG)", data=image.read_bytes(),
                           file_name="dataset_progress.png", mime="image/png")
