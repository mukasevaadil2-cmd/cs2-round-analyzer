"""Собрать обучающие состояния из выбранных Mirage .dem: python build_position_dataset.py."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import polars as pl
from awpy import Demo, data

from position_features import frame_features


ROOT = Path(__file__).resolve().parent
DEMOS = ROOT / "demos"
OUT = ROOT / "data"
META = data.map_data(2000950)["de_mirage"]
reference = pd.read_parquet(OUT / "cs2-round-states.parquet")
selected = reference[["demo_filename", "demo_sha256", "split"]].drop_duplicates()
selected = selected[selected.demo_filename.isin(p.name for p in DEMOS.glob("*.dem"))]
if selected.empty:
    raise SystemExit("Положите выбранные .dem в папку demos/")

rows, files = [], []
for item in selected.itertuples(index=False):
    path = DEMOS / item.demo_filename
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    matches = digest == item.demo_sha256
    demo = Demo(path)
    if demo.header["map_name"] != "de_mirage":
        raise ValueError(f"Ожидалась карта Mirage: {path}")
    rounds = demo.rounds.filter(
        pl.col("freeze_end_tick").is_not_null(),
        pl.col("end_tick") > pl.col("freeze_end_tick"),
        pl.col("winner_side").is_in(["counter-terrorist", "terrorist"]),
    )
    bomb = demo.bomb.filter(pl.col("event") == "finish_plant")
    count_before = len(rows)
    for rnd in rounds.iter_rows(named=True):
        start, end = int(rnd["freeze_end_tick"]), int(rnd["end_tick"])
        plants = bomb.filter(pl.col("tick").is_between(start, end))["tick"].to_list()
        snapshots = demo.snapshots(seconds=5.0, start_tick=start, end_tick=end - 1)
        for (tick,), group in snapshots.group_by("tick", maintain_order=True):
            if tick >= end:
                continue
            players = []
            for p in group.iter_rows(named=True):
                if p["side"] not in ("counter-terrorist", "terrorist") or p["x"] is None or p["y"] is None:
                    continue
                players.append({
                    "side": "CT" if p["side"] == "counter-terrorist" else "T",
                    "x": (p["x"] - META["pos_x"]) / META["scale"],
                    "y": (META["pos_y"] - p["y"]) / META["scale"],
                    "hp": p["health"] or 0,
                    "equipment_value": p["equipment_value"] or 0,
                    "defuse_kit": bool(p["has_defuser"]),
                })
            if not players:
                continue
            rows.append({
                "demo_filename": path.name, "split": item.split,
                "round": int(rnd["round_num"]), "tick": int(tick),
                "ct_win": int(rnd["winner_side"] == "counter-terrorist"),
                **frame_features(players, (tick - start) / demo.tick_rate,
                                 bool(plants and tick >= plants[0])),
            })
    files.append({"file": path.name, "split": item.split, "sha256": digest,
                  "matches_reference": matches, "states": len(rows) - count_before,
                  "rounds": len(rounds)})
    print(f"{path.name}: {len(rows) - count_before} состояний, {len(rounds)} раундов, хеш {'OK' if matches else 'отличается'}", flush=True)

df = pd.DataFrame(rows)
if df.empty:
    raise SystemExit("Awpy не извлёк состояния из демок")
df.to_parquet(OUT / "position_states.parquet", index=False)
(OUT / "position_demos.json").write_text(json.dumps(files, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Готово: {len(df)} состояний, {df['demo_filename'].nunique()} демок")
