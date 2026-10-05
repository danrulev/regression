#!/usr/bin/env python3
"""
utils/csv_builder.py — Сборка training_data.csv из data/full_samples.json.

Позволяет запускать ML-пайплайн без Go-компиляции (в CI/песочницах),
воспроизводя ту же логику флэттеннения, что и internal/service/normalization.go:

Признаки:
  - bitumen_content, filler_content, modifier_content   (содержание по категориям, %)
  - dust_binder_ratio, bitumen_agg_ratio, bitumen_filler_ratio
  - bitumen_content_sq
  - sieve_* (10 сит)
  - theoretical_density

Цели: max_density, bulk_density, water_resistance, rut_depth_mm
(маппинг target_property -> колонка совпадает с Go-версией).
"""
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

# Категории ингредиентов (совпадают с CategoryID в Go: 1 aggregate, 2 binder, 3 filler, 4 modifier)
CATEGORY_MAP = {
    "aggregate": "aggregate",
    "binder": "binder",
    "filler": "filler",
    "modifier": "modifier",
}

# Маппинг названия целевого свойства в колонку цели (как switch в normalization.go)
TARGET_MAP = {
    "max_density": "max_density",
    "bulk_density": "bulk_density",
    "water_resistance": "water_resistance",
    "rut_depth_mm": "rut_depth_mm",
}

SIEVE_COLS = [
    "sieve_31500", "sieve_22400", "sieve_16000", "sieve_11200", "sieve_8000",
    "sieve_5600", "sieve_4000", "sieve_2000", "sieve_0125", "sieve_0063",
]

DEFAULT_TARGETS = ["max_density", "bulk_density", "water_resistance", "rut_depth_mm"]


def flatten_sample(entry: dict) -> Optional[Dict[str, float]]:
    """Превращает один FullSampleSeed в плоский словарь feature->value."""
    sample = entry.get("sample", {})
    if not sample.get("is_valid_for_training", 0):
        return None

    recipe = entry.get("recipe", [])
    gran = entry.get("granulometric", {})

    agg_c = bit_c = fill_c = mod_c = 0.0
    agg_d = bit_d = fill_d = 0.0

    for comp in recipe:
        cat = comp.get("category_name")
        content = comp.get("content_pct") or 0.0
        dens = comp.get("density")  # может быть null
        if cat == "aggregate":
            agg_c += content
            if dens:
                agg_d = dens
        elif cat == "binder":
            bit_c += content
            if dens:
                bit_d = dens
        elif cat == "filler":
            fill_c += content
            if dens:
                fill_d = dens
        elif cat == "modifier":
            mod_c += content

    record: Dict[str, float] = {}
    total_mass = agg_c + bit_c + fill_c + mod_c

    # 1. Составы (aggregate_content убран из-за линейной зависимости Sum=100%)
    record["bitumen_content"] = bit_c
    record["filler_content"] = fill_c
    record["modifier_content"] = mod_c

    # 2. Отношения
    if bit_c > 1e-10:
        record["dust_binder_ratio"] = fill_c / bit_c
    if agg_c > 1e-10:
        record["bitumen_agg_ratio"] = bit_c / agg_c
    if fill_c > 1e-10:
        record["bitumen_filler_ratio"] = bit_c / fill_c

    record["bitumen_content_sq"] = bit_c * bit_c

    # 3. Гранулометрия
    for col in SIEVE_COLS:
        val = gran.get(col)
        if val is not None:
            record[col] = float(val)

    # 4. Теоретическая плотность
    v_agg = agg_c / agg_d if agg_d > 1e-10 else 0.0
    v_bit = bit_c / bit_d if bit_d > 1e-10 else 0.0
    v_fill = fill_c / fill_d if fill_d > 1e-10 else 0.0
    v_total = v_agg + v_bit + v_fill
    record["theoretical_density"] = total_mass / v_total if v_total > 1e-10 else 0.0

    # 5. Цели
    targets: Dict[str, float] = {}
    for res in entry.get("test_results", []):
        name = res.get("target_property")
        col = TARGET_MAP.get(name)
        if col:
            targets[col] = res.get("property_value")

    if not targets:
        return None

    record.update(targets)
    return record


def build_training_csv(json_path: str, csv_path: str) -> int:
    """Собирает CSV; возвращает число записей."""
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    rows = [r for r in (flatten_sample(e) for e in data) if r]
    if not rows:
        raise RuntimeError(f"No valid samples found in {json_path}")

    feature_cols = sorted({k for r in rows for k in r if k not in DEFAULT_TARGETS})
    header = ["sample_id"] + feature_cols + DEFAULT_TARGETS

    out = Path(csv_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for i, r in enumerate(rows, start=1):
            row = {"sample_id": i}
            row.update(r)
            w.writerow(row)

    print(f"📄 Wrote {len(rows)} samples x {len(feature_cols)} features -> {out}")
    return len(rows)


if __name__ == "__main__":
    root = Path(__file__).parent.parent.parent
    n = build_training_csv(
        str(root / "data" / "full_samples.json"),
        str(root / "export" / "training_data.csv"),
    )
    print(f"OK ({n} rows)")
