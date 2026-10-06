#!/usr/bin/env python3
"""
utils/data_loader.py — Загрузка сырых данных для обучения.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, List, Optional

DEFAULT_TARGETS = [
    'max_density',
    'bulk_density',
    'rut_depth_mm',
    'water_resistance'
]

EXCLUDED_COLS = ['sample_id', 'id'] + DEFAULT_TARGETS

TARGET_UNITS = {
    'max_density': 'г/cм³',
    'bulk_density': 'г/cм³',
    'rut_depth_mm': 'мм',
    'water_resistance': ''
}

def load_training_data_raw(
    csv_path: str,
    feature_order: Optional[List[str]] = None,
    target_order: Optional[List[str]] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str]]:
    """
    Загружает СЫРЫЕ данные из CSV.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path.absolute()}")
    
    df = pd.read_csv(csv_path)
    print(f"Loaded CSV with {len(df.columns)} columns")
    
    if target_order is None:
        found_targets = [t for t in DEFAULT_TARGETS if t in df.columns]
        if len(found_targets) != len(DEFAULT_TARGETS):
            missing = set(DEFAULT_TARGETS) - set(found_targets)
            raise ValueError(f"Missing standard targets in CSV: {missing}")
        target_order = found_targets
    else:
        missing = [t for t in target_order if t not in df.columns]
        if missing:
            raise ValueError(f"Specified targets not found: {missing}")
            
    print(f"Targets ({len(target_order)}): {target_order}")

    if feature_order is None:
        numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
        feature_order = [c for c in numeric_cols 
                         if c not in target_order and c not in EXCLUDED_COLS]
    else:
        missing = [f for f in feature_order if f not in df.columns]
        if missing:
            raise ValueError(f"Specified features not found: {missing}")

    if not feature_order:
        raise ValueError("No features detected. Check CSV headers.")
        
    print(f"   📈 Features ({len(feature_order)}): {feature_order[:5]}...")

    X = df[feature_order].copy()
    y = df[target_order].copy()
    
    return X, y, feature_order, target_order


def recipe_group_ids(df: pd.DataFrame, feature_cols: List[str]) -> np.ndarray:
    """
    Группирует строки по идентичному составу смеси (все признаки совпадают,
    включая паттерн пропусков). Повторные испытания одного рецепта попадают
    в одну группу — это нужно для честного GroupKFold (без leakage дублей).
    """
    key = df[feature_cols].astype(str).fillna("__NA__").agg("|".join, axis=1)
    return pd.factorize(key)[0]


def aggregate_duplicates(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_cols: List[str],
) -> pd.DataFrame:
    """
    Усредняет целевые значения повторных испытаний одного и того же рецепта.
    Шум измерений остаётся, но одна и та же смесь не «запоминается» моделью
    в разных фолдах CV (это завышало R²).
    """
    grouped = df.groupby(feature_cols, dropna=False, sort=False)[target_cols]
    out = grouped.mean()
    counts = grouped.count().max(axis=1)
    out.attrs["n_unique_recipes"] = len(out)
    print(f"   🧮 Дедупликация: {int(counts.sum())} строк -> {len(out)} уникальных рецептов")
    return out.reset_index()