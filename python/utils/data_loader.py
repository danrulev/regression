#!/usr/bin/env python3
"""
utils/data_loader.py — Загрузка сырых данных для обучения.
Адаптировано под 7 новых таргетов и динамический набор признаков (включая 10 сит).
"""
import pandas as pd
from pathlib import Path
from typing import Tuple, List, Optional

# 7 новых целевых переменных в точном соответствии с Go-кодом
DEFAULT_TARGETS = [
    'max_density',
    'bulk_density',
    'air_voids_pct',
    'voids_in_mineral_aggregate_pct',
    'bitumen_filled_voids_pct',
    'water_resistance',
    'rut_depth_mm'
]

EXCLUDED_COLS = ['sample_id', 'id'] + DEFAULT_TARGETS

# Единицы измерения для красивого вывода метрик в консоль
TARGET_UNITS = {
    'max_density': 'g/cm³',
    'bulk_density': 'g/cm³',
    'air_voids_pct': '%',
    'voids_in_mineral_aggregate_pct': '%',
    'bitumen_filled_voids_pct': '%',
    'water_resistance': 'coef',
    'rut_depth_mm': 'mm'
}

def load_training_data_raw(
    csv_path: str,
    feature_order: Optional[List[str]] = None,
    target_order: Optional[List[str]] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str]]:
    """
    Загружает СЫРЫЕ данные из CSV.
    Возвращает X, y, список признаков и таргетов.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path.absolute()}")
    
    df = pd.read_csv(csv_path)
    print(f"   📄 Loaded CSV with {len(df.columns)} columns")
    
    # 1. Определение таргетов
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
            
    print(f"   🎯 Targets ({len(target_order)}): {target_order}")

    # 2. Определение признаков (автоматически подхватит все 10 новых сит и ratios)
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


def load_sample_for_prediction(
    sample_features: dict,
    norm_params: dict,
    feature_order: List[str]
) -> pd.DataFrame:
    """
    Применяет сохраненные параметры нормализации к одному образцу (для тестов).
    В Go это делает TransformOne / Predict.
    """
    normalized = {}
    for fname in feature_order:
        raw_value = sample_features.get(fname, 0.0)
        params = norm_params.get(fname, {})
        
        mean = params.get('mean', 0.0)
        std = params.get('std', 1.0)
        
        if std > 1e-10:
            normalized[fname] = (raw_value - mean) / std
        else:
            normalized[fname] = raw_value
            
    return pd.DataFrame([normalized], columns=feature_order)