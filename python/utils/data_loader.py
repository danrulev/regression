# utils/data_loader.py
import pandas as pd
import json
from pathlib import Path
from typing import Tuple, Dict, List, Optional

# 🔧 ОБНОВЛЕНО: 7 новых таргетов по ГОСТ Р 58406.2-2020
DEFAULT_TARGETS = [
    'max_density',       # Максимальная плотность, г/см³
    'bulk_density',      # Объёмная плотность, г/см³
    'air_voids',         # Воздушные пустоты (VIM), %
    'vma',               # Пустоты в минеральном заполнителе, %
    'vfb',               # Пустоты, заполненные битумом, %
    'rut_depth',         # Средняя глубина колеи, мм
    'water_resistance'   # Коэффициент водостойкости
]

# 🔧 Физические границы для sanity-check (используются в Go и при валидации)
PHYSICAL_BOUNDS = {
    'max_density':      (2.3, 2.6),
    'bulk_density':     (2.2, 2.5),
    'air_voids':        (1.5, 6.0),
    'vma':              (10.0, 20.0),
    'vfb':              (60.0, 90.0),
    'rut_depth':        (0.0, 10.0),
    'water_resistance': (0.7, 1.0),
}

# Признаки, которые нужно ИСКЛЮЧИТЬ из features (ID, таргеты и т.д.)
EXCLUDED_COLS = ['sample_id', 'id'] + DEFAULT_TARGETS


def load_training_data_raw(
    csv_path: str,
    feature_order: Optional[List[str]] = None,
    target_order: Optional[List[str]] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str]]:
    """
    Загружает СЫРЫЕ данные для обучения из CSV.
    Возвращает X (сырые признаки), y (таргеты), списки имен колонок.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path.absolute()}")
    
    df = pd.read_csv(csv_path)
    print(f"   📄 CSV Columns found: {list(df.columns)}")
    
    # 1. Определение таргетов
    if target_order is None:
        # 🔧 Ищем стандартные таргеты в порядке DEFAULT_TARGETS
        found_targets = [t for t in DEFAULT_TARGETS if t in df.columns]
        
        if not found_targets:
            # Fallback: ищем все числовые колонки, кроме исключенных
            numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
            found_targets = [c for c in numeric_cols 
                           if c not in EXCLUDED_COLS and c not in (feature_order or [])]
            if len(found_targets) > len(DEFAULT_TARGETS):
                print(f"   ⚠️  Warning: Auto-detected {len(found_targets)} targets. "
                      f"Using first {len(DEFAULT_TARGETS)}.")
                found_targets = found_targets[:len(DEFAULT_TARGETS)]
        
        if not found_targets:
            raise ValueError(f"Could not detect target columns. "
                           f"Available: {list(df.columns)}. Please specify --targets.")
        
        target_order = found_targets
        print(f"   🎯 Detected Targets ({len(target_order)}): {target_order}")
    else:
        # Проверка, что указанные таргеты есть в файле
        missing = [t for t in target_order if t not in df.columns]
        if missing:
            raise ValueError(f"Specified targets not found in CSV: {missing}")
        print(f"   🎯 Using Specified Targets: {target_order}")

    # 2. Определение признаков (Features)
    if feature_order is None:
        numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
        feature_order = [c for c in numeric_cols 
                        if c not in target_order and c not in EXCLUDED_COLS]
        print(f"   📈 Detected Features ({len(feature_order)}): {feature_order}")
    else:
        missing = [f for f in feature_order if f not in df.columns]
        if missing:
            raise ValueError(f"Specified features not found in CSV: {missing}")
        print(f"   📈 Using Specified Features ({len(feature_order)})")

    # Финальная проверка
    if not feature_order:
        raise ValueError("No features found to train on.")
    if not target_order:
        raise ValueError("No targets found to predict.")

    X = df[feature_order].copy()
    y = df[target_order].copy()
    
    # 🔧 Проверка на пустые данные и аномалии
    if X.empty or y.empty:
        raise ValueError("Resulting X or y DataFrame is empty.")
    
    # Проверка на NaN в таргетах
    nan_counts = y.isna().sum()
    if nan_counts.any():
        print(f"   ⚠️  NaN values in targets: {dict(nan_counts[nan_counts > 0])}")
        # Заполняем медианой для устойчивости
        for col in y.columns:
            if y[col].isna().any():
                median_val = y[col].median()
                y[col] = y[col].fillna(median_val)
                print(f"      Filled NaN in {col} with median={median_val:.4f}")

    return X, y, feature_order, target_order


def load_sample_for_prediction(
    sample_data: Dict,
    norm_params: Dict,
    feature_order: List[str]
) -> pd.DataFrame:
    """
    Подготавливает один образец для прогноза (нормализует по переданным параметрам).
    """
    normalized = {}
    for fname in feature_order:
        raw_value = sample_data.get(fname, 0.0)
        params = norm_params.get(fname, {})
        
        if params.get('method') == 'zscore':
            std = params.get('std', 1.0)
            mean = params.get('mean', 0.0)
            if std > 1e-10:
                normalized[fname] = (raw_value - mean) / std
            else:
                normalized[fname] = raw_value
        else:
            normalized[fname] = raw_value
    
    return pd.DataFrame([normalized], columns=feature_order)