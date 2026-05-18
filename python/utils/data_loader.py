# utils/data_loader.py
import pandas as pd
import json
from pathlib import Path
from typing import Tuple, Dict, List, Optional

# Стандартные имена колонок, если они не переданы явно
DEFAULT_TARGETS = ['strength_mpa', 'density_gcm3', 'water_resistance']
# Признаки, которые нужно ИСКЛЮЧИТЬ из features (ID, таргеты и т.д.)
EXCLUDED_COLS = ['sample_id', 'id', 'strength_mpa', 'density_gcm3', 'water_resistance']

def load_training_data_raw(
    csv_path: str,
    feature_order: Optional[List[str]] = None,
    target_order: Optional[List[str]] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str]]:
    """
    Загружает СЫРЫЕ данные для обучения из CSV.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path.absolute()}")
    
    df = pd.read_csv(csv_path)
    print(f"   📄 CSV Columns found: {list(df.columns)}")
    
    # 1. Определение таргетов
    if target_order is None:
        # Пробуем найти стандартные таргеты
        found_targets = [t for t in DEFAULT_TARGETS if t in df.columns]
        if not found_targets:
            # Если стандартных нет, ищем все числовые колонки, кроме исключенных
            # Это запасной вариант, но лучше использовать явный список
            numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
            found_targets = [c for c in numeric_cols if c not in EXCLUDED_COLS and c not in (feature_order or [])]
            # Ограничимся первыми 3-мя, если нашли много лишнего
            if len(found_targets) > 3:
                print(f"   ⚠️  Warning: Auto-detected too many targets ({len(found_targets)}). Using first 3: {found_targets[:3]}")
                found_targets = found_targets[:3]
        
        if not found_targets:
            raise ValueError(f"Could not detect target columns. Available: {list(df.columns)}. Please specify --targets.")
        
        target_order = found_targets
        print(f"   🎯 Detected Targets: {target_order}")
    else:
        # Проверка, что указанные таргеты есть в файле
        missing = [t for t in target_order if t not in df.columns]
        if missing:
            raise ValueError(f"Specified targets not found in CSV: {missing}")
        print(f"   🎯 Using Specified Targets: {target_order}")

    # 2. Определение признаков (Features)
    if feature_order is None:
        # Берем все числовые колонки, исключая таргеты и ID
        numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
        feature_order = [c for c in numeric_cols if c not in target_order and c not in EXCLUDED_COLS]
        print(f"   📈 Detected Features ({len(feature_order)}): {feature_order}")
    else:
        # Проверка, что указанные фичи есть в файле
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
    
    # Проверка на пустые данные
    if X.empty or y.empty:
        raise ValueError("Resulting X or y DataFrame is empty.")

    return X, y, feature_order, target_order


def load_sample_for_prediction(
    sample_data: Dict,
    norm_params: Dict,
    feature_order: List[str]
) -> pd.DataFrame:
    """
    Подготавливает один образец для прогноза.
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