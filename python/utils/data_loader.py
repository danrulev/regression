# utils/data_loader.py
import pandas as pd
import json
from pathlib import Path
from typing import Tuple, Dict, List, Optional

# =============================================================================
# 🎯 ЦЕЛЕВЫЕ ПЕРЕМЕННЫЕ (соответствуют target_properties.name в БД)
# =============================================================================

# Все возможные таргеты из вашей схемы
ALL_TARGETS = [
    'bulk_density',                      # Объемная плотность, г/см³
    'max_density',                       # Максимальная плотность, г/см³
    'air_voids',                         # Содержание воздушных пустот, %
    'voids_in_mineral_aggregate',        # Пустоты в минеральном заполнителе (ПМЗ), %
    'voids_filled_with_bitumen_binders', # Пустоты, заполненные битумом (ПБВ), %
    'average_track_depth',               # Средняя глубина колеи, мм
    'water_resistance',                  # Коэффициент водостойкости
    'marshall_destructive_load',         # Разрушающая нагрузка по Маршаллу, Н
    'marshall_deformation',              # Деформация по Маршаллу, мм
]

# Таргеты по умолчанию (основные для прогнозирования)
# Можно переопределить через параметр target_order
DEFAULT_TARGETS = [
    'bulk_density',
    'air_voids', 
    'water_resistance',
]

# Колонки, которые нужно ИСКЛЮЧИТЬ из признаков (не являются фичами)
EXCLUDED_COLS = [
    'sample_id', 'id',  # ID образцов
] + ALL_TARGETS  # Исключаем все возможные таргеты из признаков


def load_training_data_raw(
    csv_path: str,
    feature_order: Optional[List[str]] = None,
    target_order: Optional[List[str]] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str]]:
    """
    Загружает СЫРЫЕ данные для обучения из CSV.
    
    Args:
        csv_path: Путь к CSV-файлу с данными
        feature_order: Явный список признаков (если None — автоопределение)
        target_order: Явный список таргетов (если None — автоопределение)
    
    Returns:
        X: DataFrame с признаками
        y: DataFrame с таргетами
        feature_order: Список имён признаков
        target_order: Список имён таргетов
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path.absolute()}")
    
    df = pd.read_csv(csv_path)
    print(f"📄 Loaded CSV: {csv_path.name} | Shape: {df.shape}")
    print(f"📋 Columns found: {list(df.columns)}")
    
    # ========================================================================
    # 1. Определение таргетов
    # ========================================================================
    if target_order is None:
        # Автоопределение: ищем таргеты из списка ALL_TARGETS, которые есть в CSV
        found_targets = [t for t in ALL_TARGETS if t in df.columns]
        
        if not found_targets:
            # Если ни один из известных таргетов не найден — пробуем эвристику
            numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
            candidate_targets = [
                c for c in numeric_cols 
                if c not in EXCLUDED_COLS and c not in (feature_order or [])
            ]
            # Берём не более 3-х, если сработала эвристика
            if len(candidate_targets) > 3:
                print(f"⚠️  Warning: Auto-detected {len(candidate_targets)} potential targets. Using first 3.")
                candidate_targets = candidate_targets[:3]
            found_targets = candidate_targets
        
        if not found_targets:
            available = [c for c in df.columns if c not in ['sample_id', 'id']]
            raise ValueError(
                f"Could not detect target columns.\n"
                f"Available numeric columns: {available}\n"
                f"Expected targets from schema: {ALL_TARGETS}\n"
                f"Please specify --targets explicitly."
            )
        
        target_order = found_targets
        print(f"🎯 Auto-detected Targets ({len(target_order)}): {target_order}")
        
    else:
        # Проверка: все указанные таргеты должны быть в файле
        missing = [t for t in target_order if t not in df.columns]
        if missing:
            available = [c for c in df.columns if c in ALL_TARGETS]
            raise ValueError(
                f"Specified targets not found in CSV: {missing}\n"
                f"Available targets in file: {available}\n"
                f"All valid targets: {ALL_TARGETS}"
            )
        print(f"🎯 Using Specified Targets ({len(target_order)}): {target_order}")

    # ========================================================================
    # 2. Определение признаков (Features)
    # ========================================================================
    if feature_order is None:
        # Автоопределение: все числовые колонки, кроме таргетов и исключённых
        numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
        feature_order = [
            c for c in numeric_cols 
            if c not in target_order and c not in EXCLUDED_COLS
        ]
        print(f"📈 Auto-detected Features ({len(feature_order)}): {feature_order}")
        
    else:
        # Проверка: все указанные фичи должны быть в файле
        missing = [f for f in feature_order if f not in df.columns]
        if missing:
            available = [c for c in df.columns if c in numeric_cols]
            raise ValueError(
                f"Specified features not found in CSV: {missing}\n"
                f"Available numeric columns: {available}"
            )
        print(f"📈 Using Specified Features ({len(feature_order)})")

    # ========================================================================
    # 3. Финальная валидация
    # ========================================================================
    if not feature_order:
        raise ValueError("No features found to train on. Check EXCLUDED_COLS or CSV content.")
    if not target_order:
        raise ValueError("No targets found to predict. Check target_order or CSV content.")

    # Извлекаем данные
    X = df[feature_order].copy()
    y = df[target_order].copy()
    
    # Удаляем строки с пропусками в признаках или таргетах
    initial_len = len(df)
    mask = X.notna().all(axis=1) & y.notna().all(axis=1)
    X = X[mask].reset_index(drop=True)
    y = y[mask].reset_index(drop=True)
    dropped = initial_len - len(X)
    if dropped > 0:
        print(f"🧹 Dropped {dropped} rows with missing values ({initial_len} → {len(X)})")
    
    if X.empty or y.empty:
        raise ValueError("Resulting X or y DataFrame is empty after cleaning.")

    print(f"✅ Data ready: X{X.shape}, y{y.shape}")
    return X, y, feature_order, target_order


def load_sample_for_prediction(
    sample_data: Dict,
    norm_params: Dict,
    feature_order: List[str]
) -> pd.DataFrame:
    """
    Подготавливает один образец для прогноза: извлекает признаки и применяет нормализацию.
    
    Args:
        sample_data: Словарь {feature_name: raw_value}
        norm_params: Параметры нормализации из обучения {feature_name: {mean, std, method}}
        feature_order: Список признаков в том же порядке, что при обучении
    
    Returns:
        DataFrame с одной строкой нормализованных признаков
    """
    normalized = {}
    
    for fname in feature_order:
        raw_value = sample_data.get(fname, 0.0)
        params = norm_params.get(fname, {})
        
        if params.get('method') == 'zscore':
            std = params.get('std', 1.0)
            mean = params.get('mean', 0.0)
            # Защита от деления на ноль и константных признаков
            if std > 1e-10:
                normalized[fname] = (raw_value - mean) / std
            else:
                normalized[fname] = 0.0  # Константный признак → 0 после нормализации
        else:
            # Без нормализации или неизвестный метод — используем как есть
            normalized[fname] = raw_value
    
    # Возвращаем DataFrame с гарантированным порядком колонок
    return pd.DataFrame([normalized], columns=feature_order)


def save_normalization_params(
    feature_params: Dict[str, Dict],
    target_params: Dict[str, Dict],
    feature_order: List[str],
    target_order: List[str],
    output_path: str
) -> None:
    """
    Сохраняет параметры нормализации в JSON для использования при инференсе.
    """
    params = {
        'feature_params': feature_params,
        'target_params': target_params,
        'feature_order': feature_order,
        'target_order': target_order,
        'schema_version': '1.0',
        'targets_schema': ALL_TARGETS,
    }
    
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(params, f, indent=2, ensure_ascii=False)
    
    print(f"💾 Saved normalization params to: {output_path}")


def load_normalization_params(input_path: str) -> Dict:
    """
    Загружает параметры нормализации из JSON.
    """
    input_file = Path(input_path)
    if not input_file.exists():
        raise FileNotFoundError(f"Params file not found: {input_path}")
    
    with open(input_file, 'r', encoding='utf-8') as f:
        params = json.load(f)
    
    # Валидация структуры
    required_keys = ['feature_params', 'feature_order', 'target_order']
    missing = [k for k in required_keys if k not in params]
    if missing:
        raise ValueError(f"Invalid params file. Missing keys: {missing}")
    
    print(f"📦 Loaded normalization params: {len(params['feature_params'])} features, {len(params['target_order'])} targets")
    return params