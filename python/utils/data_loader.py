# utils/data_loader.py
import pandas as pd
import json
from pathlib import Path
from typing import Tuple, Dict, List

def load_training_data(
    csv_path: str,
    params_path: str
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict, List[str], List[str]]:
    """
    Загружает данные для обучения.
    
    Args:
        csv_path: Путь к CSV файлу с нормализованными данными
        params_path: Путь к JSON файлу с параметрами нормализации
    
    Returns:
        X: DataFrame с признаками (нормализованными)
        y: DataFrame с целевыми переменными (в исходных единицах)
        norm_params: параметры нормализации для инференса в Go
        feature_order: порядок признаков (важен для Go)
        target_order: порядок таргетов (важен для Go)
    
    Raises:
        FileNotFoundError: Если файлы не найдены
        ValueError: Если данные некорректны
    """
    # 🔧 Преобразуем в Path для надёжности
    csv_path = Path(csv_path)
    params_path = Path(params_path)
    
    # Проверяем существование файлов
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path.absolute()}")
    if not params_path.exists():
        raise FileNotFoundError(f"Params file not found: {params_path.absolute()}")
    
    # Загружаем нормализованные данные
    df = pd.read_csv(csv_path)
    
    # Загружаем параметры нормализации
    with open(params_path, 'r', encoding='utf-8') as f:
        norm_config = json.load(f)
    
    # Извлекаем порядок колонок
    feature_order = norm_config['feature_order']
    target_order = norm_config['target_order']
    
    # Проверяем что все колонки есть в CSV
    missing_features = set(feature_order) - set(df.columns)
    if missing_features:
        raise ValueError(f"Missing features in CSV: {missing_features}")
    
    missing_targets = set(target_order) - set(df.columns)
    if missing_targets:
        raise ValueError(f"Missing targets in CSV: {missing_targets}")
    
    # Разделяем признаки и таргеты
    X = df[feature_order].copy()
    y = df[target_order].copy()
    
    return X, y, norm_config['feature_params'], feature_order, target_order


def load_sample_for_prediction(
    sample_data: Dict,
    norm_params: Dict,
    feature_order: List[str]
) -> pd.DataFrame:
    """
    Подготавливает один образец для прогноза (нормализация + порядок признаков).
    
    Args:
        sample_data: dict с признаками (сырые значения)
        norm_params: параметры нормализации из обучения
        feature_order: порядок признаков
    
    Returns:
        DataFrame с одним нормализованным образцом
    """
    # Нормализация (Z-score)
    normalized = {}
    for fname in feature_order:
        raw_value = sample_data.get(fname, 0.0)
        params = norm_params.get(fname, {})
        
        if params.get('method') == 'zscore' and params.get('std', 1) > 1e-10:
            normalized[fname] = (raw_value - params['mean']) / params['std']
        else:
            normalized[fname] = raw_value
    
    # Возвращаем в правильном порядке как DataFrame (одна строка)
    return pd.DataFrame([normalized], columns=feature_order)