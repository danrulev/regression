#!/usr/bin/env python3
"""
visualize_results.py — Построение графиков прогноза vs факт для статьи.

Поддерживает:
  • Прогноз на обучающих данных (по умолчанию)
  • Честные прогнозы через Cross-Validation (--cv флаг)
  • Обе модели: Ridge и DecisionTreeRegressor

Использование:
    # Обычный режим (прогноз на тех же данных, на которых обучали)
    python python/visualize_results.py --model export/model_ridge.json --data export/training_data.csv
    
    # Честный режим (CV-прогнозы, как в evaluate_model.py)
    python python/visualize_results.py --model export/model_ridge.json --data export/training_data.csv --cv
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import cross_val_predict
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# 🔧 Non-interactive backend для стабильной работы в скриптах/CI
matplotlib.use('Agg')

# 🔧 Надёжное определение корня проекта
PROJECT_ROOT = Path(__file__).parent.parent.resolve()


# ============================================================================
# 🔮 ФУНКЦИИ ПРЕДСКАЗАНИЯ
# ============================================================================

def _traverse_tree(node: dict, features: dict) -> float:
    """Рекурсивный обход узла дерева решений до листа."""
    if node['type'] == 'leaf':
        return node['value']
    
    feat_val = features.get(node['feature'], 0.0)
    if feat_val <= node['threshold']:
        return _traverse_tree(node['left'], features)
    return _traverse_tree(node['right'], features)


def predict_batch(model_data: dict, X_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Векторизованный прогноз для набора образцов.
    Поддерживает: Ridge, DecisionTreeRegressor
    """
    # 1. Нормализация признаков
    X_norm = pd.DataFrame(index=X_raw.index)
    norm_params = model_data.get('norm_params', {})
    
    for fname in model_data['feature_order']:
        if fname not in X_raw.columns:
            continue
        param = norm_params.get(fname, {})
        mean = param.get('mean', 0.0)
        std = param.get('std', 1.0)
        
        raw_vals = X_raw[fname].values
        norm_vals = np.empty_like(raw_vals, dtype=float)
        valid_mask = ~np.isnan(raw_vals)
        
        if std > 1e-10:
            norm_vals[valid_mask] = (raw_vals[valid_mask] - mean) / std
        else:
            norm_vals[valid_mask] = raw_vals[valid_mask]
        norm_vals[~valid_mask] = 0.0  # Как при обучении
        
        X_norm[fname] = norm_vals
    
    # 2. Определение типа модели
    model_type = model_data.get('model_type')
    if not model_type:
        model_type = 'DecisionTreeRegressor' if 'trees' in model_data else 'Ridge'
        
    predictions = pd.DataFrame(index=X_raw.index)
    
    # 3. Прогноз в зависимости от типа
    if model_type == 'Ridge':
        intercepts = model_data['intercept']
        coefficients = model_data['coefficients']
        
        for target in model_data['target_order']:
            value = np.full(len(X_norm), intercepts[target])
            for fname in model_data['feature_order']:
                if fname in X_norm.columns and fname in coefficients:
                    coef = coefficients[fname].get(target, 0.0)
                    value += coef * X_norm[fname].values
            predictions[target] = value
            
    elif model_type == 'DecisionTreeRegressor':
        trees = model_data['trees']
        for target in model_data['target_order']:
            if target not in trees:
                predictions[target] = np.nan
                continue
            tree = trees[target]
            preds = [_traverse_tree(tree, row.to_dict()) for _, row in X_norm.iterrows()]
            predictions[target] = preds
    else:
        raise ValueError(f"Неподдерживаемый тип модели: {model_type}")
        
    return predictions


def get_cv_predictions(model_data: dict, X_raw: pd.DataFrame, y_true: pd.DataFrame, n_splits: int = 5):
    """
    Получает честные прогнозы через cross_val_predict.
    Возвращает DataFrame с прогнозами, где каждая точка предсказана моделью, которая её не видела.
    """
    from sklearn.model_selection import cross_val_predict
    
    norm_params = model_data.get('norm_params', {})
    feature_order = model_data['feature_order']
    target_order = model_data['target_order']
    model_type = model_data.get('model_type', 'Ridge')
    
    # Создаём скалер с предзаполненными параметрами
    means = [norm_params[f]['mean'] for f in feature_order]
    stds = [norm_params[f]['std'] for f in feature_order]
    
    scaler = StandardScaler()
    scaler.mean_ = np.array(means)
    scaler.scale_ = np.array(stds)
    scaler.n_features_in_ = len(feature_order)
    
    # Создаём базовую модель
    if model_type == 'Ridge':
        base_model = Ridge(alpha=1.0, random_state=42)
    elif model_type == 'DecisionTreeRegressor':
        base_model = DecisionTreeRegressor(random_state=42, max_depth=None)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # MultiOutput если нужно
    if len(target_order) > 1:
        estimator = MultiOutputRegressor(base_model)
    else:
        estimator = base_model
    
    # Пайплайн: скалинг -> модель
    pipeline = Pipeline([('scaler', scaler), ('model', estimator)])
    
    # Кросс-валидационные прогнозы
    y_pred_cv = cross_val_predict(pipeline, X_raw, y_true, cv=n_splits)
    
    return pd.DataFrame(y_pred_cv, columns=target_order, index=X_raw.index)


# ============================================================================
# 📊 ВИЗУАЛИЗАЦИЯ
# ============================================================================

def plot_predicted_vs_actual(
    y_true: pd.Series,
    y_pred: pd.Series,
    target_name: str,
    unit: str,
    gost_min: float = None,
    gost_max: float = None,
    output_path: str = None,
    mode_label: str = "Прогноз"  # "Train" или "CV"
):
    """Строит график прогноз ↔ факт с нормативными границами"""
    fig, ax = plt.subplots(figsize=(6, 6), dpi=300)
    
    # Основная диаграмма рассеяния
    ax.scatter(
        y_true, y_pred, 
        alpha=0.6, edgecolors='black', linewidth=0.3,
        c='steelblue', s=40, label='Образцы'
    )
    
    # Линия идеального прогноза (y = x)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 
            'r--', linewidth=1.5, label='Идеальный прогноз (y = x)')
    
    # Нормативные границы (если заданы)
    if gost_min is not None:
        ax.axhline(y=gost_min, color='orange', linestyle=':', linewidth=1.2, 
                   label=f'Норматив min={gost_min}')
    if gost_max is not None:
        ax.axhline(y=gost_max, color='orange', linestyle=':', linewidth=1.2, 
                   label=f'Норматив max={gost_max}')
    
    ax.set_xlabel(f'Фактическое значение ({unit})', fontsize=10)
    ax.set_ylabel(f'{mode_label} ({unit})', fontsize=10)
    ax.set_title(f'{target_name}', fontsize=11, fontweight='bold')
    ax.legend(loc='lower right', fontsize=8)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_aspect('equal', 'box')
    
    if output_path:
        fig.tight_layout()
        fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✓ Сохранён график: {output_path}")
        
    plt.close(fig)
    return fig


# ============================================================================
#  MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Visualize model predictions')
    parser.add_argument('--model', type=str, default=str(PROJECT_ROOT / 'export' / 'model_ridge.json'))
    parser.add_argument('--data', type=str, default=str(PROJECT_ROOT / 'export' / 'training_data.csv'))
    parser.add_argument('--output-dir', type=str, default=str(PROJECT_ROOT / 'export' / 'figures'))
    parser.add_argument('--cv', action='store_true', help='Use cross-validation predictions instead of training predictions')
    parser.add_argument('--n-splits', type=int, default=5, help='Number of CV folds (only with --cv)')
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"📥 Loading model: {args.model}")
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"❌ Model file not found: {model_path.absolute()}")
        return 1
        
    with open(model_path, 'r', encoding='utf-8') as f:
        model_data = json.load(f)
        
    print(f"📊 Loading data: {args.data}")
    df = pd.read_csv(args.data)
    
    feature_cols = [c for c in model_data['feature_order'] if c in df.columns]
    target_cols = model_data['target_order']
    
    if not feature_cols or not target_cols:
        print("❌ Не найдены признаки или таргеты в CSV, соответствующие модели.")
        return 1
        
    X_raw = df[feature_cols].copy()
    y_true = df[target_cols].copy()
    
    # 🔀 Выбор режима прогнозирования
    if args.cv:
        print(f"🔄 Making CV predictions ({args.n_splits}-fold)...")
        y_pred = get_cv_predictions(model_data, X_raw, y_true, n_splits=args.n_splits)
        mode_label = "Прогноз (CV)"
        suffix = "_cv"
    else:
        print(f"🔮 Making predictions on training data ({model_data.get('model_type', 'Unknown')})...")
        y_pred = predict_batch(model_data, X_raw)
        mode_label = "Прогноз модели"
        suffix = ""
    
    #  Конфигурация для всех 7 таргетов
    target_config = {
        'max_density': {
            'unit': 'г/см³', 
            'gost_min': 2.3, 'gost_max': 2.8, 
            'name': 'Максимальная плотность'
        },
        'bulk_density': {
            'unit': 'г/см³', 
            'gost_min': 2.2, 'gost_max': 2.7, 
            'name': 'Насыпная плотность'
        },
        'air_voids_pct': {
            'unit': '%', 
            'gost_min': 3.5, 'gost_max': 6.0, 
            'name': 'Пористость по воздушным порам'
        },
        'voids_in_mineral_aggregate_pct': {
            'unit': '%', 
            'gost_min': 12.0, 'gost_max': 20.0, 
            'name': 'Пористость минерального остова (VMA)'
        },
        'bitumen_filled_voids_pct': {
            'unit': '%', 
            'gost_min': 65.0, 'gost_max': 78.0, 
            'name': 'Степень заполнения пор битумом (VFA)'
        },
        'water_resistance': {
            'unit': 'коэф.', 
            'gost_min': 0.85, 'gost_max': 1.0, 
            'name': 'Коэффициент водостойкости'
        },
        'rut_depth_mm': {
            'unit': 'мм', 
            'gost_min': 0.0, 'gost_max': 6.0, 
            'name': 'Глубина колеи (при 60°C)'
        }
    }
    
    print("📊 Generating plots...")
    for target in target_cols:
        cfg = target_config.get(target)
        if not cfg:
            print(f"⚠️  Пропуск таргета '{target}' (нет конфигурации)")
            continue
            
        plot_predicted_vs_actual(
            y_true=y_true[target],
            y_pred=y_pred[target],
            target_name=cfg['name'],
            unit=cfg['unit'],
            gost_min=cfg['gost_min'],
            gost_max=cfg['gost_max'],
            output_path=str(output_dir / f"{target}_predicted_vs_actual{suffix}.png"),
            mode_label=mode_label
        )
    
    mode_msg = " (CROSS-VALIDATION)" if args.cv else " (TRAINING DATA)"
    print(f"\n✅ Visualization complete{mode_msg}. Figures saved to:", output_dir.absolute())
    return 0


if __name__ == '__main__':
    sys.exit(main())