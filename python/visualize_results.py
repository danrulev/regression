#!/usr/bin/env python3
"""
visualize_results.py — Построение графиков прогноза vs факт для статьи.

Поддерживает обе модели: Ridge и DecisionTreeRegressor.
Использование:
    python python/visualize_results.py --model export/model_tree.json --data export/training_data.csv
    python python/visualize_results.py --model export/model_ridge.json --data export/training_data.csv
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
    # sklearn использует <= для левой ветви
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
        X_norm[fname] = (X_raw[fname] - mean) / std if std > 1e-10 else X_raw[fname]
    
    # 2. Определение типа модели
    model_type = model_data.get('model_type')
    if not model_type:
        # Автоопределение, если поле отсутствует в старых экспортах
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
            # Обход дерева для каждого образца
            preds = [
                _traverse_tree(tree, row.to_dict()) 
                for _, row in X_norm.iterrows()
            ]
            predictions[target] = preds
            
    else:
        raise ValueError(f"Неподдерживаемый тип модели: {model_type}")
        
    return predictions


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
    output_path: str = None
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
    
    # Нормативные границы (ГОСТ)
    if gost_min is not None and gost_max is not None:
        ax.axvline(gost_min, color='green', linestyle=':', linewidth=1.2)
        ax.axvline(gost_max, color='green', linestyle=':', linewidth=1.2)
        ax.axhline(gost_min, color='green', linestyle=':', linewidth=1.2)
        ax.axhline(gost_max, color='green', linestyle=':', linewidth=1.2)
        ax.fill_between([gost_min, gost_max], gost_min, gost_max, 
                       color='green', alpha=0.08, label='Нормативная область')
    
    # Метрики
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    metrics_text = (f'R² = {r2:.3f}\n'
                   f'MAE = {mae:.3f} {unit}\n'
                   f'RMSE = {rmse:.3f} {unit}\n'
                   f'n = {len(y_true)}')
    
    ax.text(0.03, 0.97, metrics_text, transform=ax.transAxes, fontsize=9,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.4))
    
    ax.set_xlabel(f'Фактическое значение, {unit}', fontsize=10)
    ax.set_ylabel(f'Прогноз модели, {unit}', fontsize=10)
    ax.set_title(f'{target_name}: прогноз vs факт', fontsize=11, fontweight='bold')
    ax.legend(loc='lower right', fontsize=8)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_aspect('equal', 'box')
    
    if output_path:
        fig.tight_layout()
        fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✓ Сохранён график: {output_path}")
        
    plt.close(fig)  # Освобождаем память
    return fig


# ============================================================================
# 🚀 MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Visualize model predictions')
    parser.add_argument('--model', type=str, default=str(PROJECT_ROOT / 'export' / 'model_tree.json'))
    parser.add_argument('--data', type=str, default=str(PROJECT_ROOT / 'export' / 'training_data.csv'))
    parser.add_argument('--output-dir', type=str, default=str(PROJECT_ROOT / 'export' / 'figures'))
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
    
    print(f"🔮 Making predictions ({model_data.get('model_type', 'Unknown')})...")
    y_pred = predict_batch(model_data, X_raw)
    
    # Конфигурация для каждого таргета
    target_config = {
        'strength_mpa': {'unit': 'МПа', 'gost_min': 2.0, 'gost_max': 7, 'name': 'Предел прочности при сжатии'},
        'density_gcm3': {'unit': 'г/см³', 'gost_min': 2.30, 'gost_max': 2.50, 'name': 'Плотность уплотнённого образца'},
        'water_resistance': {'unit': 'коэф.', 'gost_min': 0.7, 'gost_max': 1, 'name': 'Коэффициент водонасыщения'}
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
            output_path=str(output_dir / f"{target}_predicted_vs_actual.png")
        )
    
    print("\n✅ Visualization complete. Figures saved to:", output_dir.absolute())
    return 0


if __name__ == '__main__':
    sys.exit(main())