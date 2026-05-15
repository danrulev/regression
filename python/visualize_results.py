#!/usr/bin/env python3
"""
visualize_results.py — Построение графиков прогноза для статьи.

Использование:
    python visualize_results.py --model ../export/model_coeffs.json --data ../export/training_data.csv
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Добавляем utils в path
sys.path.insert(0, str(Path(__file__).parent))
from utils.data_loader import load_training_data, load_sample_for_prediction


def load_model_for_prediction(model_path: str):
    """Загружает модель из JSON для локального прогнозирования"""
    with open(model_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def predict_batch(model_data: dict, X_raw: pd.DataFrame) -> pd.DataFrame:
    """Векторизованный прогноз для набора образцов"""
    # Нормализация признаков
    X_norm = pd.DataFrame(index=X_raw.index)
    for fname in model_data['feature_order']:
        if fname not in X_raw.columns:
            continue
        param = model_data['norm_params'].get(fname, {})
        mean, std = param.get('mean', 0), param.get('std', 1)
        if std > 1e-10:
            X_norm[fname] = (X_raw[fname] - mean) / std
        else:
            X_norm[fname] = X_raw[fname]
    
    # Прогноз: Y = intercept + X @ coef
    predictions = {}
    for target in model_data['target_order']:
        value = np.full(len(X_norm), model_data['intercept'][target])
        for fname in model_data['feature_order']:
            if fname in X_norm.columns and fname in model_data['coefficients']:
                coef = model_data['coefficients'][fname].get(target, 0)
                value += coef * X_norm[fname].values
        predictions[target] = value
    
    return pd.DataFrame(predictions, index=X_raw.index)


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
    scatter = ax.scatter(
        y_true, y_pred, 
        alpha=0.6, edgecolors='black', linewidth=0.3,
        c='steelblue', s=35, label='Образцы'
    )
    
    # Линия идеального прогноза (y = x)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 
            'r--', linewidth=1.5, label='Идеальный прогноз (y = x)')
    
    # Нормативные границы (если заданы)
    if gost_min is not None and gost_max is not None:
        ax.axvline(gost_min, color='green', linestyle=':', linewidth=1, label='ГОСТ диапазон')
        ax.axvline(gost_max, color='green', linestyle=':', linewidth=1)
        ax.axhline(gost_min, color='green', linestyle=':', linewidth=1)
        ax.axhline(gost_max, color='green', linestyle=':', linewidth=1)
        # Залинка допустимой области
        ax.fill_between([gost_min, gost_max], gost_min, gost_max, 
                       color='green', alpha=0.05, label='Нормативная область')
    
    # Метрики на графике
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    metrics_text = (f'R² = {r2:.3f}\n'
                   f'MAE = {mae:.3f} {unit}\n'
                   f'RMSE = {rmse:.3f} {unit}\n'
                   f'n = {len(y_true)}')
    
    ax.text(0.03, 0.97, metrics_text, transform=ax.transAxes, fontsize=9,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    # Оформление
    ax.set_xlabel(f'Фактическое значение, {unit}', fontsize=10)
    ax.set_ylabel(f'Прогноз модели, {unit}', fontsize=10)
    ax.set_title(f'{target_name}: прогноз vs факт', fontsize=11, fontweight='bold')
    ax.legend(loc='lower right', fontsize=8)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_aspect('equal', 'box')
    
    # Сохранение
    if output_path:
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Сохранён график: {output_path}")
    plt.show()
    return fig


def main():
    parser = argparse.ArgumentParser(description='Visualize model predictions')
    parser.add_argument('--model', type=str, default='../export/model_coeffs.json',
                        help='Path to exported model JSON')
    parser.add_argument('--data', type=str, default='../export/training_data.csv',
                        help='Path to original data with targets')
    parser.add_argument('--output-dir', type=str, default='../export/figures',
                        help='Directory for saving figures')
    args = parser.parse_args()
    
    # Создаём директорию для графиков
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Загружаем модель и данные
    print("📥 Loading model and data...")
    model_data = load_model_for_prediction(args.model)
    
    # Загружаем исходные данные (с целевыми переменными)
    df = pd.read_csv(args.data)
    
    # Выделяем признаки и таргеты (согласно порядку из модели)
    feature_cols = [c for c in model_data['feature_order'] if c in df.columns]
    target_cols = model_data['target_order']
    
    X_raw = df[feature_cols].copy()
    y_true = df[target_cols].copy()
    
    # Прогноз
    print("🔮 Making predictions...")
    y_pred = predict_batch(model_data, X_raw)
    
    # Конфигурация для каждого таргета: (единица, ГОСТ-диапазон)
    target_config = {
        'strength_mpa': {'unit': 'МПа', 'gost_min': 2.0, 'gost_max': 4.5, 'name': 'Предел прочности при сжатии'},
        'density_gcm3': {'unit': 'г/см³', 'gost_min': 2.30, 'gost_max': 2.50, 'name': 'Плотность уплотнённого образца'},
        'water_resistance': {'unit': 'коэф.', 'gost_min': 0.5, 'gost_max': 0.9, 'name': 'Коэффициент водонасыщения'}
    }
    
    # Построение графиков
    print("📊 Generating plots...")
    for target in target_cols:
        if target not in target_config:
            continue
        cfg = target_config[target]
        
        plot_predicted_vs_actual(
            y_true=y_true[target],
            y_pred=y_pred[target],
            target_name=cfg['name'],
            unit=cfg['unit'],
            gost_min=cfg['gost_min'],
            gost_max=cfg['gost_max'],
            output_path=f"{args.output_dir}/{target}_predicted_vs_actual.png"
        )
    
    # Дополнительный график: матрица корреляций признаков (для раздела "Материалы и методы")
    print("📈 Generating correlation heatmap...")
    plt.figure(figsize=(10, 8), dpi=300)
    corr_matrix = X_raw.corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
    plt.title('Матрица корреляций входных признаков', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{args.output_dir}/feature_correlation_heatmap.png", dpi=300, bbox_inches='tight')
    print(f"✓ Сохранена матрица корреляций: {args.output_dir}/feature_correlation_heatmap.png")
    plt.show()
    
    print("\n✅ Visualization complete. Figures saved to:", args.output_dir)
    return 0


if __name__ == '__main__':
    sys.exit(main())