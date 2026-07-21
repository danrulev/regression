#!/usr/bin/env python3
"""
visualize_feature_importance.py — Построение матрицы важности признаков для каждого таргета.

Использует RandomForestRegressor для оценки важности признаков,
так как линейная Ridge-регрессия не даёт прямой метрики важности.

Использование:
    python python/visualize_feature_importance.py
    python python/visualize_feature_importance.py --data export/training_data.csv --output-dir export/figures
"""

import argparse
import sys
import json
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score

# Non-interactive backend
matplotlib.use('Agg')

PROJECT_ROOT = Path(__file__).parent.parent.resolve()

# Русские названия признаков
FEATURE_LABELS_RU = {
    # Содержания
    'bitumen_content': 'Содержание битума, %',
    'aggregate_content': 'Содержание заполнителей, %',
    'filler_content': 'Содержание порошка, %',
    'modifier_content': 'Содержание добавок, %',
    # Отношения
    'bitumen_ratio': 'Доля битума (отн. мин. части)',
    'modifier_ratio': 'Доля добавок (отн. смеси)',
    # Плотности
    'bitumen_density': 'Плотность битума, г/см³',
    'aggregate_density': 'Плотность заполнителей, г/см³',
    # Гранулометрия (10 сит)
    'sieve_31500': 'Сито 31,5 мм',
    'sieve_22400': 'Сито 22,4 мм',
    'sieve_16000': 'Сито 16,0 мм',
    'sieve_11200': 'Сито 11,2 мм',
    'sieve_8000': 'Сито 8,0 мм',
    'sieve_5600': 'Сито 5,6 мм',
    'sieve_4000': 'Сито 4,0 мм',
    'sieve_2000': 'Сито 2,0 мм',
    'sieve_0125': 'Сито 0,125 мм',
    'sieve_0063': 'Сито 0,063 мм',
    # Таргеты
    'max_density': 'Максимальная плотность, г/см³',
    'bulk_density': 'Насыпная плотность, г/см³',
    'air_voids_pct': 'Содержание воздушных пустот, %',
    'voids_in_mineral_aggregate_pct': 'Пустоты в минеральном заполнителе, %',
    'bitumen_filled_voids_pct': 'Пустоты, заполненные битумным вяжущим, %',
    'water_resistance': 'Коэффициент водостойкости',
    'rut_depth_mm': 'Средняя глубина колеи, мм'
}

# Текущие 4 таргета
CURRENT_TARGETS = ['max_density', 'bulk_density', 'water_resistance', 'rut_depth_mm']


def load_data(data_path: str, model_params_path: str = None):
    """Загружает данные и определяет признаки."""
    df = pd.read_csv(data_path)
    
    feature_cols = []
    if model_params_path and Path(model_params_path).exists():
        try:
            with open(model_params_path, 'r', encoding='utf-8') as f:
                model_data = json.load(f)
            feature_cols = [c for c in model_data.get('feature_order', []) if c in df.columns]
        except Exception as e:
            print(f"⚠️  Warning: Failed to load model params: {e}")
    
    if not feature_cols:
        exclude = {'sample_id', 'id'} | set(CURRENT_TARGETS)
        feature_cols = [c for c in df.columns 
                       if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
    
    if not feature_cols:
        raise ValueError("No valid features found in CSV.")
    
    X = df[feature_cols].copy()
    y = df[CURRENT_TARGETS].copy()
    
    # Замена NaN на 0
    X = X.fillna(0.0)
    
    return X, y, feature_cols


def plot_feature_importance_matrix(
    X: pd.DataFrame,
    y: pd.DataFrame,
    feature_cols: list,
    output_path: str = None,
    n_estimators: int = 100,
    random_state: int = 42
):
    """
    Строит матрицу важности признаков для всех таргетов.
    Использует RandomForestRegressor для оценки важности.
    """
    print(f"🔍 Training RandomForest models for {len(CURRENT_TARGETS)} targets...")
    
    # Матрица важности: строки = признаки, столбцы = таргеты
    importance_matrix = pd.DataFrame(
        index=feature_cols,
        columns=CURRENT_TARGETS,
        dtype=float
    )
    
    # R² для каждого таргета
    r2_scores = {}
    
    for target in CURRENT_TARGETS:
        print(f"   🎯 {target}...")
        
        # Создаём пайплайн: скалер + RandomForest
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('rf', RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=10,
                min_samples_leaf=5,
                random_state=random_state,
                n_jobs=-1
            ))
        ])
        
        # Обучаем на всех данных для получения важности
        pipeline.fit(X, y[target])
        
        # Извлекаем важность признаков
        rf_model = pipeline.named_steps['rf']
        importance_matrix[target] = rf_model.feature_importances_
        
        # Оцениваем качество через CV
        r2_cv = cross_val_score(pipeline, X, y[target], cv=5, scoring='r2')
        r2_scores[target] = r2_cv.mean()
        print(f"      R² (CV) = {r2_cv.mean():.4f} ± {r2_cv.std():.4f}")
    
    # Нормализуем важность по каждому таргету (чтобы сумма = 1)
    importance_matrix = importance_matrix.div(importance_matrix.sum(axis=0), axis=1)
    
    # Переименовываем индексы и колонки на русские
    importance_matrix_ru = importance_matrix.rename(
        index=FEATURE_LABELS_RU,
        columns=FEATURE_LABELS_RU
    )
    
    # Строим тепловую карту
    plt.rcParams.update({
        'font.size': 10,
        'axes.titlesize': 13,
        'axes.labelsize': 11,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9
    })
    
    fig, ax = plt.subplots(figsize=(14, 10), dpi=300)
    
    # Аннотации: показываем значения только если > 0.05
    annot_matrix = np.empty(importance_matrix_ru.shape, dtype=object)
    for i in range(importance_matrix_ru.shape[0]):
        for j in range(importance_matrix_ru.shape[1]):
            val = importance_matrix_ru.iloc[i, j]
            annot_matrix[i, j] = f"{val:.3f}" if val >= 0.05 else ""
    
    sns.heatmap(
        importance_matrix_ru,
        annot=annot_matrix,
        fmt='',
        cmap='YlOrRd',
        cbar_kws={'label': 'Важность признака (нормализованная)', 'shrink': 0.8},
        ax=ax,
        linewidths=0.5,
        linecolor='gray',
        vmin=0,
        vmax=0.6
    )
    
    ax.set_title('Матрица важности признаков для прогнозирования свойств асфальтобетона', 
                 fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Целевые переменные', fontsize=12, labelpad=10)
    ax.set_ylabel('Признаки', fontsize=12, labelpad=10)
    
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
    plt.setp(ax.get_yticklabels(), rotation=0)
    
    if output_path:
        fig.tight_layout()
        fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✓ Сохранена матрица важности: {output_path}")
    
    plt.close(fig)
    
    return importance_matrix, r2_scores


def plot_top_features_bar(
    importance_matrix: pd.DataFrame,
    output_path: str = None,
    top_n: int = 10
):
    """
    Строит горизонтальные столбчатые диаграммы топ-N признаков для каждого таргета.
    """
    n_targets = len(CURRENT_TARGETS)
    fig, axes = plt.subplots(1, n_targets, figsize=(20, 8), dpi=300)
    
    if n_targets == 1:
        axes = [axes]
    
    for idx, target in enumerate(CURRENT_TARGETS):
        ax = axes[idx]
        
        # Сортируем по важности
        sorted_importance = importance_matrix[target].sort_values(ascending=True)
        top_features = sorted_importance.tail(top_n)
        
        # Русские названия
        top_features_ru = top_features.rename(index=FEATURE_LABELS_RU)
        
        # Цвета: градиент от светлого к тёмному
        colors = plt.cm.YlOrRd(np.linspace(0.3, 0.9, len(top_features_ru)))
        
        top_features_ru.plot(
            kind='barh',
            ax=ax,
            color=colors,
            edgecolor='black',
            linewidth=0.5
        )
        
        ax.set_title(f'{FEATURE_LABELS_RU[target]}', fontsize=11, fontweight='bold')
        ax.set_xlabel('Важность', fontsize=10)
        ax.set_ylabel('')
        ax.grid(axis='x', alpha=0.3, linestyle='--')
        
        # Добавляем значения на столбцы
        for i, (feature, value) in enumerate(top_features_ru.items()):
            ax.text(value, i, f' {value:.3f}', va='center', fontsize=8)
    
    plt.tight_layout()
    
    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✓ Сохранены топ-N признаков: {output_path}")
    
    plt.close(fig)


def print_importance_report(importance_matrix: pd.DataFrame, r2_scores: dict):
    """Выводит текстовый отчёт по важности признаков."""
    print("\n" + "="*70)
    print("📊 ОТЧЁТ ПО ВАЖНОСТИ ПРИЗНАКОВ")
    print("="*70)
    
    for target in CURRENT_TARGETS:
        print(f"\n🎯 {FEATURE_LABELS_RU[target]} (R² = {r2_scores[target]:.4f}):")
        print("-" * 60)
        
        sorted_importance = importance_matrix[target].sort_values(ascending=False)
        top_10 = sorted_importance.head(10)
        
        for i, (feature, importance) in enumerate(top_10.items(), 1):
            label = FEATURE_LABELS_RU.get(feature, feature)
            bar = "█" * int(importance * 50)
            print(f"   {i:2d}. {label:40s} | {importance:.4f} | {bar}")
        
        # Топ корреляции
        print(f"\n   📊 Топ корреляции с {FEATURE_LABELS_RU[target]}:")
        # Здесь можно добавить корреляции, если нужно
    
    print("\n" + "="*70)


def main():
    parser = argparse.ArgumentParser(description='Visualize feature importance for asphalt targets')
    parser.add_argument('--data', type=str, default=str(PROJECT_ROOT / 'export' / 'training_data.csv'))
    parser.add_argument('--model-params', type=str, default=str(PROJECT_ROOT / 'export' / 'model_ridge.json'))
    parser.add_argument('--output-dir', type=str, default=str(PROJECT_ROOT / 'export' / 'figures'))
    parser.add_argument('--n-estimators', type=int, default=100, help='Number of trees in RandomForest')
    parser.add_argument('--top-n', type=int, default=10, help='Number of top features to show')
    
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"📥 Loading data from: {args.data}")
    try:
        X, y, feature_cols = load_data(args.data, args.model_params)
        print(f"   ✓ Loaded {len(X)} samples, {len(feature_cols)} features")
        print(f"   ✓ Targets: {CURRENT_TARGETS}")
    except Exception as e:
        print(f" Error: {e}")
        return 1
    
    # 1. Матрица важности
    print("\n📊 Computing feature importance matrix...")
    importance_matrix, r2_scores = plot_feature_importance_matrix(
        X=X,
        y=y,
        feature_cols=feature_cols,
        output_path=str(output_dir / 'feature_importance_matrix.png'),
        n_estimators=args.n_estimators
    )
    
    # 2. Топ-N признаков для каждого таргета
    print(f"\n📊 Plotting top-{args.top_n} features for each target...")
    plot_top_features_bar(
        importance_matrix=importance_matrix,
        output_path=str(output_dir / f'top_features_bar.png'),
        top_n=args.top_n
    )
    
    # 3. Текстовый отчёт
    print_importance_report(importance_matrix, r2_scores)
    
    print(f"\n✅ Feature importance analysis complete. Output: {output_dir}")
    return 0


if __name__ == '__main__':
    sys.exit(main())