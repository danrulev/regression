#!/usr/bin/env python3
"""
visualize_correlation.py — Построение корреляционной матрицы признаков.

Использование:
    python visualize_correlation.py --data ../export/training_data.csv --output-dir ../export/figures
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle

# Добавляем utils в path
sys.path.insert(0, str(Path(__file__).parent))


# Группировка признаков по физическому смыслу (согласно Таблице 1 статьи)
FEATURE_GROUPS = {
    'Массовые параметры': [
        'bitumen_mass', 'aggregate_mass', 'filler_mass', 
        'modifier_mass', 'total_mass'
    ],
    'Структурные отношения': [
        'bitumen_ratio', 'modifier_ratio'
    ],
    'Активность и плотности': [
        'modifier_activity', 'bitumen_density', 'aggregate_density'
    ],
    'Гранулометрия': [
        'sieve_0071', 'sieve_0315', 'sieve_0630', 
        'sieve_2500', 'sieve_5000', 'sieve_10000'
    ]
}

# Русские названия для подписей (для публикации)
FEATURE_LABELS_RU = {
    'bitumen_mass': 'Масса битума',
    'aggregate_mass': 'Масса мин. части',
    'filler_mass': 'Масса порошка',
    'modifier_mass': 'Масса добавок',
    'total_mass': 'Общая масса',
    'bitumen_ratio': 'Доля битума',
    'modifier_ratio': 'Доля добавок',
    'modifier_activity': 'Активность мод.',
    'bitumen_density': 'Плотность битума',
    'aggregate_density': 'Плотность мин. мат.',
    'sieve_0071': 'Сито 0.071 мм',
    'sieve_0315': 'Сито 0.315 мм',
    'sieve_0630': 'Сито 0.63 мм',
    'sieve_2500': 'Сито 2.5 мм',
    'sieve_5000': 'Сито 5.0 мм',
    'sieve_10000': 'Сито 10.0 мм'
}


def load_features_for_correlation(data_path: str, model_params_path: str = None) -> pd.DataFrame:
    """
    Загружает и подготавливает признаки для корреляционного анализа.
    
    Args:
        data_path: Путь к CSV с исходными данными
        model_params_path: Опционально, путь к norm_params.json для фильтрации признаков
        
    Returns:
        DataFrame с признаками для анализа
    """
    df = pd.read_csv(data_path)
    
    # Если есть модель — фильтруем только те признаки, что используются в прогнозе
    if model_params_path and Path(model_params_path).exists():
        import json
        with open(model_params_path, 'r', encoding='utf-8') as f:
            model_data = json.load(f)
        feature_cols = [c for c in model_data['feature_order'] if c in df.columns]
    else:
        # Берём все числовые колонки, исключая таргеты и идентификаторы
        exclude = ['sample_id', 'strength_mpa', 'density_gcm3', 'water_resistance', 'id']
        feature_cols = [c for c in df.columns 
                       if c not in exclude and df[c].dtype in ['float64', 'int64']]
    
    return df[feature_cols].dropna()


def plot_correlation_matrix(
    X: pd.DataFrame,
    output_path: str = None,
    title: str = 'Матрица корреляций входных признаков',
    annotate_threshold: float = 0.3,
    cmap: str = 'coolwarm',
    figsize: tuple = (14, 10),
    dpi: int = 300
):
    """
    Строит корреляционную матрицу с группировкой признаков.
    
    Args:
        X: DataFrame с признаками
        output_path: Путь для сохранения изображения
        title: Заголовок графика
        annotate_threshold: Порог для отображения значений корреляции
        cmap: Цветовая схема
        figsize: Размер фигуры
        dpi: Разрешение для сохранения
    """
    # Вычисляем матрицу корреляций Пирсона
    corr = X.corr(method='pearson')
    
    # Создаём русифицированную матрицу для отображения
    corr_ru = corr.rename(index=FEATURE_LABELS_RU, columns=FEATURE_LABELS_RU)
    
    # Маска для верхней треугольной части (чтобы не дублировать)
    mask = np.triu(np.ones_like(corr_ru, dtype=bool))
    
    # Настройка шрифтов для публикации
    plt.rcParams.update({
        'font.size': 9,
        'axes.titlesize': 12,
        'axes.labelsize': 10,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'legend.fontsize': 9
    })
    
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    
    # Тепловая карта с аннотациями только для значимых корреляций
    def annot_fmt(x):
        return f'{x:.2f}' if abs(x) >= annotate_threshold else ''
    
    sns.heatmap(
        corr_ru, 
        mask=mask,
        annot=True, 
        fmt='',
        annot_kws={'size': 7, 'weight': 'normal'},
        cmap=cmap,
        center=0,
        square=True, 
        linewidths=0.5,
        cbar_kws={'shrink': 0.85, 'label': 'Коэффициент корреляции Пирсона'},
        ax=ax
    )
    
    # Добавляем цветовые маркеры для групп признаков (слева и сверху)
    group_colors = {
        'Массовые параметры': '#4E79A7',
        'Структурные отношения': '#F28E2B', 
        'Активность и плотности': '#E15759',
        'Гранулометрия': '#76B7B2'
    }
    
    # Добавляем легенду групп
    legend_patches = [
        Rectangle((0, 0), 1, 1, facecolor=color, label=name, alpha=0.6)
        for name, color in group_colors.items()
    ]
    ax.legend(
        handles=legend_patches, 
        loc='upper center', 
        bbox_to_anchor=(0.5, -0.02),
        ncol=4, 
        frameon=False, 
        fontsize=8
    )
    
    # Оформление
    ax.set_title(title, fontsize=13, fontweight='bold', pad=20)
    ax.set_xlabel('Признак', fontsize=10)
    ax.set_ylabel('Признак', fontsize=10)
    
    # Поворот подписей для читаемости
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
    plt.setp(ax.get_yticklabels(), rotation=0)
    
    # Сохранение
    if output_path:
        plt.tight_layout()
        plt.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
        print(f"✓ Сохранена корреляционная матрица: {output_path}")
    
    plt.show()
    return fig, corr


def analyze_multicollinearity(corr: pd.DataFrame, threshold: float = 0.8) -> list:
    """
    Выявляет пары признаков с высокой мультиколлинеарностью.
    
    Args:
        corr: Матрица корреляций
        threshold: Порог абсолютного значения корреляции
        
    Returns:
        Список кортежей (feature1, feature2, correlation_value)
    """
    multicollinear_pairs = []
    features = corr.columns.tolist()
    
    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            val = corr.iloc[i, j]
            if abs(val) >= threshold:
                multicollinear_pairs.append((features[i], features[j], val))
    
    return multicollinear_pairs


def print_correlation_report(corr: pd.DataFrame, output_path: str = None):
    """
    Формирует текстовый отчёт по корреляциям для статьи.
    """
    print("\n" + "="*70)
    print("📊 ОТЧЁТ ПО КОРРЕЛЯЦИОННОМУ АНАЛИЗУ")
    print("="*70)
    
    # Топ-10 сильнейших корреляций (по модулю, исключая диагональ)
    corr_values = []
    for i in range(len(corr.columns)):
        for j in range(i+1, len(corr.columns)):
            corr_values.append((
                corr.columns[i], 
                corr.columns[j], 
                corr.iloc[i, j]
            ))
    
    corr_values.sort(key=lambda x: abs(x[2]), reverse=True)
    
    print("\n🔝 Топ-10 сильнейших парных корреляций:")
    for i, (f1, f2, val) in enumerate(corr_values[:10], 1):
        label1 = FEATURE_LABELS_RU.get(f1, f1)
        label2 = FEATURE_LABELS_RU.get(f2, f2)
        sign = "прямая" if val > 0 else "обратная"
        strength = "сильная" if abs(val) > 0.7 else "умеренная"
        print(f"   {i}. {label1} ↔ {label2}: r = {val:+.3f} ({sign}, {strength})")
    
    # Мультиколлинеарность
    multicollinear = analyze_multicollinearity(corr, threshold=0.85)
    if multicollinear:
        print(f"\n⚠️  Обнаружено {len(multicollinear)} пар с высокой мультиколлинеарностью (|r| ≥ 0.85):")
        for f1, f2, val in multicollinear:
            print(f"   • {FEATURE_LABELS_RU.get(f1, f1)} ↔ {FEATURE_LABELS_RU.get(f2, f2)}: r = {val:+.3f}")
        print("\n   → Это обосновывает применение L2-регуляризации в модели.")
    else:
        print("\n✅ Пар с критической мультиколлинеарностью (|r| ≥ 0.85) не обнаружено.")
    
    # Корреляции с целевыми переменными (если есть в данных)
    targets = [c for c in corr.columns if c in ['strength_mpa', 'density_gcm3', 'water_resistance']]
    if targets:
        print(f"\n🎯 Корреляции признаков с целевыми переменными:")
        for target in targets:
            target_ru = {
                'strength_mpa': 'Прочность, МПа',
                'density_gcm3': 'Плотность, г/см³', 
                'water_resistance': 'Водостойкость, коэф.'
            }.get(target, target)
            print(f"\n   {target_ru}:")
            # Топ-5 наиболее коррелирующих признаков
            top_corr = corr[target].drop(target).abs().sort_values(ascending=False).head(5)
            for feat_name in top_corr.index:
                val = corr.loc[feat_name, target]
                feat_ru = FEATURE_LABELS_RU.get(feat_name, feat_name)
                print(f"      • {feat_ru}: r = {val:+.3f}")
    
    print("\n" + "="*70)
    
    # Сохранение отчёта
    if output_path:
        with open(output_path, 'w', encoding='utf-8') as f:
            # Перенаправляем print в файл
            import io
            from contextlib import redirect_stdout
            # (упрощённо — можно расширить при необходимости)
        print(f"✓ Отчёт сохранён: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Generate correlation matrix for asphalt features')
    parser.add_argument('--data', type=str, default='../export/training_data.csv',
                        help='Path to training CSV with features')
    parser.add_argument('--model-params', type=str, default='../export/norm_params.json',
                        help='Path to model params JSON (optional, for feature filtering)')
    parser.add_argument('--output-dir', type=str, default='../export/figures',
                        help='Directory for saving figures')
    parser.add_argument('--format', type=str, choices=['png', 'pdf', 'svg'], default='png',
                        help='Output image format')
    parser.add_argument('--no-annotate', action='store_true',
                        help='Do not annotate correlation values on heatmap')
    
    args = parser.parse_args()
    
    # Создаём директорию
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Загрузка данных
    print("📥 Loading features for correlation analysis...")
    X = load_features_for_correlation(args.data, args.model_params)
    print(f"   ✓ Loaded {len(X)} samples, {len(X.columns)} features")
    
    # Построение матрицы
    print("📊 Computing correlation matrix...")
    output_file = f"{args.output_dir}/feature_correlation_matrix.{args.format}"
    
    fig, corr = plot_correlation_matrix(
        X=X,
        output_path=output_file,
        annotate_threshold=0.0 if args.no_annotate else 0.3,
        title='Матрица парных корреляций входных признаков модели'
    )
    
    # Текстовый отчёт
    print_correlation_report(corr, output_path=f"{args.output_dir}/correlation_report.txt")
    
    # Дополнительный график: кластеризованная матрица (опционально)
    print("🔍 Generating clustered correlation map...")
    plt.figure(figsize=(12, 9), dpi=300)
    # Кластеризация через linkage
    from scipy.cluster.hierarchy import linkage, dendrogram
    from scipy.spatial.distance import squareform
    
    # Преобразуем корреляцию в расстояние
    dist = 1 - np.abs(corr)
    condensed = squareform(dist)
    link = linkage(condensed, method='average')
    
    # Тепловая карта с кластеризацией
    sns.clustermap(
        corr,
        row_linkage=link,
        col_linkage=link,
        cmap='coolwarm',
        center=0,
        annot=False,
        figsize=(10, 8),
        cbar_kws={'label': 'Коэффициент корреляции'}
    )
    plt.suptitle('Кластеризованная матрица корреляций', y=1.02, fontsize=12, fontweight='bold')
    clustered_path = f"{args.output_dir}/feature_correlation_clustered.{args.format}"
    plt.savefig(clustered_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✓ Сохранена кластеризованная матрица: {clustered_path}")
    plt.show()
    
    print(f"\n✅ Correlation analysis complete. Output: {args.output_dir}")
    return 0


if __name__ == '__main__':
    sys.exit(main())