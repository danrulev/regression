#!/usr/bin/env python3
"""
visualize_correlation.py — Построение корреляционной матрицы признаков.

Обновлено для 7 таргетов и 10 сит (ГОСТ Р 58406).

Использование:
    python python/visualize_correlation.py
    python python/visualize_correlation.py --data export/training_data.csv --output-dir export/figures
"""

import argparse
import sys
import json
import io
from pathlib import Path
from contextlib import redirect_stdout

import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

# 🔧 Автоматическое переключение на non-interactive backend для серверов
if not sys.flags.interactive and not plt.isinteractive():
    matplotlib.use('Agg')

# 🔧 Надёжное определение корня проекта
PROJECT_ROOT = Path(__file__).parent.parent.resolve()

# Группировка признаков по физическому смыслу (обновлено для 10 сит и content_pct)
FEATURE_GROUPS = {
    'Содержание компонентов': [
        'bitumen_content', 'aggregate_content', 'filler_content', 
        'modifier_content', 'total_content'
    ],
    'Структурные отношения': ['bitumen_ratio', 'modifier_ratio'],
    'Плотности компонентов': ['bitumen_density', 'aggregate_density'],
    'Гранулометрия (10 сит)': [
        'sieve_31500', 'sieve_22400', 'sieve_16000', 'sieve_11200',
        'sieve_8000', 'sieve_5600', 'sieve_4000', 'sieve_2000',
        'sieve_0125', 'sieve_0063'
    ]
}

# Русские названия для подписей (обновлено)
FEATURE_LABELS_RU = {
    # Содержания
    'bitumen_content': 'Содержание битума, %',
    'aggregate_content': 'Содержание заполнителей, %',
    'filler_content': 'Содержание порошка, %',
    'modifier_content': 'Содержание добавок, %',
    'total_content': 'Общая сумма содержаний, %',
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
    # Таргеты (7 штук)
    'max_density': 'Максимальная плотность, г/см³',
    'bulk_density': 'Насыпная плотность, г/см³',
    'air_voids_pct': 'Воздушные поры, %',
    'voids_in_mineral_aggregate_pct': 'VMA, %',
    'bitumen_filled_voids_pct': 'VFA, %',
    'water_resistance': 'Водостойкость, коэф.',
    'rut_depth_mm': 'Глубина колеи, мм'
}


def load_features_for_correlation(data_path: str, model_params_path: str = None) -> pd.DataFrame:
    """Загружает и подготавливает признаки для корреляционного анализа."""
    df = pd.read_csv(data_path)
    
    feature_cols = []
    # 🔧 Безопасная загрузка параметров модели
    if model_params_path and Path(model_params_path).exists():
        try:
            with open(model_params_path, 'r', encoding='utf-8') as f:
                model_data = json.load(f)
            feature_cols = [c for c in model_data.get('feature_order', []) if c in df.columns]
        except Exception as e:
            print(f"⚠️  Warning: Failed to load model params: {e}. Fallback to numeric columns.")
            
    if not feature_cols:
        exclude = {'sample_id', 'id'} | set(FEATURE_LABELS_RU.keys() & set(df.columns))
        # Исключаем таргеты
        exclude.update({
            'max_density', 'bulk_density', 'air_voids_pct',
            'voids_in_mineral_aggregate_pct', 'bitumen_filled_voids_pct',
            'water_resistance', 'rut_depth_mm'
        })
        feature_cols = [c for c in df.columns 
                       if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
    
    if not feature_cols:
        raise ValueError("No valid features found in CSV for correlation analysis.")
        
    return df[feature_cols].dropna()


def plot_correlation_matrix(
    X: pd.DataFrame,
    output_path: str = None,
    title: str = 'Матрица корреляций входных признаков',
    annotate_threshold: float = 0.3,
    cmap: str = 'coolwarm',
    figsize: tuple = (16, 12),
    dpi: int = 300
):
    """Строит корреляционную матрицу с корректной аннотацией и оформлением."""
    corr = X.corr(method='pearson')
    corr_ru = corr.rename(index=FEATURE_LABELS_RU, columns=FEATURE_LABELS_RU)
    
    # Маска для верхней треугольной части
    mask = np.triu(np.ones_like(corr_ru, dtype=bool))
    
    # 🔧 Корректная условная аннотация: создаём матрицу строк
    annot_matrix = np.empty(corr_ru.shape, dtype=object)
    for i in range(corr_ru.shape[0]):
        for j in range(corr_ru.shape[1]):
            val = corr_ru.iloc[i, j]
            if mask[i, j]:
                annot_matrix[i, j] = ""
            else:
                annot_matrix[i, j] = f"{val:.2f}" if abs(val) >= annotate_threshold else ""

    plt.rcParams.update({
        'font.size': 9, 'axes.titlesize': 12, 'axes.labelsize': 10,
        'xtick.labelsize': 8, 'ytick.labelsize': 8
    })
    
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    sns.heatmap(
        corr_ru, mask=mask, annot=annot_matrix, fmt='', cmap=cmap, center=0,
        square=True, linewidths=0.5, cbar_kws={'shrink': 0.85, 'label': 'Коэффициент Пирсона (r)'},
        ax=ax, vmin=-1, vmax=1
    )
    
    ax.set_title(title, fontsize=13, fontweight='bold', pad=15)
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
    
    if output_path:
        fig.tight_layout()
        fig.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
        print(f"✓ Сохранена матрица: {output_path}")
        
    plt.close(fig)  # 🔧 Освобождаем память
    return fig, corr


def analyze_multicollinearity(corr: pd.DataFrame, threshold: float = 0.85) -> list:
    """Выявляет пары признаков с высокой мультиколлинеарностью."""
    pairs = []
    features = corr.columns.tolist()
    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            val = corr.iloc[i, j]
            if abs(val) >= threshold:
                pairs.append((features[i], features[j], val))
    return pairs


def print_correlation_report(corr: pd.DataFrame, output_path: str = None):
    """Формирует текстовый отчёт по корреляциям."""
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        print("\n" + "="*70)
        print("📊 ОТЧЁТ ПО КОРРЕЛЯЦИОННОМУ АНАЛИЗУ")
        print("="*70)
        
        corr_values = []
        for i in range(len(corr.columns)):
            for j in range(i+1, len(corr.columns)):
                corr_values.append((corr.columns[i], corr.columns[j], corr.iloc[i, j]))
        corr_values.sort(key=lambda x: abs(x[2]), reverse=True)
        
        print("\n🔝 Топ-10 сильнейших парных корреляций:")
        for i, (f1, f2, val) in enumerate(corr_values[:10], 1):
            l1, l2 = FEATURE_LABELS_RU.get(f1, f1), FEATURE_LABELS_RU.get(f2, f2)
            sign = "прямая" if val > 0 else "обратная"
            strength = "сильная" if abs(val) > 0.7 else "умеренная"
            print(f"   {i}. {l1} ↔ {l2}: r = {val:+.3f} ({sign}, {strength})")
            
        multicollinear = analyze_multicollinearity(corr, threshold=0.85)
        if multicollinear:
            print(f"\n️  Обнаружено {len(multicollinear)} пар с высокой мультиколлинеарностью (|r| ≥ 0.85):")
            for f1, f2, val in multicollinear:
                print(f"   • {FEATURE_LABELS_RU.get(f1, f1)} ↔ {FEATURE_LABELS_RU.get(f2, f2)}: r = {val:+.3f}")
            print("\n   → Это обосновывает применение L2-регуляризации в модели.")
        else:
            print("\n✅ Пар с критической мультиколлинеарностью (|r| ≥ 0.85) не обнаружено.")
            
        # 🔧 Обновленный список таргетов (7 штук)
        targets = [c for c in corr.columns if c in FEATURE_LABELS_RU and c in [
            'max_density', 'bulk_density', 'air_voids_pct',
            'voids_in_mineral_aggregate_pct', 'bitumen_filled_voids_pct',
            'water_resistance', 'rut_depth_mm'
        ]]
        if targets:
            print(f"\n🎯 Корреляции признаков с целевыми переменными ({len(targets)} таргетов):")
            for target in targets:
                print(f"\n   {FEATURE_LABELS_RU[target]}:")
                top_corr = corr[target].drop(target, errors='ignore').abs().sort_values(ascending=False).head(5)
                for feat_name in top_corr.index:
                    print(f"      • {FEATURE_LABELS_RU.get(feat_name, feat_name)}: r = {corr.loc[feat_name, target]:+.3f}")
        print("\n" + "="*70)
        
    report_text = buffer.getvalue()
    print(report_text)
    
    if output_path:
        Path(output_path).write_text(report_text, encoding='utf-8')
        print(f"✓ Отчёт сохранён: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Generate correlation matrix for asphalt features')
    parser.add_argument('--data', type=str, default=str(PROJECT_ROOT / 'export' / 'training_data.csv'))
    parser.add_argument('--model-params', type=str, default=str(PROJECT_ROOT / 'export' / 'norm_params.json'))
    parser.add_argument('--output-dir', type=str, default=str(PROJECT_ROOT / 'export' / 'figures'))
    parser.add_argument('--format', type=str, choices=['png', 'pdf', 'svg'], default='png')
    parser.add_argument('--no-annotate', action='store_true')
    
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"📥 Loading data from: {args.data}")
    try:
        X = load_features_for_correlation(args.data, args.model_params)
        print(f"   ✓ Loaded {len(X)} samples, {len(X.columns)} features")
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1
        
    print("📊 Computing correlation matrix...")
    heatmap_path = output_dir / f"feature_correlation_matrix.{args.format}"
    fig, corr = plot_correlation_matrix(
        X=X, output_path=str(heatmap_path),
        annotate_threshold=0.0 if args.no_annotate else 0.3,
        title='Матрица парных корреляций входных признаков модели (19 признаков)'
    )
    
    print_correlation_report(corr, output_path=str(output_dir / "correlation_report.txt"))
    
    print(" Generating clustered correlation map...")
    try:
        cluster_grid = sns.clustermap(
            corr, cmap='coolwarm', center=0, annot=False,
            figsize=(12, 10), method='ward', metric='euclidean',
            cbar_kws={'label': 'Коэффициент корреляции'},
            dendrogram_ratio=(0.15, 0.15)
        )
        cluster_grid.fig.suptitle('Кластеризованная матрица корреляций', y=1.02, fontsize=12, fontweight='bold')
        clustered_path = output_dir / f"feature_correlation_clustered.{args.format}"
        cluster_grid.savefig(str(clustered_path), dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✓ Сохранена кластеризованная матрица: {clustered_path}")
        plt.close(cluster_grid.fig)
    except Exception as e:
        print(f"⚠️  Failed to generate clustered map: {e}")
        
    print(f"\n✅ Correlation analysis complete. Output: {output_dir}")
    return 0


if __name__ == '__main__':
    sys.exit(main())