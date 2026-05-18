#!/usr/bin/env python3
"""
visualize_correlation.py — Построение корреляционной матрицы признаков.

Улучшенная версия с исправленными путями, стабильной генерацией графиков 
и корректным сохранением отчётов.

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

# Группировка признаков по физическому смыслу
FEATURE_GROUPS = {
    'Массовые параметры': ['bitumen_mass', 'aggregate_mass', 'filler_mass', 'modifier_mass', 'total_mass'],
    'Структурные отношения': ['bitumen_ratio', 'modifier_ratio'],
    'Активность и плотности': ['modifier_activity', 'bitumen_density', 'aggregate_density'],
    'Гранулометрия': ['sieve_0071', 'sieve_0315', 'sieve_0630', 'sieve_2500', 'sieve_5000', 'sieve_10000']
}

# Русские названия для подписей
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
    'sieve_10000': 'Сито 10.0 мм',
    'strength_mpa': 'Прочность, МПа',
    'density_gcm3': 'Плотность, г/см³',
    'water_resistance': 'Водостойкость'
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
        exclude = {'sample_id', 'id', 'strength_mpa', 'density_gcm3', 'water_resistance'}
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
    figsize: tuple = (14, 10),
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
            print(f"\n⚠️  Обнаружено {len(multicollinear)} пар с высокой мультиколлинеарностью (|r| ≥ 0.85):")
            for f1, f2, val in multicollinear:
                print(f"   • {FEATURE_LABELS_RU.get(f1, f1)} ↔ {FEATURE_LABELS_RU.get(f2, f2)}: r = {val:+.3f}")
            print("\n   → Это обосновывает применение L2-регуляризации в модели.")
        else:
            print("\n✅ Пар с критической мультиколлинеарностью (|r| ≥ 0.85) не обнаружено.")
            
        targets = [c for c in corr.columns if c in FEATURE_LABELS_RU and c in ['strength_mpa', 'density_gcm3', 'water_resistance']]
        if targets:
            print(f"\n🎯 Корреляции признаков с целевыми переменными:")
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
        title='Матрица парных корреляций входных признаков модели'
    )
    
    print_correlation_report(corr, output_path=str(output_dir / "correlation_report.txt"))
    
    print("🔍 Generating clustered correlation map...")
    try:
        cluster_grid = sns.clustermap(
            corr, cmap='coolwarm', center=0, annot=False,
            figsize=(10, 8), method='ward', metric='euclidean',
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