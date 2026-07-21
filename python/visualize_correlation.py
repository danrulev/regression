#!/usr/bin/env python3
"""
visualize_correlation.py — Построение корреляционной матрицы признаков и таргетов.
Все подписи строго на русском языке.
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

matplotlib.use('Agg')

PROJECT_ROOT = Path(__file__).parent.parent.resolve()

# Русские названия для всех возможных признаков и таргетов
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
    # Таргеты (полные русские названия по вашему запросу)
    'max_density': 'Максимальная плотность, г/см³',
    'bulk_density': 'Насыпная плотность, г/см³',
    'air_voids_pct': 'Содержание воздушных пустот, %',
    'voids_in_mineral_aggregate_pct': 'Пустоты в минеральном заполнителе, %',
    'bitumen_filled_voids_pct': 'Пустоты, заполненные битумным вяжущим, %',
    'water_resistance': 'Коэффициент водостойкости',
    'rut_depth_mm': 'Средняя глубина колеи, мм'
}

# Если вы используете 4 основных таргета, оставьте этот список. 
# Если вернулись к 7, просто добавьте нужные в CURRENT_TARGETS
CURRENT_TARGETS = ['max_density', 'bulk_density', 'water_resistance', 'rut_depth_mm']
# CURRENT_TARGETS = ['max_density', 'bulk_density', 'air_voids_pct', 'voids_in_mineral_aggregate_pct', 'bitumen_filled_voids_pct', 'water_resistance', 'rut_depth_mm']


def load_data(data_path: str, model_params_path: str = None):
    """Загружает данные для корреляционного анализа."""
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
    
    # Включаем и признаки, и таргеты для полной корреляционной матрицы
    all_cols = feature_cols + [t for t in CURRENT_TARGETS if t in df.columns]
    
    return df[all_cols].dropna()


def plot_correlation_with_targets(
    X: pd.DataFrame,
    output_path: str = None,
    title: str = 'Корреляционная матрица признаков и целевых переменных',
    annotate_threshold: float = 0.3,
    figsize: tuple = (18, 14),
    dpi: int = 300
):
    """Строит корреляционную матрицу включая таргеты."""
    corr = X.corr(method='pearson')
    corr_ru = corr.rename(index=FEATURE_LABELS_RU, columns=FEATURE_LABELS_RU)
    
    mask = np.triu(np.ones_like(corr_ru, dtype=bool))
    
    annot_matrix = np.empty(corr_ru.shape, dtype=object)
    for i in range(corr_ru.shape[0]):
        for j in range(corr_ru.shape[1]):
            val = corr_ru.iloc[i, j]
            if mask[i, j]:
                annot_matrix[i, j] = ""
            else:
                annot_matrix[i, j] = f"{val:.2f}" if abs(val) >= annotate_threshold else ""

    plt.rcParams.update({
        'font.size': 9,
        'axes.titlesize': 13,
        'axes.labelsize': 11,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8
    })
    
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    sns.heatmap(
        corr_ru,
        mask=mask,
        annot=annot_matrix,
        fmt='',
        cmap='coolwarm',
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={'shrink': 0.85, 'label': 'Коэффициент Пирсона (r)'},
        ax=ax,
        vmin=-1,
        vmax=1
    )
    
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
    
    if output_path:
        fig.tight_layout()
        fig.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
        print(f"✓ Сохранена корреляционная матрица: {output_path}")
    
    plt.close(fig)
    return fig, corr


def plot_target_correlations(
    X: pd.DataFrame,
    output_path: str = None,
    figsize: tuple = (16, 8),
    dpi: int = 300
):
    """Строит столбчатые диаграммы корреляций признаков с каждым таргетом."""
    n_targets = len(CURRENT_TARGETS)
    fig, axes = plt.subplots(1, n_targets, figsize=figsize, dpi=dpi)
    
    if n_targets == 1:
        axes = [axes]
    
    feature_cols = [c for c in X.columns if c not in CURRENT_TARGETS]
    
    for idx, target in enumerate(CURRENT_TARGETS):
        ax = axes[idx]
        
        correlations = {}
        for feat in feature_cols:
            correlations[feat] = X[target].corr(X[feat])
        
        corr_series = pd.Series(correlations).abs().sort_values(ascending=True)
        top_10 = corr_series.tail(10)
        
        # Применяем русские названия
        top_10_ru = top_10.rename(index=FEATURE_LABELS_RU)
        
        colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(top_10_ru)))
        
        top_10_ru.plot(
            kind='barh',
            ax=ax,
            color=colors,
            edgecolor='black',
            linewidth=0.5
        )
        
        # Заголовок и оси строго на русском
        ax.set_title(f'{FEATURE_LABELS_RU.get(target, target)}', fontsize=11, fontweight='bold')
        ax.set_xlabel('Модуль корреляции |r|', fontsize=10)
        ax.set_ylabel('')
        ax.grid(axis='x', alpha=0.3, linestyle='--')
        ax.set_xlim(0, 1)
        
        for i, (feature, value) in enumerate(top_10_ru.items()):
            ax.text(value, i, f' {value:.3f}', va='center', fontsize=8)
    
    plt.tight_layout()
    
    if output_path:
        fig.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
        print(f"✓ Сохранены корреляции с таргетами: {output_path}")
    
    plt.close(fig)


def print_correlation_report(corr: pd.DataFrame, output_path: str = None):
    """Текстовый отчёт по корреляциям."""
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        print("\n" + "="*70)
        print("📊 ОТЧЁТ ПО КОРРЕЛЯЦИОННОМУ АНАЛИЗУ")
        print("="*70)
        
        print(f"\n🎯 Корреляции признаков с целевыми переменными:")
        for target in CURRENT_TARGETS:
            if target not in corr.columns:
                continue
            
            print(f"\n   {FEATURE_LABELS_RU.get(target, target)}:")
            target_corr = corr[target].drop(
                [t for t in CURRENT_TARGETS if t != target], 
                errors='ignore'
            ).abs().sort_values(ascending=False).head(7)
            
            for feat_name in target_corr.index:
                r_val = corr.loc[feat_name, target]
                label = FEATURE_LABELS_RU.get(feat_name, feat_name)
                print(f"      • {label:45s}: r = {r_val:+.3f}")
        
        print(f"\n⚠️  Пары с высокой мультиколлинеарностью (|r| ≥ 0.85):")
        multicollinear_count = 0
        features = [c for c in corr.columns if c not in CURRENT_TARGETS]
        for i in range(len(features)):
            for j in range(i + 1, len(features)):
                val = corr.loc[features[i], features[j]]
                if abs(val) >= 0.85:
                    l1 = FEATURE_LABELS_RU.get(features[i], features[i])
                    l2 = FEATURE_LABELS_RU.get(features[j], features[j])
                    print(f"   • {l1} ↔ {l2}: r = {val:+.3f}")
                    multicollinear_count += 1
        
        if multicollinear_count == 0:
            print("   ✅ Не обнаружено")
        else:
            print(f"\n   → Обнаружено {multicollinear_count} пар. Обосновывает L2-регуляризацию.")
        
        print("\n" + "="*70)
    
    report_text = buffer.getvalue()
    print(report_text)
    
    if output_path:
        Path(output_path).write_text(report_text, encoding='utf-8')
        print(f"✓ Отчёт сохранён: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Correlation analysis for asphalt features')
    parser.add_argument('--data', type=str, default=str(PROJECT_ROOT / 'export' / 'training_data.csv'))
    parser.add_argument('--model-params', type=str, default=str(PROJECT_ROOT / 'export' / 'model_ridge.json'))
    parser.add_argument('--output-dir', type=str, default=str(PROJECT_ROOT / 'export' / 'figures'))
    parser.add_argument('--format', type=str, choices=['png', 'pdf', 'svg'], default='png')
    parser.add_argument('--no-annotate', action='store_true')
    
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"📥 Loading data from: {args.data}")
    try:
        X = load_data(args.data, args.model_params)
        print(f"   ✓ Loaded {len(X)} samples, {len(X.columns)} columns")
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1
    
    print("\n📊 Computing full correlation matrix...")
    heatmap_path = output_dir / f"correlation_matrix_full.{args.format}"
    fig, corr = plot_correlation_with_targets(
        X=X,
        output_path=str(heatmap_path),
        annotate_threshold=0.0 if args.no_annotate else 0.3,
        title='Корреляционная матрица признаков и целевых переменных'
    )
    
    print("\n📊 Plotting target correlations...")
    target_corr_path = output_dir / f"target_correlations.{args.format}"
    plot_target_correlations(X=X, output_path=str(target_corr_path))
    
    print_correlation_report(corr, output_path=str(output_dir / "correlation_report.txt"))
    
    print(f"\n✅ Correlation analysis complete. Output: {output_dir}")
    return 0


if __name__ == '__main__':
    sys.exit(main())