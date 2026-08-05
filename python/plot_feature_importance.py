#!/usr/bin/env python3
"""
plot_feature_importance.py — ТОЧНАЯ РЕПЛИКА параметров из train_pls.py --remove-outliers.
StandardScaler + захардкоженные числа компонент = идентичные VIP.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib import rcParams
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler  # ← StandardScaler, НЕ RobustScaler!
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

SCRIPT_DIR = Path(__file__).parent.absolute()
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import load_training_data_raw, TARGET_UNITS
from train_pls import calculate_vip

# =============================================================================
# СТИЛЬ
# =============================================================================
rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

FEATURE_RU = {
    'theoretical_density': 'Теорет. плотность',
    'bitumen_content_sq': 'Битум²',
    'bitumen_content': 'Битум',
    'dust_binder_ratio': 'Нап./битум',
    'bitumen_agg_ratio': 'Битум/зап.',
    'sieve_8000': 'Сито 8,0 мм',
    'sieve_4000': 'Сито 4,0 мм',
    'sieve_16000': 'Сито 16,0 мм',
    'sieve_5600': 'Сито 5,6 мм',
    'sieve_2000': 'Сито 2,0 мм',
    'bitumen_filler_ratio': 'Битум/нап.',
    'filler_content': 'Мин. порошок',
    'sieve_11200': 'Сито 11,2 мм',
    'sieve_0125': 'Сито 0,125 мм',
    'sieve_0063': 'Сито 0,063 мм',
    'modifier_content': 'Добавки',
    'sieve_22400': 'Сито 22,4 мм',
    'sieve_31500': 'Сито 31,5 мм',
}

TARGET_RU = {
    'max_density': 'Макс.\nплотность',
    'bulk_density': 'Объём.\nплотность',
    'rut_depth_mm': 'Глубина\nколеи',
    'water_resistance': 'Водо-\nстойкость',
}

TARGET_RU_SHORT = {
    'max_density': 'Макс. плотность',
    'bulk_density': 'Объём. плотность',
    'rut_depth_mm': 'Глубина колеи',
    'water_resistance': 'Водостойкость',
}


def remove_outliers_individual(X, y_series):
    Q1 = y_series.quantile(0.25)
    Q3 = y_series.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    mask = (y_series >= lower) & (y_series <= upper)
    return X[mask], y_series[mask]


def main():
    output_dir = PROJECT_ROOT / 'export' / 'figures'
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("📊 ВИЗУАЛИЗАЦИЯ (ТОЧНАЯ РЕПЛИКА СТАТЬИ)")
    print("=" * 70)

    X_raw, y, feature_order, target_order = load_training_data_raw(
        str(PROJECT_ROOT / 'export' / 'training_data.csv')
    )
    if feature_order != sorted(feature_order):
        feature_order = sorted(feature_order)
        X_raw = X_raw[feature_order]

    # =========================================================================
    # КЛЮЧЕВОЕ: Захардкоженные числа компонент из train_pls.py --remove-outliers
    # БЕЗ GridSearchCV — точно как в статье!
    # =========================================================================
    FIXED_COMPONENTS = {
        'max_density': 4,
        'bulk_density': 3,
        'water_resistance': 5,
        'rut_depth_mm': 10,
    }

    vip_matrix = {}
    coef_matrix = {}
    pls_models = {}

    for target in target_order:
        print(f"\n🎯 {target}")

        X_train = X_raw.copy()
        y_target = y[target].copy()
        X_train, y_target = remove_outliers_individual(X_train, y_target)
        print(f"   Образцов: {len(X_train)}")

        n_comp = FIXED_COMPONENTS[target]
        print(f"   Компонент: {n_comp} (захардкожено из статьи)")

        # StandardScaler — как в train_pls.py --remove-outliers (БЕЗ --robust)
        pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),  # ← StandardScaler!
            ('pls', PLSRegression(scale=False, n_components=n_comp))
        ])
        pipeline.fit(X_train, y_target)

        pls = pipeline.named_steps['pls']
        pls_models[target] = pls

        vips = calculate_vip(pls)
        vip_matrix[target] = dict(zip(feature_order, vips))

        coef = pls.coef_
        if coef.ndim > 1:
            coef = coef[0]
        coef_matrix[target] = dict(zip(feature_order, coef))

        vip_sorted = sorted(vip_matrix[target].items(), key=lambda x: -x[1])
        print(f"   VIP (топ-5):")
        for feat, vip in vip_sorted[:5]:
            print(f"      {FEATURE_RU.get(feat, feat):<25s} {vip:.3f}")

    # =========================================================================
    # Отбор признаков VIP > 0.8
    # =========================================================================
    vip_mean = np.mean([list(vip_matrix[t].values()) for t in target_order], axis=0)
    selected_mask = vip_mean > 0.8
    selected_features = [f for f, m in zip(feature_order, selected_mask) if m]
    excluded_features = [f for f, m in zip(feature_order, selected_mask) if not m]

    print(f"\n📋 Отобрано {len(selected_features)} признаков (VIP > 0.8)")
    print(f"   Исключено: {[FEATURE_RU.get(f, f) for f in excluded_features]}")

    # =========================================================================
    # РИСУНОК A: ТЕПЛОВАЯ КАРТА VIP
    # =========================================================================
    print("\n📈 Рис. A: Тепловая карта VIP...")

    sorted_features = sorted(selected_features,
                             key=lambda f: np.mean([vip_matrix[t][f] for t in target_order]),
                             reverse=True)

    vip_data = np.array([[vip_matrix[t][f] for t in target_order] for f in sorted_features])

    fig, ax = plt.subplots(figsize=(8, 10))
    im = ax.imshow(vip_data, cmap='YlOrRd', aspect='auto', vmin=0.5, vmax=2.0)

    ax.set_xticks(range(len(target_order)))
    ax.set_xticklabels([TARGET_RU[t] for t in target_order], fontsize=11)
    ax.set_yticks(range(len(sorted_features)))
    ax.set_yticklabels([FEATURE_RU.get(f, f) for f in sorted_features], fontsize=10)

    for i in range(len(sorted_features)):
        for j in range(len(target_order)):
            val = vip_data[i, j]
            color = 'white' if val > 1.4 else 'black'
            ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                    fontsize=9, color=color,
                    fontweight='bold' if val > 1.0 else 'normal')

    ax.set_xticks(np.arange(-.5, len(target_order), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(sorted_features), 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=1.5)
    ax.tick_params(which='minor', size=0)

    legend_elements = [
        mpatches.Patch(facecolor='#FFFFB2', edgecolor='gray', label='VIP < 0.8 (малозначим)'),
        mpatches.Patch(facecolor='#FD8D3C', edgecolor='gray', label='0.8 ≤ VIP < 1.0 (умерен)'),
        mpatches.Patch(facecolor='#BD0026', edgecolor='gray', label='VIP ≥ 1.0 (значим)'),
    ]
    ax.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, -0.08),
              ncol=3, fontsize=9, framealpha=0.9)

    ax.set_title('VIP-скоринг: значимость признаков для целевых переменных',
                 fontsize=13, fontweight='bold', pad=15)

    cbar = plt.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    cbar.set_label('VIP', fontsize=11)

    plt.tight_layout()
    fig.savefig(output_dir / 'fig_vip_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"   ✅ fig_vip_heatmap.png")

    # =========================================================================
    # РИСУНОК B: СТОЛБЧАТЫЕ ДИАГРАММЫ VIP
    # =========================================================================
    print("\n📈 Рис. B: Столбчатые диаграммы VIP...")

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes_flat = axes.flatten()
    subplot_labels = ['а)', 'б)', 'в)', 'г)']

    for idx, target in enumerate(target_order):
        ax = axes_flat[idx]

        feat_vip = [(f, vip_matrix[target][f]) for f in selected_features]
        feat_vip.sort(key=lambda x: x[1])

        features_sorted = [x[0] for x in feat_vip]
        vips_sorted = [x[1] for x in feat_vip]

        colors = ['#BD0026' if v >= 1.0 else ('#FD8D3C' if v >= 0.8 else '#FFFFB2')
                  for v in vips_sorted]

        bars = ax.barh(range(len(features_sorted)), vips_sorted, color=colors,
                       edgecolor='white', linewidth=0.5)

        ax.set_yticks(range(len(features_sorted)))
        ax.set_yticklabels([FEATURE_RU.get(f, f) for f in features_sorted], fontsize=9)
        ax.set_xlabel('VIP', fontsize=11)
        ax.set_title(f'{subplot_labels[idx]}',
                     fontsize=12, fontweight='bold')

        ax.axvline(x=1.0, color='black', linestyle='--', linewidth=1, alpha=0.7,
                   label='VIP = 1.0')
        ax.axvline(x=0.8, color='gray', linestyle=':', linewidth=1, alpha=0.5,
                   label='VIP = 0.8')

        for i, (bar, v) in enumerate(zip(bars, vips_sorted)):
            ax.text(v + 0.02, i, f'{v:.2f}', va='center', fontsize=8)

        ax.set_xlim(0, max(vips_sorted) * 1.15)
        ax.tick_params(direction='in', top=True, right=True)
        ax.grid(True, axis='x', alpha=0.3)
        ax.legend(loc='lower right', fontsize=8)

    plt.tight_layout()
    fig.savefig(output_dir / 'fig_vip_bars.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"   ✅ fig_vip_bars.png")

    # =========================================================================
    # РИСУНОК C: ТЕПЛОВАЯ КАРТА КОЭФФИЦИЕНТОВ
    # =========================================================================
    print("\n📈 Рис. C: Тепловая карта коэффициентов β...")

    coef_data = np.array([[coef_matrix[t][f] for t in target_order] for f in sorted_features])

    coef_norm = coef_data.copy()
    for j in range(coef_norm.shape[1]):
        col = coef_norm[:, j]
        std = np.std(col)
        if std > 1e-10:
            coef_norm[:, j] = col / std

    fig, ax = plt.subplots(figsize=(8, 10))
    im = ax.imshow(coef_norm, cmap='RdBu_r', aspect='auto', vmin=-2.5, vmax=2.5)

    ax.set_xticks(range(len(target_order)))
    ax.set_xticklabels([TARGET_RU[t] for t in target_order], fontsize=11)
    ax.set_yticks(range(len(sorted_features)))
    ax.set_yticklabels([FEATURE_RU.get(f, f) for f in sorted_features], fontsize=10)

    for i in range(len(sorted_features)):
        for j in range(len(target_order)):
            val = coef_data[i, j]
            color = 'white' if abs(coef_norm[i, j]) > 1.5 else 'black'
            ax.text(j, i, f'{val:.4f}', ha='center', va='center',
                    fontsize=7, color=color)

    ax.set_xticks(np.arange(-.5, len(target_order), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(sorted_features), 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=1.5)
    ax.tick_params(which='minor', size=0)

    cbar = plt.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    cbar.set_label('Нормализованный β', fontsize=11)

    plt.tight_layout()
    fig.savefig(output_dir / 'fig_coef_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"   ✅ fig_coef_heatmap.png")

    # =========================================================================
    # РИСУНОК D: LOADING PLOT
    # =========================================================================
    print("\n📈 Рис. D: Loading plot...")

    target_for_loading = 'max_density'
    pls = pls_models[target_for_loading]

    loadings = pls.x_loadings_
    comp1 = loadings[:, 0]
    comp2 = loadings[:, 1]

    fig, ax = plt.subplots(figsize=(9, 9))

    group_colors = {}
    for f in feature_order:
        if 'sieve' in f:
            group_colors[f] = '#2171B5'
        elif f in ['bitumen_content', 'filler_content', 'modifier_content']:
            group_colors[f] = '#238B45'
        elif f in ['dust_binder_ratio', 'bitumen_filler_ratio', 'bitumen_agg_ratio',
                   'bitumen_content_sq']:
            group_colors[f] = '#D95F0E'
        elif f == 'theoretical_density':
            group_colors[f] = '#756BB1'
        else:
            group_colors[f] = '#636363'

    for i, f in enumerate(feature_order):
        marker = 'o' if f in selected_features else 'x'
        alpha = 1.0 if f in selected_features else 0.4
        size = 80 if f in selected_features else 40
        ax.scatter(comp1[i], comp2[i], c=group_colors[f], marker=marker,
                   s=size, alpha=alpha, edgecolors='black', linewidth=0.5, zorder=3)
        ax.annotate(FEATURE_RU.get(f, f), (comp1[i], comp2[i]),
                    xytext=(comp1[i] + 0.01, comp2[i] + 0.01),
                    fontsize=8, alpha=alpha)

    ax.axhline(y=0, color='gray', linewidth=0.5, linestyle='-')
    ax.axvline(x=0, color='gray', linewidth=0.5, linestyle='-')

    theta = np.linspace(0, 2 * np.pi, 100)
    ax.plot(np.cos(theta), np.sin(theta), 'k--', linewidth=0.5, alpha=0.3)

    ax.set_xlabel('Компонента 1', fontsize=12)
    ax.set_ylabel('Компонента 2', fontsize=12)
    ax.set_title(f'Нагрузки признаков в пространстве латентных компонент\n'
                 f'(модель для «{TARGET_RU_SHORT[target_for_loading]}», '
                 f'{FIXED_COMPONENTS[target_for_loading]} компонент)',
                 fontsize=13, fontweight='bold')

    legend_elements = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#2171B5',
                   markersize=10, label='Гранулометрия'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#238B45',
                   markersize=10, label='Содержание компонентов'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#D95F0E',
                   markersize=10, label='Структурные отношения'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#756BB1',
                   markersize=10, label='Теоретическая плотность'),
        plt.Line2D([0], [0], marker='x', color='gray', linestyle='None',
                   markersize=8, label='Исключённые (VIP < 0.8)'),
    ]
    ax.legend(handles=legend_elements, loc='lower left', fontsize=9, framealpha=0.9)

    ax.set_aspect('equal')
    ax.tick_params(direction='in', top=True, right=True)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    fig.savefig(output_dir / 'fig_loading_plot.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"   ✅ fig_loading_plot.png")

    # =========================================================================
    # СВЕРКА СО СТАТЬЁЙ
    # =========================================================================
    print("\n" + "=" * 70)
    print("📋 СВЕРКА VIP СО СТАТЬЁЙ")
    print("=" * 70)

    expected = {
        'max_density': {'theoretical_density': 1.52, 'bitumen_agg_ratio': 1.43,
                        'bitumen_content_sq': 1.42, 'bitumen_content': 1.41,
                        'sieve_4000': 1.19, 'sieve_0063': 1.07, 'sieve_11200': 1.04},
        'bulk_density': {'sieve_16000': 1.64, 'sieve_8000': 1.37,
                         'theoretical_density': 1.30, 'sieve_0125': 1.30,
                         'sieve_5600': 1.21, 'sieve_2000': 1.07, 'sieve_0063': 1.05},
        'water_resistance': {'bitumen_filler_ratio': 1.39, 'dust_binder_ratio': 1.27,
                             'sieve_5600': 1.24, 'sieve_0125': 1.14,
                             'theoretical_density': 1.11, 'sieve_8000': 1.06,
                             'filler_content': 1.02, 'bitumen_content_sq': 1.01,
                             'bitumen_content': 1.00},
        'rut_depth_mm': {'dust_binder_ratio': 1.57, 'bitumen_content_sq': 1.26,
                         'modifier_content': 1.14, 'bitumen_content': 1.13,
                         'filler_content': 1.12, 'sieve_2000': 1.12,
                         'sieve_4000': 1.12, 'sieve_8000': 1.04,
                         'bitumen_agg_ratio': 1.01, 'sieve_5600': 1.00},
    }

    all_match = True
    for target in target_order:
        print(f"\n🎯 {target} ({FIXED_COMPONENTS[target]} компонент):")
        for feat, exp_vip in expected.get(target, {}).items():
            actual_vip = vip_matrix[target].get(feat, 0)
            match = abs(actual_vip - exp_vip) < 0.02
            status = "✅" if match else "❌"
            if not match:
                all_match = False
            print(f"   {status} {FEATURE_RU.get(feat, feat):<25s} "
                  f"статья: {exp_vip:.2f} | график: {actual_vip:.2f}")

    if all_match:
        print("\n✅ ВСЕ ЗНАЧЕНИЯ СОВПАДАЮТ СО СТАТЬЁЙ")
    else:
        print("\n⚠️  ЕСТЬ РАСХОЖДЕНИЯ")

    print(f"\n📁 Каталог: {output_dir}")


if __name__ == '__main__':
    sys.exit(main())