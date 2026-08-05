#!/usr/bin/env python3
"""
plot_results.py — Генерация графиков для научной статьи (Рис. 3 а-г).
Строит графики "Предсказание vs Факт" для честной кросс-валидации PLS.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_absolute_error

SCRIPT_DIR = Path(__file__).parent.absolute()
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import load_training_data_raw, TARGET_UNITS
from train_pls import calculate_vip


# =============================================================================
# НАСТРОЙКИ СТИЛЯ ДЛЯ НАУЧНОЙ СТАТЬИ
# =============================================================================
rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 14,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'lines.markersize': 4,
})


def remove_outliers_individual(X, y_series):
    """Удаляет выбросы по IQR для одного таргета"""
    Q1 = y_series.quantile(0.25)
    Q3 = y_series.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    mask = (y_series >= lower) & (y_series <= upper)
    return X[mask], y_series[mask]


def plot_prediction_vs_actual(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_name: str,
    unit: str,
    r2: float,
    mae: float,
    save_path: Path,
    subplot_label: str = ""
):
    """
    Строит график "Предсказание vs Факт" с линией идеального совпадения.
    """
    fig, ax = plt.subplots(figsize=(6, 6))

    # Точки данных
    ax.scatter(y_true, y_pred, c='#2171B5', alpha=0.6, edgecolors='white',
               linewidth=0.5, s=30, zorder=3, label='Образцы')

    # Линия идеального совпадения (y = x)
    all_vals = np.concatenate([y_true, y_pred])
    min_val = np.min(all_vals)
    max_val = np.max(all_vals)
    margin = (max_val - min_val) * 0.05
    line_range = [min_val - margin, max_val + margin]

    ax.plot(line_range, line_range, 'k--', linewidth=1.5, alpha=0.7,
            label='Идеальное совпадение', zorder=2)

    # Настройки осей
    ax.set_xlim(line_range)
    ax.set_ylim(line_range)
    ax.set_aspect('equal')

    # Подписи
    display_name = target_name.replace('_', ' ').capitalize()
    ax.set_xlabel(f'Фактическое значение, {unit}', fontsize=13)
    ax.set_ylabel(f'Предсказанное значение, {unit}', fontsize=13)

    # Подзаголовок (а, б, в, г)
    if subplot_label:
        ax.text(0.95, 0.95, subplot_label, transform=ax.transAxes,
                fontsize=16, fontweight='bold', verticalalignment='top',
                horizontalalignment='right', zorder=5)

    ax.legend(loc='lower right', framealpha=0.9)
    ax.tick_params(direction='in', which='both', top=True, right=True)

    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"   ✅ Сохранён: {save_path}")


def main():
    output_dir = PROJECT_ROOT / 'export' / 'figures'
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("📊 ГЕНЕРАЦИЯ ГРАФИКОВ ДЛЯ НАУЧНОЙ СТАТЬИ")
    print("=" * 70)

    # Загрузка данных
    X_raw, y, feature_order, target_order = load_training_data_raw(
        str(PROJECT_ROOT / 'export' / 'training_data.csv')
    )
    if feature_order != sorted(feature_order):
        feature_order = sorted(feature_order)
        X_raw = X_raw[feature_order]

    # Отбор признаков по VIP (VIP > 0.8), как в финальной модели
    print("\n🔍 Расчёт VIP для отбора признаков...")
    vip_sum = np.zeros(len(feature_order))
    for target in target_order:
        X_tmp, y_tmp = remove_outliers_individual(X_raw.copy(), y[target].copy())
        pipe = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', RobustScaler()),
            ('pls', PLSRegression(scale=False, n_components=min(5, len(feature_order))))
        ])
        pipe.fit(X_tmp, y_tmp)
        vip_sum += calculate_vip(pipe.named_steps['pls'])

    vip_mean = vip_sum / len(target_order)
    selected_features = [f for f, v in zip(feature_order, vip_mean) if v > 0.8]
    X_selected = X_raw[selected_features]
    print(f"   Отобрано {len(selected_features)} из {len(feature_order)} признаков")

    # Оптимальное число компонент для каждого таргета (из результатов train_pls_vip)
    optimal_components = {
        'max_density': 7,
        'bulk_density': 5,
        'water_resistance': 5,
        'rut_depth_mm': 4
    }

    # Подзаголовки для рисунка
    subplot_labels = {
        'max_density': 'а)',
        'bulk_density': 'б)',
        'rut_depth_mm': 'в)',
        'water_resistance': 'г)'
    }

    # Русские названия для подписей
    russian_names = {
        'max_density': 'Максимальная плотность',
        'bulk_density': 'Объёмная плотность',
        'water_resistance': 'Коэффициент водостойкости',
        'rut_depth_mm': 'Глубина колеи'
    }

    print("\n📈 Построение графиков...")
    print("-" * 70)

    for target in target_order:
        print(f"\n🎯 {target}")

        X_train = X_selected.copy()
        y_target = y[target].copy()

        # Удаление выбросов
        X_train, y_target = remove_outliers_individual(X_train, y_target)
        print(f"   Образцов после удаления выбросов: {len(X_train)}")

        # Обучение PLS
        n_comp = optimal_components.get(target, 5)
        pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', RobustScaler()),
            ('pls', PLSRegression(scale=False, n_components=n_comp))
        ])

        # Честная кросс-валидация
        cv = KFold(n_splits=5, shuffle=True, random_state=42)
        y_pred_cv = cross_val_predict(pipeline, X_train, y_target, cv=cv)
        if y_pred_cv.ndim > 1:
            y_pred_cv = y_pred_cv.ravel()

        y_vals = y_target.values.ravel()
        mask = ~(np.isnan(y_vals) | np.isnan(y_pred_cv))

        r2 = r2_score(y_vals[mask], y_pred_cv[mask])
        mae = mean_absolute_error(y_vals[mask], y_pred_cv[mask])

        unit = TARGET_UNITS.get(target, '')
        ru_name = russian_names.get(target, target)
        label = subplot_labels.get(target, '')

        print(f"   R²={r2:.4f} | MAE={mae:.4f} {unit}")

        # Построение и сохранение графика
        save_path = output_dir / f'fig3_{target}.png'
        plot_prediction_vs_actual(
            y_true=y_vals[mask],
            y_pred=y_pred_cv[mask],
            target_name=ru_name,
            unit=unit,
            r2=r2,
            mae=mae,
            save_path=save_path,
            subplot_label=label
        )

    # =====================================================================
    # ОПЦИОНАЛЬНО: Объединённый рисунок 2x2
    # =====================================================================
    print("\n📐 Создание объединённого рисунка 2×2...")

    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    axes_flat = axes.flatten()

    for idx, target in enumerate(target_order):
        ax = axes_flat[idx]

        X_train = X_selected.copy()
        y_target = y[target].copy()
        X_train, y_target = remove_outliers_individual(X_train, y_target)

        n_comp = optimal_components.get(target, 5)
        pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', RobustScaler()),
            ('pls', PLSRegression(scale=False, n_components=n_comp))
        ])

        cv = KFold(n_splits=5, shuffle=True, random_state=42)
        y_pred_cv = cross_val_predict(pipeline, X_train, y_target, cv=cv)
        if y_pred_cv.ndim > 1:
            y_pred_cv = y_pred_cv.ravel()

        y_vals = y_target.values.ravel()
        mask = ~(np.isnan(y_vals) | np.isnan(y_pred_cv))

        r2 = r2_score(y_vals[mask], y_pred_cv[mask])
        mae = mean_absolute_error(y_vals[mask], y_pred_cv[mask])
        unit = TARGET_UNITS.get(target, '')
        ru_name = russian_names.get(target, target)
        label = subplot_labels.get(target, '')

        # График
        ax.scatter(y_vals[mask], y_pred_cv[mask], c='#2171B5', alpha=0.6,
                   edgecolors='white', linewidth=0.5, s=25, zorder=3)

        all_vals = np.concatenate([y_vals[mask], y_pred_cv[mask]])
        min_val, max_val = np.min(all_vals), np.max(all_vals)
        margin = (max_val - min_val) * 0.05
        line_range = [min_val - margin, max_val + margin]

        ax.plot(line_range, line_range, 'k--', linewidth=1.5, alpha=0.7, zorder=2)
        ax.set_xlim(line_range)
        ax.set_ylim(line_range)
        ax.set_aspect('equal')

        ax.set_xlabel(f'Фактическое, {unit}', fontsize=11)
        ax.set_ylabel(f'Предсказанное, {unit}', fontsize=11)
        ax.set_title(f'{label} {ru_name}', fontsize=13, fontweight='bold', pad=10)

        metrics_text = f'$R^2$={r2:.3f}\nMAE={mae:.4f}'
        ax.text(0.05, 0.95, metrics_text, transform=ax.transAxes,
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='wheat', alpha=0.8))

        ax.tick_params(direction='in', which='both', top=True, right=True)
        ax.grid(True, alpha=0.3)

    plt.suptitle('Результаты PLS-регрессии: предсказание vs фактические значения',
                 fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()

    combined_path = output_dir / 'fig3_combined.png'
    fig.savefig(combined_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"   ✅ Сохранён объединённый рисунок: {combined_path}")

    print("\n" + "=" * 70)
    print("✅ ВСЕ ГРАФИКИ СГЕНЕРИРОВАНЫ")
    print(f"📁 Каталог: {output_dir}")
    print("=" * 70)


if __name__ == '__main__':
    sys.exit(main())