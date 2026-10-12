#!/usr/bin/env python3
"""
plot_comparison.py — Генерация наглядных графиков по результатам compare_models.py.

На входе: export/comparison/comparison_results.csv + OOF-предсказания моделей
          (export/comparison/oof_predictions.csv, создаётся в compare_models.py).

На выходе (export/comparison/figures/):
  1. r2_heatmap.png            — тепловая карта R² (модель × цель)
  2. rmse_heatmap.png          — тепловая карта RMSE (модель × цель)
  3. mean_r2_bar.png           — средний R² моделей с ранжированием
  4. pred_vs_actual_best.png   — «Предсказание vs Факт» для лучшей модели по каждой цели
                                 (OOF-CV, с R²/RMSE/MAE и доверительной полосой ±1σ остатков)
  5. residuals_best.png        — распределение остатков лучшей модели (гистограмма + zero-line)
  6. target_distributions.png  — распределения целевых переменных (наглядно о шуме/разбросе)
  7. metrics_grouped_bar.png   — сгруппированные столбцы R² «модель × цель»
  8. model_ranking_boxplot.png — разброс R² по целям у каждой модели (boxplot + точки)
  9. mae_rmse_scatter.png      — компромисс MAE↔RMSE (чувствительность к выбросам)
 10. top3_pred_vs_actual.png   — «Предсказание vs Факт» топ-3 моделей рядом (прямое сравнение)
 11. residual_density_top.png  — плотности распределений остатков лучших моделей
 12. learning_curve.png        — кривые обучения топ-3 моделей (R² от объёма выборки)
 13. feature_importance.png    — важность признаков (permutation + MDI, лучшая модель)
 14. correlation_with_targets.png — корреляция признаков с целями (для обоснования состава X)

Запуск:
    python python/plot_comparison.py
    python python/plot_comparison.py --indir export/comparison --outdir export/comparison/figures
    python python/plot_comparison.py --no-learning-curves     # быстрый режим без переобучения
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.model_selection import (KFold, cross_val_predict, learning_curve)  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import RobustScaler  # noqa: E402

SCRIPT_DIR = Path(__file__).parent.absolute()
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from utils.data_loader import TARGET_UNITS, load_training_data_raw  # noqa: E402

warnings.filterwarnings("ignore")

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "figure.dpi": 130,
    "savefig.bbox": "tight",
})

TARGET_LABELS = {
    "max_density": "Макс. плотность",
    "bulk_density": "Объемная плотность",
    "rut_depth_mm": "Глубина колеи",
    "water_resistance": "Водостойкость",
}

FEATURE_LABELS = {
    "bitumen_content": "Битум, %",
    "bitumen_content_sq": "Битум²",
    "bitumen_agg_ratio": "Битум/щебень",
    "bitumen_filler_ratio": "Битум/порошок",
    "dust_binder_ratio": "Пыль/вяжущее",
    "filler_content": "Порошок, %",
    "modifier_content": "Модификатор, %",
    "theoretical_density": "Теор. плотность",
    "sieve_0063": "Сито 0,063 мм",
    "sieve_0125": "Сито 0,125 мм",
    "sieve_2000": "Сито 2,0 мм",
    "sieve_4000": "Сито 4,0 мм",
    "sieve_5600": "Сито 5,6 мм",
    "sieve_8000": "Сито 8,0 мм",
    "sieve_11200": "Сито 11,2 мм",
    "sieve_16000": "Сито 16,0 мм",
    "sieve_22400": "Сито 22,4 мм",
    "sieve_31500": "Сито 31,5 мм",
}

# Цвет моделей постоянен во всех рисунках — читатель статьи может сопоставить
# одну и ту же модель на разных графиках.
_TAB20 = plt.get_cmap("tab20").colors
_COLOR_LOCK: dict = {}


def lock_colors(models) -> None:
    for i, m in enumerate(sorted(models)):
        _COLOR_LOCK[m] = _TAB20[i % len(_TAB20)]


def model_color(name: str) -> str:
    return _COLOR_LOCK.get(name, "#607d8b")


def label_of(col: str) -> str:
    return TARGET_LABELS.get(col, FEATURE_LABELS.get(col, col))


def save(fig: plt.Figure, outdir: Path, name: str) -> None:
    path = outdir / name
    fig.savefig(path)
    plt.close(fig)
    print(f"   📊 {path}")


# ---------------------------------------------------------------------------
# 1–3. Тепловые карты и средний R²
# ---------------------------------------------------------------------------

def plot_heatmaps(df: pd.DataFrame, outdir: Path) -> None:
    pivot_r2 = df.pivot(index="model", columns="target", values="r2")
    pivot_rmse = df.pivot(index="model", columns="target", values="rmse")
    order = pivot_r2.mean(axis=1).sort_values(ascending=False).index
    pivot_r2, pivot_rmse = pivot_r2.loc[order], pivot_rmse.loc[order]

    for pivot, name, fmt, cmap, vminmax in [
        (pivot_r2, "r2_heatmap.png", "{:+.2f}", "RdYlGn", (0, 1)),
        (pivot_rmse, "rmse_heatmap.png", "{:.3f}", "viridis_r", None),
    ]:
        fig, ax = plt.subplots(figsize=(1.6 * len(pivot.columns) + 3, 1.0 * len(pivot.index) + 2))
        im = ax.imshow(pivot.values, cmap=cmap, vmin=None if vminmax is None else vminmax[0],
                       vmax=None if vminmax is None else vminmax[1], aspect="auto")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([label_of(c) for c in pivot.columns], rotation=20, ha="right")
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index)
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                v = pivot.values[i, j]
                if not np.isnan(v):
                    ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=9,
                            color="black")
        title = "Качество моделей (R²)" if "r2" in name else "Ошибка моделей (RMSE)"
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        save(fig, outdir, name)


def plot_mean_r2_bar(df: pd.DataFrame, outdir: Path) -> None:
    agg = df.groupby("model")["r2"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(agg) + 2))
    colors = ["#2e7d32" if v > 0.7 else "#f9a825" if v > 0.4 else "#c62828" for v in agg.values]
    bars = ax.barh(agg.index, agg.values, color=colors)
    for b, v in zip(bars, agg.values):
        ax.text(v + 0.005, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlabel("Средний R² по всем целям")
    ax.set_title("Сравнение методов машинного обучения")
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlim(min(-0.05, agg.min() - 0.05), min(1.0, max(agg.max() + 0.05, 0.05)))
    ax.grid(axis="x", alpha=0.3)
    save(fig, outdir, "mean_r2_bar.png")


# ---------------------------------------------------------------------------
# 4–6. Предсказание vs факт, остатки, распределения целей
# ---------------------------------------------------------------------------

def _pred_actual_stats(yt, yp):
    ss = np.sum((yt - yt.mean()) ** 2)
    r2 = 1 - np.sum((yt - yp) ** 2) / ss if ss > 0 else float("nan")
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    mae = float(np.mean(np.abs(yt - yp)))
    return r2, rmse, mae


def plot_pred_vs_actual(oof, best_model, outdir, fname="pred_vs_actual_best.png",
                        suptitle=None):
    targets = _targets_of(oof)
    n = len(targets)
    cols = min(n, 2)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.5 * cols, 5 * rows), squeeze=False)
    for k, t in enumerate(targets):
        ax = axes[k // cols][k % cols]
        y_true = oof[f"actual_{t}"].values
        y_pred = oof[f"oof_{t}"].values
        m = ~(np.isnan(y_true) | np.isnan(y_pred))
        yt, yp = y_true[m], y_pred[m]
        r2, rmse, mae = _pred_actual_stats(yt, yp)
        unit = TARGET_UNITS.get(t, "")
        lim_lo, lim_hi = min(yt.min(), yp.min()), max(yt.max(), yp.max())
        pad = (lim_hi - lim_lo) * 0.05 or 1.0
        ax.plot([lim_lo - pad, lim_hi + pad], [lim_lo - pad, lim_hi + pad], "r--", lw=1.2,
                label="y = x (идеал)")
        sigma = float(np.std(yt - yp))
        xs = np.linspace(lim_lo - pad, lim_hi + pad, 50)
        ax.fill_between(xs, xs - sigma, xs + sigma, alpha=0.15, color="red",
                        label=f"±1σ остатков ({sigma:.3f})")
        ax.scatter(yt, yp, s=18, alpha=0.6, edgecolors="none", color="#1565c0")
        ax.set_xlim(lim_lo - pad, lim_hi + pad)
        ax.set_ylim(lim_lo - pad, lim_hi + pad)
        ax.set_xlabel("Факт (лаборатория)")
        ax.set_ylabel("Предсказание (CV)")
        ax.set_title(f"{label_of(t)}\nR²={r2:.3f} | RMSE={rmse:.3f} {unit} | MAE={mae:.3f} {unit}")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(alpha=0.3)
    fig.suptitle(suptitle or f"Предсказание vs Факт — {best_model} (out-of-fold CV)", y=1.001)
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")
    save(fig, outdir, fname)


def plot_residuals(oof, best_model, outdir):
    targets = _targets_of(oof)
    fig, axes = plt.subplots(len(targets), 1, figsize=(8, 2.6 * len(targets)), squeeze=False)
    for i, t in enumerate(targets):
        res = (oof[f"actual_{t}"] - oof[f"oof_{t}"]).dropna()
        ax = axes[i][0]
        ax.hist(res, bins=30, color="#1565c0", alpha=0.75, edgecolor="white")
        ax.axvline(0, color="red", ls="--", lw=1.2)
        ax.set_title(f"{label_of(t)}: остатки (факт − предсказание), σ={res.std():.4f}")
        ax.set_xlabel("Остаток")
        ax.set_ylabel("Частота")
        ax.grid(alpha=0.3)
    fig.suptitle(f"Распределение ошибок лучшей модели ({best_model})", y=1.02)
    fig.tight_layout()
    save(fig, outdir, "residuals_best.png")

def plot_top_models_pred_vs_actual(oof_all, top_models, target, outdir):
    by_model = _oof_by_model(oof_all)
    models = [m for m in top_models if m in by_model and f"oof_{target}" in by_model[m].columns]
    if not models:
        return
    fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models), 4.6), squeeze=False)
    actual = by_model[models[0]][f"actual_{target}"].values
    lo, hi = np.nanmin(actual), np.nanmax(actual)
    pad = (hi - lo) * 0.06 or 1.0
    for ax, m in zip(axes[0], models):
        yp = by_model[m][f"oof_{target}"].values
        mask = ~(np.isnan(actual) | np.isnan(yp))
        yt, p = actual[mask], yp[mask]
        r2, rmse, mae = _pred_actual_stats(yt, p)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "r--", lw=1)
        ax.scatter(yt, p, s=16, alpha=0.65, color=model_color(m), edgecolors="none")
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel("Факт")
        ax.set_ylabel("Предсказание (CV)")
        ax.set_title(f"{m}\nR²={r2:.3f} | RMSE={rmse:.3f} | MAE={mae:.3f}")
        ax.grid(alpha=0.3)
    fig.suptitle(f"Сравнение моделей по цели «{label_of(target)}» (out-of-fold CV)")
    fig.tight_layout()
    save(fig, outdir, f"top_models_pred_vs_actual_{target}.png")
def plot_target_distributions(df_data: pd.DataFrame, targets: list, outdir: Path) -> None:
    fig, axes = plt.subplots(1, len(targets), figsize=(4 * len(targets), 3.4))
    axes = np.atleast_1d(axes)
    for ax, t in zip(axes, targets):
        vals = df_data[t].dropna()
        ax.hist(vals, bins=30, color="#00695c", alpha=0.8, edgecolor="white")
        ax.set_title(f"{label_of(t)} ({TARGET_UNITS.get(t, '')})")
        ax.set_xlabel("Значение")
        ax.grid(alpha=0.3)
        ax.text(0.03, 0.95, f"μ={vals.mean():.3f}\nσ={vals.std():.3f}\nn={len(vals)}",
                transform=ax.transAxes, va="top", fontsize=9,
                bbox=dict(fc="white", alpha=0.7, ec="grey"))
    fig.suptitle("Распределения значений целевых свойств")
    fig.tight_layout()
    save(fig, outdir, "target_distributions.png")


# ---------------------------------------------------------------------------
# 7–9. Сравнительные диаграммы метрик (новые)
# ---------------------------------------------------------------------------

def plot_metrics_grouped_bar(df: pd.DataFrame, outdir: Path) -> None:
    """Сгруппированные столбцы R² по целям — самый « газетный » вариант сравнения."""
    pivot = df.pivot(index="model", columns="target", values="r2")
    order = pivot.mean(axis=1).sort_values(ascending=False).index
    pivot = pivot.loc[order]
    targets = list(pivot.columns)
    x = np.arange(len(pivot.index))
    width = 0.8 / max(len(targets), 1)
    fig, ax = plt.subplots(figsize=(1.15 * len(pivot.index) * len(targets) ** 0.35 + 4, 6))
    for k, t in enumerate(targets):
        vals = pivot[t].fillna(0).values
        ax.bar(x + (k - len(targets) / 2 + 0.5) * width, vals, width * 0.95,
               label=label_of(t), color=plt.get_cmap("Set2")(k % 8), edgecolor="white")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index, rotation=35, ha="right")
    ax.set_ylabel("R²")
    ax.set_title("Точность моделей по целевым свойствам")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    save(fig, outdir, "metrics_grouped_bar.png")


def plot_model_ranking_boxplot(df: pd.DataFrame, outdir: Path) -> None:
    """Насколько стабильна модель между целями: boxplot R² + отдельные точки."""
    pivot = df.pivot(index="model", columns="target", values="r2")
    order = pivot.mean(axis=1).sort_values(ascending=False).index
    data = [pivot.loc[m].dropna().values for m in order]
    fig, ax = plt.subplots(figsize=(0.9 * len(order) + 4, 6))
    bp = ax.boxplot(data, patch_artist=True, labels=list(order), vert=True)
    for patch, m in zip(bp["boxes"], order):
        patch.set_facecolor(model_color(m))
        patch.set_alpha(0.65)
    for i, vals in enumerate(data, start=1):
        ax.scatter(np.full(len(vals), i) + np.random.uniform(-0.08, 0.08, len(vals)),
                   vals, color="black", s=18, zorder=3, alpha=0.8)
    ax.axhline(0, color="grey", lw=0.8, ls="--")
    ax.set_ylabel("R² по целям")
    ax.set_title("Стабильность качества моделей между целевыми свойствами")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    ax.grid(axis="y", alpha=0.3)
    save(fig, outdir, "model_ranking_boxplot.png")


def plot_mae_rmse_scatter(df: pd.DataFrame, outdir: Path) -> None:
    """MAE против RMSE: RMSE ≫ MAE ⇒ модель даёт редкие крупные ошибки (выбросы)."""
    fig, ax = plt.subplots(figsize=(7, 6))
    for m, sub in df.groupby("model"):
        ax.scatter(sub["mae"], sub["rmse"], s=55, color=model_color(m),
                   edgecolor="black", linewidth=0.5, label=m, alpha=0.9)
    lim = max(df["rmse"].max(), df["mae"].max()) * 1.1
    ax.plot([0, lim], [0, lim], "k--", lw=0.9, label="RMSE = MAE (нет выбросов)")
    ax.set_xlabel("MAE")
    ax.set_ylabel("RMSE")
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    ax.grid(alpha=0.3)
    save(fig, outdir, "mae_rmse_scatter.png")


# ---------------------------------------------------------------------------
# 10–11. Прямое сравнение лучших моделей по OOF
# ---------------------------------------------------------------------------
def _targets_of(frame: pd.DataFrame) -> list:
    return [c[len("oof_"):] for c in frame.columns if c.startswith("oof_")]

def _oof_by_model(oof_all: pd.DataFrame) -> dict:
    return {name: sub.reset_index(drop=True) for name, sub in oof_all.groupby("model")}


def plot_top_models_pred_vs_actual(oof_all: pd.DataFrame, top_models: list,
                                   target: str, outdir: Path) -> None:
    """Один график, несколько моделей — визуальное сравнение точности по одной цели."""
    by_model = _oof_by_model(oof_all)
    models = [m for m in top_models if m in by_model and target in by_model[m].columns]
    if not models:
        return
    fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models), 4.6), squeeze=False)
    actual = by_model[models[0]]["actual"].values
    lo, hi = np.nanmin(actual), np.nanmax(actual)
    pad = (hi - lo) * 0.06 or 1.0
    for ax, m in zip(axes[0], models):
        yp = by_model[m][target].values
        mask = ~(np.isnan(actual) | np.isnan(yp))
        yt, p = actual[mask], yp[mask]
        r2, rmse, mae = _pred_actual_stats(yt, p)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "r--", lw=1)
        ax.scatter(yt, p, s=16, alpha=0.65, color=model_color(m), edgecolors="none")
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel("Факт")
        ax.set_ylabel("Предсказание (CV)")
        ax.set_title(f"{m}\nR²={r2:.3f} | RMSE={rmse:.3f} | MAE={mae:.3f}")
        ax.grid(alpha=0.3)
    fig.suptitle(f"Сравнение моделей по цели «{label_of(target)}» (out-of-fold CV)")
    fig.tight_layout()
    save(fig, outdir, f"top_models_pred_vs_actual_{target}.png")


def plot_residual_density(oof_all, top_models, outdir):
    by_model = _oof_by_model(oof_all)
    targets = sorted({c[len("oof_"):] for sub in by_model.values()
                      for c in sub.columns if c.startswith("oof_")})
    models = [m for m in top_models if m in by_model]
    if not models:
        return
    fig, axes = plt.subplots(1, len(targets), figsize=(4.3 * len(targets), 3.6), squeeze=False)
    for ax, t in zip(axes[0], targets):
        for m in models:
            sub = by_model[m]
            if f"oof_{t}" not in sub.columns:
                continue
            res = (sub[f"actual_{t}"] - sub[f"oof_{t}"]).dropna().values
            if len(res) < 10 or np.std(res) == 0:
                continue
            z = (res - res.mean()) / res.std()
            xs = np.linspace(np.quantile(z, 0.005), np.quantile(z, 0.995), 200)
            ax.plot(xs, gaussian_kde(z)(xs), color=model_color(m), lw=1.6, label=m)
        ax.axvline(0, color="black", ls="--", lw=0.9)
        ax.set_title(label_of(t))
        ax.set_xlabel("Нормализованный остаток (факт − прогноз)/σ")
        ax.set_ylabel("Плотность")
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=8, loc="upper right")
    fig.suptitle("Форма распределения ошибок лучших моделей")
    fig.tight_layout()
    save(fig, outdir, "residual_density_top.png")


# ---------------------------------------------------------------------------
# 12. Кривые обучения
# ---------------------------------------------------------------------------

def plot_learning_curves(X: pd.DataFrame, y: pd.DataFrame, estimators: dict,
                         outdir: Path, cv: int = 4) -> None:
    """Кривые обучения топ-моделей по всем целям (сетка подграфиков «цель × модель»).

    Гиперпараметры не подбираются (это было бы слишком медленно): используется
    разумная базовая конфигурация того же семейства, что и участник сравнения.
    """
    if not estimators:
        return
    targets = list(y.columns)
    names = list(estimators)
    fig, axes = plt.subplots(len(targets), len(names),
                             figsize=(4.6 * len(names), 3.7 * len(targets)), squeeze=False)
    sizes = np.linspace(0.2, 1.0, 5)
    for ti, target in enumerate(targets):
        yv = y[target].values.astype(float)
        mask = ~np.isnan(yv)
        Xs, ys = X[mask], yv[mask]
        for mi, name in enumerate(names):
            ax = axes[ti][mi]
            t0 = time.time()
            try:
                train_sizes, train_scores, val_scores = learning_curve(
                    estimators[name], Xs, ys, train_sizes=sizes, cv=cv, scoring="r2",
                    n_jobs=1, shuffle=True, random_state=42)
            except Exception as e:
                ax.set_title(f"{name}\n{target}: ошибка ({e})", fontsize=9)
                print(f"   ⚠️  learning_curve({name}, {target}) пропущена: "
                      f"{e} ({time.time()-t0:.1f}s)")
                continue
            for scores, style, lbl in ((train_scores, "-", "train"),
                                       (val_scores, "--", "CV")):
                mean, std = scores.mean(axis=1), scores.std(axis=1)
                ax.plot(train_sizes, mean, "o" + style, color=model_color(name), lw=1.5,
                        label=lbl)
                ax.fill_between(train_sizes, mean - std, mean + std,
                                color=model_color(name), alpha=0.15)
            ax.axhline(0, color="grey", lw=0.7, ls=":")
            ax.set_title(f"{name} → {label_of(target)}", fontsize=10)
            ax.set_xlabel("Объём обучающей выборки")
            ax.set_ylabel("R²")
            ax.legend(fontsize=7)
            ax.grid(alpha=0.3)
    fig.suptitle("Кривые обучения: расхождение train/CV показывает нехватку данных", y=1.005)
    fig.tight_layout()
    save(fig, outdir, "learning_curve.png")


# ---------------------------------------------------------------------------
# 13–14. Важность признаков и корреляции
# ---------------------------------------------------------------------------

def plot_feature_importance(X: pd.DataFrame, y: pd.DataFrame, best_model: str,
                            outdir: Path, registry_getter) -> None:
    """Permutation importance (универсально) + MDI для деревьев — два столбца на признак.

    Важность считается на OOF-предсказаниях (train/test разнесены по фолдам),
    иначе permutation importance на обучающей выборке переобученной модели
    даёт бессмысленные нули.
    """
    est = registry_getter(best_model)
    if est is None:
        est = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
        best_model = f"{best_model} (замена: RandomForest)"
    target = y.columns[0]
    yv = y[target].values.astype(float)
    mask = ~np.isnan(yv)
    Xs, ys = X[mask], yv[mask]
    pipe = clone(est) if isinstance(est, Pipeline) else Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
        ("model", clone(est)),
    ])
    try:
        oof_pred = cross_val_predict(pipe, Xs, ys, cv=KFold(5, shuffle=True, random_state=42),
                                     n_jobs=1)
        base_r2 = r2_score(ys, oof_pred)
        # permutation_importance требует УЖЕ обученный оценщик: предсказания на CV-фолдах
        # (train/test разнесены), а «эталонный» R² считаем вручную.
        fitted_pipe = clone(pipe).fit(Xs, ys)

        def _perm_scorer(_est, X_perm, y_oof):
            return r2_score(y_oof, _est.predict(X_perm))

        perm = permutation_importance(fitted_pipe, Xs, oof_pred, scoring=_perm_scorer,
                                      n_repeats=8, random_state=42, n_jobs=1)
        # обучение на всём датасете — только ради MDI (внутренняя важность дерева)
        mdi = None
        mdl = fitted_pipe.named_steps.get("model")
        if hasattr(mdl, "feature_importances_"):
            mdi = np.asarray(getattr(mdl, "feature_importances_"), dtype=float)
        imp = pd.DataFrame({"permutation": perm.importances_mean,
                            "permutation_std": perm.importances_std}, index=X.columns)
        if mdi is not None and len(mdi) == len(imp):
            imp["MDI"] = mdi
        imp = imp.sort_values("permutation")
        print(f"   ℹ️  OOF R² модели «{best_model}» для цели «{label_of(target)}»: {base_r2:.4f}")
    except Exception as e:
        print(f"   ⚠️  feature importance пропущена: {e}")
        return

    fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(imp) + 2.5))
    ypos = np.arange(len(imp))
    has_mdi = "MDI" in imp.columns
    if has_mdi:
        ax.barh(ypos - 0.2, imp["permutation"], height=0.38, color="#1565c0",
                label="Permutation importance (ΔR² на CV-предсказаниях)",
                yerr=imp["permutation_std"], error_kw=dict(lw=0.8, ecolor="grey"))
        scale = imp["MDI"].max() / max(np.nanmax(imp["permutation"]), 1e-12)
        ax.barh(ypos + 0.2, imp["MDI"] / scale, height=0.38, color="#ef6c00",
                label="MDI (внутренняя важность дерева, масштаб совмещён)")
    else:
        ax.barh(ypos, imp["permutation"], color="#1565c0", yerr=imp["permutation_std"])
    ax.set_yticks(ypos)
    ax.set_yticklabels([label_of(c) for c in imp.index], fontsize=9)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Важность признака (падение R² при перемешивании столбца)")
    ax.set_title(f"Вклад составных частей смеси в «{label_of(target)}»\n"
                 f"модель: {best_model} (OOF R²={base_r2:.3f})")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    save(fig, outdir, "feature_importance.png")


def plot_correlation_with_targets(X: pd.DataFrame, y: pd.DataFrame, outdir: Path) -> None:
    """Столбчатая диаграмма корреляций каждого признака с каждой целью."""
    both = pd.concat([X, y], axis=1).corr(numeric_only=True)
    feats = [c for c in X.columns]
    order = both.loc[y.columns, feats].abs().max(axis=0).sort_values(ascending=False).index
    feats = list(order)
    fig, ax = plt.subplots(figsize=(0.42 * len(feats) + 5, 5.2))
    xs = np.arange(len(feats))
    width = 0.8 / max(len(y.columns), 1)
    cmap = plt.get_cmap("coolwarm")
    for k, t in enumerate(y.columns):
        vals = both.loc[t, feats].fillna(0).values
        ax.bar(xs + (k - len(y.columns) / 2 + 0.5) * width, vals, width * 0.95,
               label=label_of(t), color=cmap(0.15 + 0.7 * k / max(len(y.columns) - 1, 1)),
               edgecolor="white")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels([label_of(c) for c in feats], rotation=60, ha="right", fontsize=9)
    ax.set_ylabel("Линейный коэффициент корреляции Пирсона")
    ax.set_title("Связь состава смеси со свойствами (признаки упорядочены по силе связи)")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    save(fig, outdir, "correlation_with_targets.png")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Plot comparison results")
    parser.add_argument("--indir", default=str(PROJECT_ROOT / "export" / "comparison"))
    parser.add_argument("--outdir", default=None, help="default: <indir>/figures")
    parser.add_argument("--data", default=str(PROJECT_ROOT / "export" / "training_data.csv"))
    parser.add_argument("--no-learning-curves", dest="learning_curves", action="store_false",
                        default=True, help="Пропустить кривые обучения (они медленно считаются)")
    parser.add_argument("--no-importance", dest="importance", action="store_false", default=True,
                        help="Пропустить графики важности признаков")
    args = parser.parse_args(argv)

    indir = Path(args.indir)
    outdir = Path(args.outdir) if args.outdir else indir / "figures"
    outdir.mkdir(parents=True, exist_ok=True)

    res_path = indir / "comparison_results.csv"
    oof_path = indir / "oof_predictions.csv"
    if not res_path.exists():
        print(f"❌ Не найден {res_path}. Сначала запустите: python python/compare_models.py")
        return 1

    df = pd.read_csv(res_path)
    lock_colors(df["model"].unique())
    print(f"📈 Графиков: {df['model'].nunique()} моделей × {df['target'].nunique()} целей")

    # Рейтинг моделей (как в отчёте compare_models.py)
    pivot = df.pivot(index="model", columns="target", values="r2")
    rating = pivot.rank(axis=0, ascending=False).mean(axis=1).sort_values()
    best_model = rating.index[0]
    top3 = list(rating.index[:3])

    plot_heatmaps(df, outdir)
    plot_mean_r2_bar(df, outdir)
    plot_metrics_grouped_bar(df, outdir)
    plot_model_ranking_boxplot(df, outdir)
    plot_mae_rmse_scatter(df, outdir)

    oof_all = None
    if oof_path.exists():
        oof_all = pd.read_csv(oof_path)
        if best_model not in set(oof_all["model"]):
            best_model = oof_all["model"].iloc[0]
        sub = oof_all[oof_all.model == best_model].reset_index(drop=True)
        plot_pred_vs_actual(sub, best_model, outdir)
        plot_residuals(sub, best_model, outdir)
        for t in _targets_of(sub):
            plot_top_models_pred_vs_actual(oof_all, top3, t, outdir)
        plot_residual_density(oof_all, top3, outdir)
    else:
        print("⚠️  Нет oof_predictions.csv — пропущены графики предсказаний "
              "(перезапустите compare_models.py)")

    # --- Данные для «продвинутых» графиков (кривые обучения, важность признаков) ---
    X = y = None
    data_path = Path(args.data)
    if data_path.exists():
        try:
            X, y, _, target_order = load_training_data_raw(str(data_path))
            if X.columns.tolist() != sorted(X.columns.tolist()):
                X = X[sorted(X.columns.tolist())]
            plot_target_distributions(pd.read_csv(data_path),
                                      [t for t in TARGET_UNITS if t in y.columns], outdir)
            plot_correlation_with_targets(X, y, outdir)
        except Exception as e:
            print(f"⚠️  Данные недоступны для части графиков: {e}")

    if X is not None and y is not None:
        try:
            sys.path.insert(0, str(SCRIPT_DIR))
            import compare_models as cm
            registry = cm.build_registry(quick=True)

            def registry_getter(name):
                item = registry.get(name)
                return item[0] if item else None

            # Для переобучающих графиков берём только быстрые методы; медленные
            # (GP/SVR/MLP) заменяем базовой конфигурацией аналогичного семейства.
            SLOW = ("GaussianProcessRegressor", "SVR", "MLPRegressor")
            FAST_TOP = [m for m in top3
                        if m in registry and not any(
                            s in type(registry[m][0].named_steps.get("model")).__name__
                            for s in SLOW)]
            extra = {"RandomForest": RandomForestRegressor(n_estimators=200, random_state=42,
                                                           n_jobs=-1)}

            def base_pipeline(name):
                """Pipeline победителя с фиксированными (средними) гиперпараметрами."""
                pipe = registry[name][0]
                inner = clone(pipe.named_steps["model"]) if isinstance(pipe, Pipeline) \
                    else clone(pipe)
                grid = registry[name][1]
                for key, values in grid.items():
                    attr = key.replace("model__", "")
                    if values and hasattr(inner, attr):
                        mid = values[len(values) // 2] if isinstance(values, list) else values
                        try:
                            setattr(inner, attr, mid)
                        except Exception:
                            pass
                return cm.make_pre_pipeline(inner)

            if args.learning_curves:
                estimators = {}
                for m in (FAST_TOP or [])[:3]:
                    estimators[m] = base_pipeline(m)
                if not estimators:  # все топ-модели медленные — рисуем эталонный RF
                    estimators["RandomForest"] = cm.make_pre_pipeline(
                        extra["RandomForest"])
                plot_learning_curves(X, y, estimators, outdir)

            if args.importance:
                best_for_imp = best_model if best_model in registry and not any(
                    s in type(registry[best_model][0].named_steps.get("model")).__name__
                    for s in SLOW) else None
                if best_for_imp is None:
                    print("   ℹ️  Победитель слишком медленный для permutation importance — "
                          "использую RandomForest как интерпретируемый эталон")
                    rf_pipe = cm.make_pre_pipeline(extra["RandomForest"])

                    def registry_getter_rf(_n):
                        return rf_pipe

                    plot_feature_importance(X, y, "RandomForest", outdir, registry_getter_rf)
                else:
                    plot_feature_importance(X, y, best_for_imp, outdir, registry_getter)
        except Exception as e:
            print(f"⚠️  Продвинутые графики пропущены: {e}")

    print(f"✅ Графики сохранены в {outdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
