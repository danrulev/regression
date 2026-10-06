#!/usr/bin/env python3
"""
plot_comparison.py — Генерация наглядных графиков по результатам compare_models.py.

На входе: export/comparison/comparison_results.csv + OOF-предсказания лучшей модели
          (export/comparison/oof_predictions.csv, создаётся в compare_models.py).

На выходе (export/comparison/figures/):
  1. r2_heatmap.png            — тепловая карта R² (модель × цель)
  2. rmse_heatmap.png          — тепловая карта RMSE (модель × цель)
  3. mean_r2_bar.png           — средний R² моделей с ранжированием
  4. pred_vs_actual_best.png   — «Предсказание vs Факт» для лучшей модели по каждой цели
                                 (OOF-CV, с R²/RMSE/MAE и доверительной полосой ±1σ остатков)
  5. residuals_best.png        — распределение остатков лучшей модели (гистограмма + zero-line)
  6. target_distributions.png  — распределения целевых переменных (наглядно о шуме/разбросе)

Запуск:
    python python/plot_comparison.py
    python python/plot_comparison.py --indir export/comparison --outdir export/comparison/figures
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SCRIPT_DIR = Path(__file__).parent.absolute()
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from utils.data_loader import TARGET_UNITS  # noqa: E402

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "figure.dpi": 130,
    "savefig.bbox": "tight",
})

TARGET_LABELS = {
    "max_density": "Макс. плотность",
    "bulk_density": "Плотность скелета",
    "rut_depth_mm": "Глубина колеи",
    "water_resistance": "Водостойкость",
}


def save(fig: plt.Figure, outdir: Path, name: str) -> None:
    path = outdir / name
    fig.savefig(path)
    plt.close(fig)
    print(f"   📊 {path}")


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
        ax.set_xticklabels([TARGET_LABELS.get(c, c) for c in pivot.columns], rotation=20, ha="right")
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index)
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                v = pivot.values[i, j]
                if not np.isnan(v):
                    ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=9,
                            color="black")
        title = "Качество моделей (R², честный CV)" if "r2" in name else "Ошибка моделей (RMSE, честный CV)"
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
    ax.set_xlabel("Средний R² по всем целям (честный CV)")
    ax.set_title("Сравнение методов машинного обучения")
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlim(min(-0.05, agg.min() - 0.05), min(1.0, max(agg.max() + 0.05, 0.05)))
    ax.grid(axis="x", alpha=0.3)
    save(fig, outdir, "mean_r2_bar.png")


def plot_pred_vs_actual(oof: pd.DataFrame, best_model: str, outdir: Path) -> None:
    targets = [c for c in oof.columns if c != "actual"]
    n = len(targets)
    cols = min(n, 2)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.5 * cols, 5 * rows), squeeze=False)
    for k, t in enumerate(targets):
        ax = axes[k // cols][k % cols]
        y_true = oof["actual"].values
        y_pred = oof[t].values
        m = ~(np.isnan(y_true) | np.isnan(y_pred))
        yt, yp = y_true[m], y_pred[m]
        ss = np.sum((yt - yt.mean()) ** 2)
        r2 = 1 - np.sum((yt - yp) ** 2) / ss if ss > 0 else float("nan")
        rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
        mae = float(np.mean(np.abs(yt - yp)))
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
        ax.set_title(f"{TARGET_LABELS.get(t, t)}\nR²={r2:.3f} | RMSE={rmse:.3f} {unit} | MAE={mae:.3f} {unit}")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(alpha=0.3)
    fig.suptitle(f"Предсказание vs Факт — лучшая модель: {best_model} (out-of-fold CV)", y=1.001)
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")
    save(fig, outdir, "pred_vs_actual_best.png")


def plot_residuals(oof: pd.DataFrame, best_model: str, outdir: Path) -> None:
    targets = [c for c in oof.columns if c != "actual"]
    fig, axes = plt.subplots(len(targets), 1, figsize=(8, 2.6 * len(targets)), squeeze=False)
    for i, t in enumerate(targets):
        res = (oof["actual"] - oof[t]).dropna()
        ax = axes[i][0]
        ax.hist(res, bins=30, color="#1565c0", alpha=0.75, edgecolor="white")
        ax.axvline(0, color="red", ls="--", lw=1.2)
        ax.set_title(f"{TARGET_LABELS.get(t, t)}: остатки (факт − предсказание), σ={res.std():.4f}")
        ax.set_xlabel("Остаток")
        ax.set_ylabel("Частота")
        ax.grid(alpha=0.3)
    fig.suptitle(f"Распределение ошибок лучшей модели ({best_model})", y=1.02)
    fig.tight_layout()
    save(fig, outdir, "residuals_best.png")


def plot_target_distributions(df_data: pd.DataFrame, targets: list, outdir: Path) -> None:
    fig, axes = plt.subplots(1, len(targets), figsize=(4 * len(targets), 3.4))
    axes = np.atleast_1d(axes)
    for ax, t in zip(axes, targets):
        vals = df_data[t].dropna()
        ax.hist(vals, bins=30, color="#00695c", alpha=0.8, edgecolor="white")
        ax.set_title(f"{TARGET_LABELS.get(t, t)} ({TARGET_UNITS.get(t, '')})")
        ax.set_xlabel("Значение")
        ax.grid(alpha=0.3)
        ax.text(0.03, 0.95, f"μ={vals.mean():.3f}\nσ={vals.std():.3f}\nn={len(vals)}",
                transform=ax.transAxes, va="top", fontsize=9,
                bbox=dict(fc="white", alpha=0.7, ec="grey"))
    fig.suptitle("Распределения целевых свойств (весь датасет)")
    fig.tight_layout()
    save(fig, outdir, "target_distributions.png")


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot comparison results")
    parser.add_argument("--indir", default=str(PROJECT_ROOT / "export" / "comparison"))
    parser.add_argument("--outdir", default=None, help="default: <indir>/figures")
    parser.add_argument("--data", default=str(PROJECT_ROOT / "export" / "training_data.csv"))
    args = parser.parse_args()

    indir = Path(args.indir)
    outdir = Path(args.outdir) if args.outdir else indir / "figures"
    outdir.mkdir(parents=True, exist_ok=True)

    res_path = indir / "comparison_results.csv"
    oof_path = indir / "oof_predictions.csv"
    if not res_path.exists():
        print(f"❌ Не найден {res_path}. Сначала запустите: python python/compare_models.py")
        return 1

    df = pd.read_csv(res_path)
    print(f"📈 Графиков: {df['model'].nunique()} моделей × {df['target'].nunique()} целей")

    plot_heatmaps(df, outdir)
    plot_mean_r2_bar(df, outdir)

    if oof_path.exists():
        oof = pd.read_csv(oof_path)
        # лучшая модель = минимальная средняя ранговая позиция по R² (как в отчёте)
        pivot = df.pivot(index="model", columns="target", values="r2")
        best_model = pivot.rank(axis=0, ascending=False).mean(axis=1).sort_values().index[0]
        if best_model not in set(oof["model"]):
            best_model = oof["model"].iloc[0]
        sub = oof[oof.model == best_model].reset_index(drop=True)
        targets = [c for c in sub.columns if c not in ("model", "actual")]
        plot_pred_vs_actual(sub[["actual"] + targets], best_model, outdir)
        plot_residuals(sub[["actual"] + targets], best_model, outdir)
    else:
        print("⚠️  Нет oof_predictions.csv — пропущены графики предсказаний (перезапустите compare_models.py)")

    data_path = Path(args.data)
    if data_path.exists():
        raw = pd.read_csv(data_path)
        targets = [t for t in TARGET_UNITS if t in raw.columns]
        if targets:
            plot_target_distributions(raw, targets, outdir)

    print(f"✅ Графики сохранены в {outdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
