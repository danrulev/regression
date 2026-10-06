#!/usr/bin/env python3
"""
compare_models.py — Сравнительный эксперимент нескольких методов машинного обучения.

Проект изначально обучал только регрессионные модели (ElasticNet/Ridge, DecisionTree).
Этот скрипт добавляет новые методы и сравнивает их на ЕДИНЫХ данных и ЕДИНОЙ схеме
валидации (StratifiedKFold по коридору целевой переменной, честный CV: вся предобработка
внутри Pipeline, т.е. внутри каждого фолда — без data leakage).

Методы-участники (все регрессоры):
  1. Linear        — Ridge (линейная базовая линия)
  2. ElasticNet    — линейная модель с L1+L2 (аналог текущего train_ridge.py)
  3. RandomForest  — ансамбль бэггинга деревьев
  4. ExtraTrees    — сверхрандомизированные деревья (сильнее против шума)
  5. GBM           — GradientBoostingRegressor (бустинг)
  6. HistGB        — HistGradientBoostingRegressor (быстрый бустинг, сам справляется с NaN)
  7. SVR_rbf       — Support Vector Regression (радиальное ядро)
  8. KNN           — K-Nearest Neighbors
  9. MLP           — многослойный перцептрон (нейросеть 2 скрытых слоя)
 10. GaussianProc  — гауссовский процесс (даёт не только прогноз, но и оценку неопределённости)

Итоги эксперимента сохраняются в export/comparison/:
  - comparison_results.csv   — метрики по каждой модели и цели
  - comparison_report.md     — отчёт: рейтинг моделей, лучшие модели по целям,
                              ограничения и перспективы каждого метода
  - best_model.json          — финальная модель-победитель, обученная на всех данных

Запуск:
    python python/compare_models.py                 # все методы, cv=5
    python python/compare_models.py --targets max_density,bulk_density
    python python/compare_models.py --quick         # быстрая подсетка гиперпараметров
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SCRIPT_DIR = Path(__file__).parent.absolute()
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from utils.data_loader import load_training_data_raw, TARGET_UNITS  # noqa: E402

warnings.filterwarnings("ignore")
RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Регистрация моделей
# ---------------------------------------------------------------------------

def make_pre_pipeline(estimator):
    """Общая предобработка: медиана-импутация -> RobustScaler -> модель."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
        ("model", estimator),
    ])


class LogTransformer:
    """log1p / expm1 — сжатие масштаба цели (помогает SVR/MLP на малозначных величинах)."""

    @staticmethod
    def __call__(y):
        return np.log1p(y - y.min() + 1e-9) if np.nanmin(y) < 0 else np.log1p(y)

    @staticmethod
    def inverse(y):
        return np.expm1(y)


def _make_logy_pipeline(estimator, transformer=None):
    """Pipeline с атрибутом target_transformer — учитывается в honest_cv_predict."""
    pipe = make_pre_pipeline(estimator)
    pipe.target_transformer = transformer or LogTransformer()
    return pipe


def build_registry(quick: bool = False):
    """Возвращает {имя: (pipeline, param_grid)}."""
    reg = {}

    reg["Linear_Ridge"] = (
        make_pre_pipeline(Ridge(random_state=RANDOM_STATE)),
        {"model__alpha": [0.1, 1.0, 10.0, 100.0]},
    )
    reg["ElasticNet"] = (
        make_pre_pipeline(ElasticNet(max_iter=5000, random_state=RANDOM_STATE)),
        {"model__alpha": [0.001, 0.01, 0.1, 1.0], "model__l1_ratio": [0.1, 0.5, 0.9]},
    )
    reg["DecisionTree"] = (
        make_pre_pipeline(DecisionTreeRegressor(random_state=RANDOM_STATE)),
        {"model__max_depth": [4, 6, 8], "model__min_samples_leaf": [2, 5, 10]},
    )
    reg["RandomForest"] = (
        make_pre_pipeline(RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)),
        {"model__n_estimators": [200], "model__max_depth": [None, 10, 20],
         "model__min_samples_leaf": [1, 3]} if not quick else
        {"model__n_estimators": [100], "model__max_depth": [None, 10]},
    )
    reg["ExtraTrees"] = (
        make_pre_pipeline(ExtraTreesRegressor(random_state=RANDOM_STATE, n_jobs=-1)),
        {"model__n_estimators": [200], "model__max_depth": [None, 12, 25],
         "model__min_samples_leaf": [1, 3]} if not quick else
        {"model__n_estimators": [100], "model__max_depth": [None]},
    )
    reg["GBM"] = (
        make_pre_pipeline(GradientBoostingRegressor(random_state=RANDOM_STATE)),
        {"model__n_estimators": [200, 400], "model__learning_rate": [0.05, 0.1],
         "model__max_depth": [3, 5]} if not quick else
        {"model__n_estimators": [200], "model__learning_rate": [0.1]},
    )
    # HistGB сам умеет пропускать NaN — отдельный пайплайн без импутера
    reg["HistGB"] = (
        Pipeline([("model", HistGradientBoostingRegressor(random_state=RANDOM_STATE))]),
        {"model__max_iter": [200, 400], "model__learning_rate": [0.05, 0.1],
         "model__max_depth": [None, 6]} if not quick else
        {"model__max_iter": [200]},
    )
    reg["SVR_rbf"] = (
        make_pre_pipeline(SVR()),
        {"model__C": [1.0, 10.0, 100.0], "model__epsilon": [0.01, 0.1]},
    )
    # SVR с лог-трансформацией цели: масштабы целей в этом датасете ~0.01..10 —
    # без трансформации epsilon и C подобраны «не под ту шкалу» (см. R² < 0 у чистого SVR)
    reg["SVR_rbf_logy"] = (
        _make_logy_pipeline(SVR()),
        {"model__C": [1.0, 10.0, 100.0], "model__epsilon": [0.001, 0.01, 0.1]},
    )
    reg["KNN"] = (
        make_pre_pipeline(KNeighborsRegressor(n_neighbors=7, weights="distance")),
        {},
    )
    reg["MLP"] = (
        make_pre_pipeline(MLPRegressor(random_state=RANDOM_STATE, max_iter=2000)),
        {"model__hidden_layer_sizes": [(64, 32), (128, 64)],
         "model__alpha": [1e-3, 1e-2], "model__learning_rate_init": [1e-3]},
    )
    reg["GaussianProc"] = (
        make_pre_pipeline(GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1),
            normalize_y=True, alpha=1e-6, random_state=RANDOM_STATE,
        )),
        {},  # без тюнинга: GP на 251 сэмплах и так быстрый, а grid удваивал бы время
    )
    return reg


# ---------------------------------------------------------------------------
# Честная кросс-валидация
# ---------------------------------------------------------------------------

def stratified_bins(y_col: np.ndarray, n_splits: int) -> np.ndarray:
    """Квантильные бины цели для стратификации (стабилизирует CV на малых выборках)."""
    valid = ~np.isnan(y_col)
    bins = np.zeros(len(y_col), dtype=int)
    try:
        bins[valid] = pd.qcut(y_col[valid], q=min(n_splits * 2, 8), labels=False,
                              duplicates="drop").astype(int)
    except Exception:
        pass
    return bins


def honest_cv_predict(pipeline, grid, X, y_col, groups=None, n_splits=5):
    """Честный CV: подбор гиперпараметров И обучение — строго внутри тренировочных фолдов.

    Если заданы `groups` (идентичные рецепты смесей), используется GroupKFold:
    повторные испытания одного рецепта не попадают одновременно в train и test —
    иначе дубли утекают в валидацию и R² оказывается искусственно завышенным.

    Если у pipeline задан target_transformer (log1p и т.п.), модель обучается на
    трансформированной цели, а OOF-предсказание возвращается в исходную шкалу.
    Это спасает чувствительные к масштабу методы (SVR, MLP) на целях с разбросом ~0.01.
    """
    tf = getattr(pipeline, "target_transformer", None)
    if groups is not None and len(np.unique(groups)) >= n_splits:
        splitter = list(GroupKFold(n_splits=n_splits).split(X, y_col, groups))
    else:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
        splitter = skf.split(X, stratified_bins(y_col, n_splits))

    oof = np.full(len(y_col), np.nan)
    best_params_list = []
    for tr_idx, te_idx in splitter:
        valid_tr = tr_idx[~np.isnan(y_col[tr_idx])]  # строки без NaN в цели — только для обучения
        y_fit = y_col[valid_tr]
        if tf is not None:
            y_fit = tf(y_fit)
        gs = GridSearchCV(clone(pipeline), grid, cv=3, scoring="r2", n_jobs=1)
        gs.fit(X.iloc[valid_tr], y_fit)
        best_params_list.append(gs.best_params_)
        pred = gs.best_estimator_.predict(X.iloc[te_idx])
        if tf is not None:
            pred = tf.inverse(pred)
        oof[te_idx] = pred
    return oof, best_params_list


# ---------------------------------------------------------------------------
# Метрики и отчёт
# ---------------------------------------------------------------------------

LIMITATIONS = {
    "Linear_Ridge": "Не улавливает нелинейность (оптимум битума по плотности); чувствителен к выбросам и мультиколлинеарности.",
    "ElasticNet": "Как Ridge, но L1-часть может нестабильно выбирать признаки при сильной корреляции сит.",
    "DecisionTree": "Склонен к переобучению, прогнозы кусочно-постоянны, не экстраполирует за пределы обучающих значений.",
    "RandomForest": "Не экстраполирует (потолок = максимум обучающей выборки); риск переобучения при малом числе шумных образцов.",
    "ExtraTrees": "Как RF, чуть более гладкие оценки; тоже ограничен диапазоном обучающих данных.",
    "GBM": "Чувствителен к гиперпараметрам и шуму; медленный тюнинг; плохо работает с очень малыми выборками (<100).",
    "HistGB": "Оптимизирован под большие данные; на ~250 сэмплах легко переобучается без регуляризации (min_samples_leaf, l2).",
    "SVR_rbf": "Плохо масштабируется (O(n^2)); требует тонкой настройки C/epsilon; интерпретируемость низкая.",
    "KNN": 'Проклятие размерности при 18 признаках; нулевая способность к обобщению вне локальных кластеров; нет «знания» о структуре смеси.',
    "MLP": "На малых лабораторных выборках нестабилен (сходимость зависит от инициализации); чёрный ящик; требует много данных.",
    "GaussianProc": "O(n^3) по памяти/времени — неприменим при n > ~10 000; требует ручной спецификации ядра; чувствителен к выбранному пространству признаков.",
}

PROSPECTS = {
    "Linear_Ridge": "Базовая линия и интерпретируемая физика: коэффициенты можно сопоставить с ГОСТ-эмпирикой; хорош как компонент стекинга.",
    "ElasticNet": "Отсекает нерелевантные сита (sparse-решение) — полезен для feature selection перед сложными моделями.",
    "DecisionTree": "Прозрачные правила для технолога («если битум < 5.2% …»); основа для объяснимого ИИ.",
    "RandomForest": "Перспективен для importance-анализа признаков и как сильный базовый ансамбль; easy deploy.",
    "ExtraTrees": "Хорошо оценивает важность коррелированных гранулометрических признаков; кандидат №1 при умеренном шуме.",
    "GBM": "Лидер табличных соревнований; перспектива — Optuna-тюнинг + early stopping при росте базы данных.",
    "HistGB": "При накоплении тысяч образцов станет основным методом: нативная работа с NaN, скорость, cat-признаки (тип смеси).",
    "SVR_rbf": "Полезен при малых чистых выборках; перспектива — неопределённость через квантильный SVR.",
    "KNN": "Простой поиск аналогов существующих составов («поиск рецептурных близнецов»), а не основной предиктор.",
    "MLP": "Перспективен при большой базе (>2000 образцов) или в гибриде physics-informed NN.",
    "GaussianProc": "Уже сейчас даёт интервалы доверия (±σ) — ценно для планирования лабораторных испытаний и активной выборки следующих составов.",
}


def compute_metrics(y_true, y_pred):
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    if mask.sum() < 3:
        return None
    yt, yp = y_true[mask], y_pred[mask]
    ss_tot = np.sum((yt - yt.mean()) ** 2)
    return {
        "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
        "mae": float(mean_absolute_error(yt, yp)),
        "r2": float(r2_score(yt, yp)) if ss_tot > 0 else float("nan"),
        "n": int(mask.sum()),
    }


def quality_label(r2):
    if r2 > 0.85:
        return "✅ Отлично"
    if r2 > 0.70:
        return "✅ Хорошо"
    if r2 > 0.50:
        return "⚠️ Удовл."
    return "❌ Низкое"


def main():
    parser = argparse.ArgumentParser(description="Compare ML methods with honest CV")
    parser.add_argument("--input", default=str(PROJECT_ROOT / "export" / "training_data.csv"))
    parser.add_argument("--outdir", default=str(PROJECT_ROOT / "export" / "comparison"))
    parser.add_argument("--targets", help="Comma-separated subset of targets")
    parser.add_argument("--features", help="Comma-separated subset of features")
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--models", help="Comma-separated model names (default: all)")
    parser.add_argument("--quick", action="store_true", help="Smaller hyperparameter grids")
    parser.add_argument("--no-save-oof", dest="save_oof", action="store_false", default=True,
                        help="Не сохранять out-of-fold предсказания (oof_predictions.csv)")
    parser.add_argument("--no-figures", dest="make_figures", action="store_false", default=True,
                        help="Не вызывать plot_comparison.py после сравнения")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    feature_order = args.features.split(",") if args.features else None
    target_order = args.targets.split(",") if args.targets else None
    X, y, feature_order, target_order = load_training_data_raw(
        args.input, feature_order, target_order)
    if feature_order != sorted(feature_order):
        feature_order = sorted(feature_order)
        X = X[feature_order]

    registry = build_registry(quick=args.quick)
    if args.models:
        wanted = args.models.split(",")
        registry = {k: v for k, v in registry.items() if k in wanted}

    print(f"\n🔬 Comparing {len(registry)} methods on {len(X)} samples, "
          f"{len(feature_order)} features, {len(target_order)} targets")
    print(f"   Honest {args.splits}-fold StratifiedCV (tuning inside each fold)\n")

    rows = []
    # OOF-предсказания всех моделей — сырьё для графиков в статье
    # (pred_vs_actual, остатки, сравнение «модель A vs модель B», т.п.)
    oof_frames = {}
    for name, (pipe, _grid) in registry.items():
        t0 = time.time()
        try:
            for j, target in enumerate(target_order):
                y_col = y.iloc[:, j].values.astype(float)
                oof, _ = honest_cv_predict(pipe, _grid, X, y_col, n_splits=args.splits)
                m = compute_metrics(y_col, oof)
                if m is None:
                    continue
                rows.append({"model": name, "target": target, **m})
                store = oof_frames.setdefault(name, {"actual": y_col})
                store[target] = oof
                print(f"   {name:15s} | {target:18s} | R²={m['r2']: .4f} | "
                      f"RMSE={m['rmse']:.4f} | MAE={m['mae']:.4f} "
                      f"{TARGET_UNITS.get(target, '')}")
        except Exception as e:
            print(f"   {name:15s} | FAILED: {e}")
        print(f"   ({name}: {time.time()-t0:.1f}s)")

    df = pd.DataFrame(rows)
    if df.empty:
        print("No results produced.")
        return 1

    csv_path = outdir / "comparison_results.csv"
    df.to_csv(csv_path, index=False)

    if args.save_oof and oof_frames:
        oof_rows = []
        for name, store in oof_frames.items():
            frame = pd.DataFrame(store)
            frame.insert(0, "model", name)
            oof_rows.append(frame)
        oof_path = outdir / "oof_predictions.csv"
        pd.concat(oof_rows, ignore_index=True).to_csv(oof_path, index=False)
        print(f"\n📦 OOF-предсказания: {oof_path}")

    # --- Рейтинг: средняя ранговая позиция по R² среди целей ---
    pivot = df.pivot(index="model", columns="target", values="r2")
    rank_by_target = pivot.rank(axis=0, ascending=False)
    rating = rank_by_target.mean(axis=1).sort_values()
    overall_r2 = df.groupby("model")["r2"].mean().sort_values(ascending=False)

    best_model_name = rating.index[0]
    best_overall = overall_r2.index[0]

    report = []
    report.append("# Сравнение методов машинного обучения\n")
    report.append(f"- Данные: `{args.input}` ({len(X)} образцов, {len(feature_order)} признаков)")
    report.append(f"- Валидация: честный {args.splits}-fold StratifiedCV "
                  "(импутация, масштабирование и подбор гиперпараметров — внутри каждого фолда)")
    report.append(f"- Целевые переменные: {', '.join(target_order)}\n")

    report.append("## Сводная таблица (R² по целям)\n")
    report.append(pivot.round(4).to_markdown())
    report.append("")

    report.append("## Средний R² / RMSE / MAE по целям\n")
    agg = df.groupby("model").agg(mean_r2=("r2", "mean"), mean_rmse=("rmse", "mean"),
                                  mean_mae=("mae", "mean")).sort_values("mean_r2", ascending=False)
    report.append(agg.round(4).to_markdown())
    report.append("")

    report.append("## Рейтинг по средней ранговой позиции (меньше — лучше)\n")
    report.append(rank_by_target.mean(axis=1).sort_values().round(2).to_markdown())
    report.append("")

    report.append("## Лучшие модели по каждой цели\n")
    for target in target_order:
        sub = df[df.target == target].sort_values("r2", ascending=False)
        top = sub.iloc[0]
        unit = TARGET_UNITS.get(target, "")
        report.append(f"- **{target}**: `{top.model}` — R²={top.r2:.4f}, "
                      f"RMSE={top.rmse:.4f} {unit}, MAE={top.mae:.4f} {unit} "
                      f"({quality_label(top.r2)})")
    report.append("")

    report.append("## Итоговый победитель\n")
    report.append(f"**Лучший метод по совокупности критериев** (средний ранг): `{best_model_name}`; "
                  f"лучший по среднему R²: `{best_overall}`.\n")

    report.append("## Ограничения и перспективы методов\n")
    for name in registry:
        sub = df[df.model == name]
        mr2 = sub["r2"].mean() if len(sub) else float("nan")
        report.append(f"### {name} (средний R² = {mr2:.4f})")
        report.append(f"- ⛔ Ограничения: {LIMITATIONS.get(name, '—')}")
        report.append(f"- 🚀 Перспективы: {PROSPECTS.get(name, '—')}\n")

    report.append("## Практические рекомендации\n")
    report.append("1. Для продактив-предсказания использовать модель-победителя, "
                  "но проверять её на временном/технологическом holdout.")
    report.append("2. GaussianProc держать как инструмент оценки неопределённости "
                  "(интервалы ±σ) для планирования новых лабораторных испытаний.")
    report.append("3. ElasticNet/RF importance — для сокращения числа испытаний "
                  "(исключение незначимых фракций щебня).")
    report.append("4. При росте базы >1000 образцов перегрузить сравнение: "
                  "ожидается выход HistGB/GBM в лидеры.")
    report.append("5. Стекинг (Ridge meta-learner поверх RF+GBM+GP) — следующий шаг "
                  "для выигрыша 0.02–0.05 R² без сбора новых данных.")

    md_path = outdir / "comparison_report.md"
    md_path.write_text("\n".join(report), encoding="utf-8")

    # --- Финальная модель-победитель, обученная на всех данных ---
    print("\n🎓 Training FINAL winner model on ALL data...")
    pipe, grid = registry[best_model_name]
    final_rows = []
    final_export = {"model_type": best_model_name, "feature_order": feature_order,
                    "target_order": target_order, "per_target": {}}
    for j, target in enumerate(target_order):
        y_col = y.iloc[:, j].values.astype(float)
        mask = ~np.isnan(y_col)
        gs = GridSearchCV(clone(pipe), grid, cv=args.splits, scoring="r2", n_jobs=1)
        gs.fit(X[mask], y_col[mask])
        final_export["per_target"][target] = {
            "best_params": {k: str(v) for k, v in gs.best_params_.items()},
            "cv_r2": float(gs.best_score_),
        }
        print(f"   {target}: inner-CV R²={gs.best_score_:.4f}, params={gs.best_params_}")

    json_path = outdir / "best_model_spec.json"
    json.dump(final_export, open(json_path, "w"), indent=2, ensure_ascii=False)

    print("\n" + "=" * 80)
    print(f"🏆 Winner (avg rank): {best_model_name} | by avg R²: {best_overall}")
    print(f"📄 Results CSV:   {csv_path}")
    print(f"📝 Report:        {md_path}")
    print(f"💾 Best model spec: {json_path}")
    print("=" * 80)

    # --- Графики для статьи (R²-тепловые карты, pred-vs-actual, остатки и т.д.) ---
    if args.make_figures:
        try:
            import plot_comparison
            plot_comparison.main([
                "--indir", str(outdir),
                "--data", args.input,
            ])
        except SystemExit:
            pass
        except Exception as e:
            print(f"⚠️  Генерация графиков не удалась: {e}")
            print("   Запустите вручную: python python/plot_comparison.py")

    return 0


if __name__ == "__main__":
    sys.exit(main())
