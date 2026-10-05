#!/usr/bin/env python3
"""
train_best_model.py — Обучение ИТОГОВОЙ модели по результатам сравнительного эксперимента.

Использует рейтинг из export/comparison/comparison_results.csv (см. compare_models.py)
и обучает победителя на всех данных. Дополнительно строит Stacking-ансамбль
(Ridge meta-learner поверх лучших базовых моделей) и сравнивает его с победителем
на честном CV — если стэк лучше, он и становится финальной моделью.

Выход:
  - export/model_best.json          — спецификация финальной модели (для Go-инференса при наличии экспортера)
  - export/best_model_report.md     — краткий отчёт: какая модель выбрана, метрики, гиперпараметры

Запуск:
    python python/train_best_model.py
    python python/train_best_model.py --model ExtraTrees   # форсировать конкретную модель
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold, cross_val_predict, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import StackingRegressor

SCRIPT_DIR = Path(__file__).parent.absolute()
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from utils.data_loader import load_training_data_raw, TARGET_UNITS  # noqa: E402
from compare_models import build_registry, register_grids, honest_cv_predict, \
    compute_metrics, stratified_kfold_for  # noqa: E402

warnings.filterwarnings("ignore")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(PROJECT_ROOT / "export" / "training_data.csv"))
    parser.add_argument("--results", default=str(PROJECT_ROOT / "export" / "comparison" / "comparison_results.csv"))
    parser.add_argument("--output", default=str(PROJECT_ROOT / "export" / "model_best.json"))
    parser.add_argument("--report", default=str(PROJECT_ROOT / "export" / "best_model_report.md"))
    parser.add_argument("--model", help="Force a specific model name from the registry")
    parser.add_argument("--splits", type=int, default=5)
    args = parser.parse_args()

    results_path = Path(args.results)
    if not results_path.exists():
        print(f"❌ {results_path} not found. Run compare_models.py first.")
        return 1

    df = pd.read_csv(results_path)

    # --- Выбор победителя ---
    pivot = df.pivot(index="model", columns="target", values="r2")
    avg_rank = pivot.rank(axis=0, ascending=False).mean(axis=1).sort_values()
    winner = args.model or avg_rank.index[0]

    feature_order = None
    target_order = list(df["target"].unique())
    X, y, feature_order, target_order = load_training_data_raw(args.input, None, target_order)
    if feature_order != sorted(feature_order):
        feature_order = sorted(feature_order)
        X = X[feature_order]

    registry = build_registry()
    register_grids(registry)
    if winner not in registry:
        print(f"❌ Model '{winner}' not in registry. Available: {list(registry)}")
        return 1

    pipe, grid = registry[winner]

    print(f"\n🏆 Selected model: {winner}")
    print(f"   Avg rank across targets: {avg_rank[winner]:.2f}\n")

    per_target = {}
    rows_report = []
    for j, target in enumerate(target_order):
        y_col = y.iloc[:, j].values.astype(float)

        # честная OOF-оценка победителя
        oof, _ = honest_cv_predict(pipe, X, y_col, n_splits=args.splits)
        m_win = compute_metrics(y_col, oof)

        # Stacking: топ-3 модели по R² на этой цели + Ridge meta
        sub = df[df.target == target].sort_values("r2", ascending=False)
        base_names = [nm for nm in sub["model"].tolist() if nm in registry][:3]
        base_estimators = [(nm, clone(registry[nm][0])) for nm in base_names]
        stacking = StackingRegressor(estimators=base_estimators,
                                     final_estimator=Ridge(alpha=1.0), cv=3, n_jobs=1)
        skf, bins = stratified_kfold_for(y_col, args.splits)
        oof_stack = np.full(len(y_col), np.nan)
        valid_tr_all = ~np.isnan(y_col)
        for tr_idx, te_idx in skf.split(X, bins):
            tr_valid = tr_idx[valid_tr_all[tr_idx]]
            stacking.fit(X.iloc[tr_valid], y_col[tr_valid])
            oof_stack[te_idx] = stacking.predict(X.iloc[te_idx])
        m_stack = compute_metrics(y_col, oof_stack)

        use_stack = m_stack is not None and m_stack["r2"] > m_win["r2"] + 0.01
        chosen = "Stacking(" + "+".join(base_names) + ")" if use_stack else winner
        m = m_stack if use_stack else m_win

        unit = TARGET_UNITS.get(target, "")
        print(f"   {target:18s}: {winner} R²={m_win['r2']:.4f} | Stacking R²="
              f"{m_stack['r2'] if m_stack else float('nan'):.4f} -> chosen: {chosen} "
              f"(R²={m['r2']:.4f}, RMSE={m['rmse']:.4f}{unit})")

        # Финальное обучение выбранной конфигурации на ВСЕХ данных
        if use_stack:
            final_est = stacking
            final_spec = {"type": "stacking", "base": base_names, "meta": "Ridge"}
        else:
            gs = GridSearchCV(clone(pipe), grid, cv=args.splits, scoring="r2", n_jobs=1)
            gs.fit(X[valid_tr_all], y_col[valid_tr_all])
            final_est = gs.best_estimator_
            final_spec = {"type": winner, "best_params": {k: str(v) for k, v in gs.best_params_.items()}}

        per_target[target] = {
            "chosen_model": chosen,
            "cv_r2": m["r2"], "cv_rmse": m["rmse"], "cv_mae": m["mae"],
            "spec": final_spec,
        }
        rows_report.append((target, chosen, m))

    export = {
        "pipeline": "compare -> select best -> per-target final training",
        "global_winner_by_avg_rank": winner,
        "validation": f"honest {args.splits}-fold stratified CV (preprocessing+tuning inside folds)",
        "feature_order": feature_order,
        "target_order": target_order,
        "per_target": per_target,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(export, open(out, "w"), indent=2, ensure_ascii=False)

    # --- Отчёт ---
    rep = ["# Финальная модель предсказания свойств асфальтобетона\n",
           f"- Глобальный победитель сравнения: **{winner}**",
           f"- Валидация: честный {args.splits}-fold StratifiedCV",
           "- Для каждой цели отдельно выбран лучший вариант (победитель или Stacking)\n",
           "| Цель | Модель | CV R² | CV RMSE | CV MAE |",
           "|---|---|---|---|---|"]
    for target, chosen, m in rows_report:
        unit = TARGET_UNITS.get(target, "")
        rep.append(f"| {target} | {chosen} | {m['r2']:.4f} | {m['rmse']:.4f} {unit} | {m['mae']:.4f} {unit} |")
    rep.append("\n## Замечания")
    rep.append("- Деревянные/ансамблевые модели не экстраполируют за диапазон обучающей выборки — "
               "при выходе рецептуры за границы базы прогноз ненадёжен.")
    rep.append("- Гауссовский процесс даёт оценку неопределённости — рекомендуется для активной выборки новых составов.")
    rep.append("- Спецификация в JSON — это описание конфигурации; веса обученных объектов сохраняются "
               "отдельно через существующие экспортеры (utils/model_export.py) при деплое в Go.")
    Path(args.report).write_text("\n".join(rep), encoding="utf-8")

    print(f"\n💾 Spec:   {out}")
    print(f"📝 Report: {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
