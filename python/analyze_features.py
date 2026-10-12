#!/usr/bin/env python3
"""
analyze_features.py — важность признаков по каждому показателю (честная оценка).

1. Отдельный лес на каждую цель (ранее rf.estimators_[i] брал i-е дерево
   мультивыходного леса — важности агрегировались по всем целям).
2. Permutation importance на контрольных фолдах (KFold, 5 фолдов) — устойчив
   к коррелированности признаков; MDI приводится как вспомогательный.
3. Пропуски — медиана обучающего фолда (fillna(0) смешивал «нет компонента»
   и «пропущено значение»).

Результат: export/comparison/feature_importance.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

SCRIPT_DIR = Path(__file__).parent.absolute()
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import load_training_data_raw

TARGETS = ["max_density", "bulk_density", "water_resistance", "rut_depth_mm"]


def honest_importance(X, y_col, n_estimators=500, n_folds=5, n_repeats=8):
    mdi_folds, perm_folds = [], []
    for tr, te in KFold(n_folds, shuffle=True, random_state=42).split(X):
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(n_estimators=n_estimators,
                                            random_state=42, n_jobs=-1)),
        ])
        pipe.fit(X.iloc[tr], y_col[tr])
        mdi_folds.append(pipe.named_steps["model"].feature_importances_)
        r = permutation_importance(pipe, X.iloc[te], y_col[te], scoring="r2",
                                   n_repeats=n_repeats, random_state=42, n_jobs=-1)
        perm_folds.append(r.importances_mean)
    return (np.mean(mdi_folds, axis=0),
            np.mean(perm_folds, axis=0),
            np.std(perm_folds, axis=0))


def main():
    csv_path = PROJECT_ROOT / "export" / "training_data.csv"
    X, y, _, _ = load_training_data_raw(str(csv_path), None, TARGETS)
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    if list(X.columns) != sorted(X.columns):
        X = X[sorted(X.columns)]

    print("=" * 80)
    print("🔍 ВАЖНОСТЬ ПРИЗНАКОВ ПО КАЖДОМУ ПОКАЗАТЕЛЮ (permutation, CV)")
    print("=" * 80)

    out = []
    for target in TARGETS:
        y_col = y[target].values.astype(float)
        idx = np.where(~np.isnan(y_col))[0]
        Xs, ys = X.iloc[idx], y_col[idx]
        mdi, perm, perm_std = honest_importance(Xs, ys)
        corr = Xs.corrwith(pd.Series(ys, index=Xs.index)).abs()
        tbl = (pd.DataFrame({"perm": perm, "perm_std": perm_std, "MDI": mdi,
                             "|r|": corr.values}, index=Xs.columns)
               .sort_values("perm", ascending=False))
        print(f"\n🎯 {target} (n={len(ys)}):")
        print("-" * 72)
        pmax = max(tbl["perm"].max(), 1e-12)
        for fname, row in tbl.head(10).iterrows():
            bar = "█" * int(row["perm"] * 60 / pmax)
            print(f"   {fname:25s} | perm={row['perm']:.4f}±{row['perm_std']:.4f} | "
                  f"MDI={row['MDI']:.4f} | |r|={row['|r|']:.3f} | {bar}")
        out.append(tbl.assign(target=target).rename_axis("feature").reset_index())

    res_path = PROJECT_ROOT / "export" / "comparison" / "feature_importance.csv"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(out, ignore_index=True).to_csv(res_path, index=False)
    print(f"\n💾 Сохранено: {res_path}")


if __name__ == "__main__":
    main()