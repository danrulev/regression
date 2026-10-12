#!/usr/bin/env python3
"""plot_feature_importance.py — рисунок 6: перестановочная важность по 4 целям."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent.parent
df = pd.read_csv(ROOT / "export" / "comparison" / "feature_importance.csv")

RU = {"sieve_8000": "Сито 8 мм", "sieve_11200": "Сито 11,2 мм", "sieve_2000": "Сито 2 мм",
      "sieve_5600": "Сито 5,6 мм", "sieve_4000": "Сито 4 мм", "sieve_0125": "Сито 0,125 мм",
      "sieve_0063": "Сито 0,063 мм", "sieve_16000": "Сито 16 мм", "sieve_22400": "Сито 22,4 мм",
      "sieve_31500": "Сито 31,5 мм", "theoretical_density": "Теорет. плотность",
      "bitumen_content": "Вяжущее, %", "bitumen_content_sq": "Вяжущее²",
      "bitumen_agg_ratio": "Вяжущее/заполнитель", "dust_binder_ratio": "Порошок/вяжущее",
      "filler_content": "Порошок, %", "modifier_content": "Модификатор, %"}
TL = {"max_density": "Максимальная плотность", "bulk_density": "Средняя плотность",
      "rut_depth_mm": "Глубина колееобразования", "water_resistance": "Водостойкость"}
ORDER = ["max_density", "bulk_density", "rut_depth_mm", "water_resistance"]

fig, axes = plt.subplots(2, 2, figsize=(11, 9))
for ax, t in zip(axes.flat, ORDER):
    sub = df[df.target == t].nlargest(10, "perm").iloc[::-1]
    y = np.arange(len(sub))
    ax.barh(y, sub["perm"], xerr=sub["perm_std"], color="#1565c0",
            error_kw=dict(lw=0.9, ecolor="grey"), height=0.62)
    ax.set_yticks(y)
    ax.set_yticklabels([RU.get(f, f) for f in sub["feature"]], fontsize=9)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Снижение R² при перемешивании признака (контрольные блоки)")
    ax.set_title(TL[t], fontsize=11)
    ax.grid(axis="x", alpha=0.3)
fig.suptitle("Важность признаков по целевым показателям\n", y=1.01)
fig.tight_layout()
out = ROOT / "export" / "comparison" / "figures" / "feature_importance.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=200, bbox_inches="tight")
print(f"Сохранено: {out}")