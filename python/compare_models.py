#!/usr/bin/env python3
"""
compare_models.py — сравнительный эксперимент методов машинного обучения.

Схема валидации: честная групповая CV (GroupKFold по рецептурам) — повторные
испытания одной рецептуры не попадают одновременно в train и test. Вся
предобработка и подбор гиперпараметров — строго внутри обучающих фолдов.
Флаг --no-groups переключает на стратифицированную схему (контрольная оценка
смещения от повторов). Флаг --drop-full-duplicates удаляет полностью
идентичные строки (вероятный двойной ввод) с отчетом о числе удаленных.
Флаг --remove-outliers включает IQR-фильтр (1.5×IQR) по целевой переменной,
применяемый СТРОГО внутри обучающих фолдов.

Участники (15 конфигураций): Ridge, PLS, PLS-VIP (VIP-guided feature selection),
ElasticNet, DecisionTree, RandomForest, ExtraTrees, GBM, HistGB,
SVR (RBF), SVR (RBF, log-цель), KNN, MLP, MLP (стандартизованная цель),
GaussianProcess.
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.base import clone, BaseEstimator, RegressorMixin
from sklearn.cross_decomposition import PLSRegression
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
BASELINE = "Linear_Ridge"


# ---------------------------------------------------------------------------
# Спец-обёртки: outlier removal и PLS-VIP
# ---------------------------------------------------------------------------

class OutlierRemovingRegressor(BaseEstimator, RegressorMixin):
    """Удаляет выбросы по IQR-правилу по y СТРОГО в момент fit (только train-фолд).

    Никакой утечки: выбросы определяются по обучающей подвыборке и не влияют
    на тестовые наблюдения. Порог по умолчанию — 1.5*IQR (классика Тьюки).
    """

    def __init__(self, estimator=None, iqr_mult=1.5):
        self.estimator = estimator
        self.iqr_mult = iqr_mult

    def fit(self, X, y):
        y_arr = np.asarray(y).ravel()
        q1, q3 = np.percentile(y_arr, [25, 75])
        iqr = q3 - q1
        lo = q1 - self.iqr_mult * iqr
        hi = q3 + self.iqr_mult * iqr
        mask = (y_arr >= lo) & (y_arr <= hi)

        idx = np.where(mask)[0]
        if hasattr(X, "iloc"):
            X_clean = X.iloc[idx]
        else:
            X_clean = X[idx]
        y_clean = y_arr[idx]

        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X_clean, y_clean)
        self.n_outliers_ = int((~mask).sum())
        self.n_train_used_ = int(mask.sum())
        return self

    def predict(self, X):
        return self.estimator_.predict(X)


class PLSVIPRegressor(BaseEstimator, RegressorMixin):
    """PLS с отбором признаков на основе VIP-скоринга (VIP > threshold).

    Вся логика — внутри fit: сначала preliminary PLS на всех признаках,
    затем отбор, затем финальный PLS на подмножестве. Применяется внутри
    обучающего фолда — то есть никакой утечки отбор признаков не даёт.
    """

    def __init__(self, n_components=5, prelim_components=5,
                 vip_threshold=0.8, scale=False):
        self.n_components = n_components
        self.prelim_components = prelim_components
        self.vip_threshold = vip_threshold
        self.scale = scale

    @staticmethod
    def _calc_vip(pls):
        t = pls.x_scores_
        w = pls.x_weights_
        q = pls.y_loadings_
        p, h = w.shape
        vips = np.zeros(p)

        # s_j = (t_j^T t_j) * (q_j^T q_j) — вклад j-й компоненты
        s = np.diag(t.T @ t @ q.T @ q).astype(float).ravel()  # shape (h,)
        total_s = float(np.sum(s))
        if total_s <= 0:
            return np.ones(p)

        w_norm = np.linalg.norm(w, axis=0)                    # shape (h,)
        w_norm = np.where(w_norm < 1e-12, 1e-12, w_norm)

        for i in range(p):
            weight = (w[i, :] / w_norm) ** 2                  # shape (h,)
            vips[i] = float(np.sqrt(p * float(s @ weight) / total_s))
        return vips

    def fit(self, X, y):
        X_arr = X.values if hasattr(X, "values") else np.asarray(X)
        y_arr = np.asarray(y).ravel()
        n_samples, n_features = X_arr.shape

        n_prelim = max(1, min(self.prelim_components, n_features, n_samples - 1))
        pls_prelim = PLSRegression(n_components=n_prelim, scale=self.scale)
        pls_prelim.fit(X_arr, y_arr)
        vips = self._calc_vip(pls_prelim)

        mask = vips > self.vip_threshold
        if int(mask.sum()) < 3:
            # Fallback: не даём модели остаться без признаков
            k = min(max(3, n_features // 2), n_features)
            top = np.argsort(vips)[::-1][:k]
            mask = np.zeros_like(vips, dtype=bool)
            mask[top] = True

        self.selected_mask_ = mask
        X_sel = X_arr[:, mask]

        n_comp = max(1, min(self.n_components, X_sel.shape[1], X_sel.shape[0] - 1))
        self.pls_ = PLSRegression(n_components=n_comp, scale=self.scale)
        self.pls_.fit(X_sel, y_arr)
        self.n_components_ = n_comp
        self.n_selected_ = int(mask.sum())
        return self

    def predict(self, X):
        X_arr = X.values if hasattr(X, "values") else np.asarray(X)
        return self.pls_.predict(X_arr[:, self.selected_mask_]).ravel()


# ---------------------------------------------------------------------------
# Предобработка и трансформации цели
# ---------------------------------------------------------------------------

def make_pre_pipeline(estimator):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
        ("model", estimator),
    ])


class LogTransformer:
    @staticmethod
    def __call__(y):
        return np.log1p(y - y.min() + 1e-9) if np.nanmin(y) < 0 else np.log1p(y)

    @staticmethod
    def inverse(y):
        return np.expm1(y)


class StandardYTransformer:
    """Стандартизация цели по обучающему фолду: (y-mean)/std, обратное при прогнозе."""

    def __call__(self, y):
        self.mean_ = float(np.nanmean(y))
        self.std_ = float(np.nanstd(y))
        if self.std_ < 1e-12:
            self.std_ = 1.0
        return (y - self.mean_) / self.std_

    def inverse(self, y):
        return np.asarray(y) * self.std_ + self.mean_


def _make_ty_pipeline(estimator, transformer=None):
    pipe = make_pre_pipeline(estimator)
    pipe.target_transformer = transformer or LogTransformer()
    return pipe


# ---------------------------------------------------------------------------
# Реестр моделей
# ---------------------------------------------------------------------------

def build_registry(quick: bool = False, remove_outliers: bool = False):
    reg = {}

    reg["Linear_Ridge"] = (
        make_pre_pipeline(Ridge(random_state=RANDOM_STATE)),
        {"model__alpha": [0.1, 1.0, 10.0, 100.0]},
    )
    reg["PLS"] = (
        make_pre_pipeline(PLSRegression()),
        {"model__n_components": [3, 5, 7, 10]},
    )
    # NEW: PLS с VIP-guided feature selection
    reg["PLS_VIP"] = (
        make_pre_pipeline(PLSVIPRegressor(vip_threshold=0.8, prelim_components=5)),
        {
            "model__n_components": [3, 5, 7],
            "model__vip_threshold": [0.8],
        },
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
    reg["SVR_rbf_logy"] = (
        _make_ty_pipeline(SVR()),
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
    reg["MLP_normy"] = (
        _make_ty_pipeline(MLPRegressor(random_state=RANDOM_STATE, max_iter=2000),
                          transformer=StandardYTransformer()),
        {"model__hidden_layer_sizes": [(64, 32), (128, 64)],
         "model__alpha": [1e-3, 1e-2], "model__learning_rate_init": [1e-3]},
    )
    reg["GaussianProc"] = (
        make_pre_pipeline(GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1),
            normalize_y=True, alpha=1e-6, random_state=RANDOM_STATE,
        )),
        {},
    )

    # Опциональная обёртка OutlierRemovingRegressor поверх всех пайплайнов
    if remove_outliers:
        wrapped = {}
        for name, (pipe, grid) in reg.items():
            new_grid = {f"estimator__{k}": v for k, v in grid.items()}
            wrapper = OutlierRemovingRegressor(estimator=pipe, iqr_mult=1.5)
            tf = getattr(pipe, "target_transformer", None)
            if tf is not None:
                # пробрасываем трансформер цели на внешний уровень, чтобы
                # honest_cv_predict нашёл его через getattr
                wrapper.target_transformer = tf
            wrapped[name] = (wrapper, new_grid)
        reg = wrapped

    return reg


LIMITATIONS = {
    "Linear_Ridge": "Не улавливает нелинейность; чувствителен к выбросам и мультиколлинеарности.",
    "PLS": "Компоненты — абстрактные направления, физическая интерпретация весов затруднена; нелинейность не описывается.",
    "PLS_VIP": "Отбор признаков может быть неустойчив при малой выборке; VIP-порог — внешний гиперпараметр.",
    "ElasticNet": "L1-часть нестабильно выбирает признаки при сильной корреляции сит.",
    "DecisionTree": "Кусочно-постоянные прогнозы, склонность к переобучению, нет экстраполяции.",
    "RandomForest": "Не экстраполирует за диапазон обучающих данных.",
    "ExtraTrees": "Как RF — ограничен диапазоном обучающих данных.",
    "GBM": "Чувствителен к гиперпараметрам и шуму на малых выборках.",
    "HistGB": "Оптимизирован под большие данные; на малых выборках требует регуляризации.",
    "SVR_rbf": "Квадратичная сложность; чувствителен к C/epsilon; слабая интерпретируемость.",
    "SVR_rbf_logy": "Как SVR_rbf; эффект логарифмирования зависит от показателя.",
    "KNN": "Проклятие размерности; обобщение только внутри локальных кластеров обучающих данных.",
    "MLP": "Нестабилен на малых выборках; черный ящик.",
    "MLP_normy": "Как MLP; стандартизация цели снимает лишь масштабный артефакт.",
    "GaussianProc": "Кубическая сложность; требует спецификации ядра; чувствителен к пространству признаков.",
}

PROSPECTS = {
    "Linear_Ridge": "Интерпретируемая базовая линия; компонент стекинга.",
    "PLS": "Преемственность с разработанной ранее моделью (VIP-скоринг); устойчив к мультиколлинеарности.",
    "PLS_VIP": "Разреживание признаков с сохранением PLS-интерпретируемости; хорошо для деплоя.",
    "ElasticNet": "Разреженный отбор признаков перед сложными моделями.",
    "DecisionTree": "Прозрачные пороговые правила для технолога.",
    "RandomForest": "Анализ важности признаков; простой деплой.",
    "ExtraTrees": "Оценка важности коррелированных гранулометрических признаков; устойчивость к умеренному шуму.",
    "GBM": "Перспектива при росте базы данных (тонкая настройка + ранний останов).",
    "HistGB": "Основной кандидат при тысячах образцов: скорость, нативные NaN, категориальные признаки.",
    "SVR_rbf": "Малые чистые выборки; квантильный вариант для неопределенности.",
    "SVR_rbf_logy": "Диагностическая конфигурация эффекта масштаба цели.",
    "KNN": "Поиск рецептурных аналогов, а не основной предиктор.",
    "MLP": "Гибриды physics-informed при большой базе.",
    "MLP_normy": "Диагностика: отделяет артефакт масштаба цели от ограничений класса.",
    "GaussianProc": "Интервалы неопределенности для планирования испытаний и активного пополнения данных.",
}


# ---------------------------------------------------------------------------
# Группы, аудит дубликатов, честная CV
# ---------------------------------------------------------------------------

def recipe_groups(X: pd.DataFrame) -> np.ndarray:
    """Идентичные рецептуры (совпадение всех признаков) -> один идентификатор группы."""
    keys = X.round(6).astype(str).agg("|".join, axis=1)
    return pd.factorize(keys)[0]


def audit_duplicates(X: pd.DataFrame, y: pd.DataFrame):
    groups = recipe_groups(X)
    counts = pd.Series(groups).value_counts()
    full_dup_mask = pd.concat([X, y], axis=1).duplicated(keep="first")
    info = {
        "n_samples": int(len(X)),
        "n_recipes": int(len(counts)),
        "n_repeated": int((counts > 1).sum()),
        "max_repeats": int(counts.max()),
        "n_full_duplicates": int(full_dup_mask.sum()),
    }
    return groups, full_dup_mask, info


def stratified_bins(y_col: np.ndarray, n_splits: int) -> np.ndarray:
    valid = ~np.isnan(y_col)
    bins = np.zeros(len(y_col), dtype=int)
    try:
        bins[valid] = pd.qcut(y_col[valid], q=min(n_splits * 2, 8),
                              labels=False, duplicates="drop").astype(int)
    except Exception:
        pass
    return bins


def honest_cv_predict(pipeline, grid, X, y_col, groups=None, n_splits=5):
    """OOF-прогнозы: подбор гиперпараметров и обучение — строго внутри обучающих фолдов.
    При заданных groups — GroupKFold снаружи И внутри (настройка тоже групповая)."""
    tf = getattr(pipeline, "target_transformer", None)
    g_arr = np.asarray(groups) if groups is not None else None

    if g_arr is not None and len(np.unique(g_arr)) >= n_splits:
        splitter = list(GroupKFold(n_splits=n_splits).split(X, y_col, g_arr))
    else:
        if g_arr is not None:
            print("      ⚠️ групп меньше, чем фолдов — стратифицированная схема")
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
        splitter = list(skf.split(X, stratified_bins(y_col, n_splits)))

    oof = np.full(len(y_col), np.nan)
    best_params_list = []
    for tr_idx, te_idx in splitter:
        valid_tr = tr_idx[~np.isnan(y_col[tr_idx])]
        y_fit = y_col[valid_tr]
        if tf is not None:
            y_fit = tf(y_fit)
        if g_arr is not None:
            inner_cv = list(GroupKFold(3).split(X.iloc[valid_tr], y_fit, g_arr[valid_tr]))
        else:
            inner_cv = 3
        gs = GridSearchCV(clone(pipeline), grid, cv=inner_cv, scoring="r2", n_jobs=1)
        gs.fit(X.iloc[valid_tr], y_fit)
        best_params_list.append(gs.best_params_)
        pred = gs.best_estimator_.predict(X.iloc[te_idx])
        if tf is not None:
            pred = tf.inverse(pred)
        oof[te_idx] = pred
    return oof, best_params_list


# ---------------------------------------------------------------------------
# Метрики и статистическая значимость
# ---------------------------------------------------------------------------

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


def holm_adjust(pvals):
    """Пошаговая поправка Холма (множественные сравнения)."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.zeros(m)
    prev = 0.0
    for k, i in enumerate(order):
        prev = max(prev, (m - k) * p[i])
        adj[i] = min(1.0, prev)
    adj[np.isnan(p)] = np.nan
    return adj


def paired_significance(oof_frames, baseline, candidate, target_order):
    """Парный односторонний критерий Уилкоксона по абсолютным OOF-ошибкам:
    H1 — ошибки базовой модели больше (кандидат значимо точнее)."""
    rows = []
    if baseline not in oof_frames or candidate not in oof_frames:
        return rows

    B, C = oof_frames[baseline], oof_frames[candidate]

    for t in target_order:
        ac, ab = f"actual_{t}", f"oof_{t}"
        if ac not in B or ab not in B or ac not in C or ab not in C:
            continue

        act = B[ac]
        err_b = np.abs(act - B[ab])
        err_c = np.abs(act - C[ab])

        m = ~(np.isnan(err_b) | np.isnan(err_c))
        d = err_b[m] - err_c[m]

        row = {"target": t, "n": int(m.sum()),
               "median_gain": float(np.median(d)) if len(d) else float("nan"),
               "W": float("nan"), "p": float("nan")}

        if len(d) >= 10 and not np.allclose(d, 0):
            try:
                stat, p = wilcoxon(d, alternative="greater")
                row["W"], row["p"] = float(stat), float(p)
            except ValueError:
                pass

        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Основной сценарий
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Compare ML methods with honest group CV")
    parser.add_argument("--input", default=str(PROJECT_ROOT / "export" / "training_data.csv"))
    parser.add_argument("--outdir", default=str(PROJECT_ROOT / "export" / "comparison"))
    parser.add_argument("--targets")
    parser.add_argument("--features")
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--models")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--no-groups", dest="use_groups", action="store_false", default=True,
                        help="Стратифицированная CV без группировки (контрольная схема)")
    parser.add_argument("--drop-full-duplicates", dest="drop_full_dups",
                        action="store_true", default=False,
                        help="Удалить полные дубликаты (признаки+цели) — вероятный двойной ввод")
    parser.add_argument("--remove-outliers", dest="remove_outliers",
                        action="store_true", default=False,
                        help="IQR-фильтр выбросов по y внутри обучающих фолдов (1.5*IQR)")
    parser.add_argument("--no-save-oof", dest="save_oof", action="store_false", default=True)
    parser.add_argument("--no-figures", dest="make_figures", action="store_false", default=True)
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
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)

    groups, full_dup_mask, info = audit_duplicates(X, y)
    print(f"\n   Аудит данных: {info['n_samples']} наблюдений, "
          f"{info['n_recipes']} уникальных рецептур; "
          f"рецептур с повторными испытаниями {info['n_repeated']} "
          f"(макс. {info['max_repeats']} повторов); "
          f"полных дубликатов {info['n_full_duplicates']}")
    if args.drop_full_dups and info["n_full_duplicates"] > 0:
        keep = ~full_dup_mask
        X, y = X[keep].reset_index(drop=True), y[keep].reset_index(drop=True)
        groups, _, info = audit_duplicates(X, y)
        print(f"   ⚠️ Удалено полных дубликатов: {int((~keep).sum())} "
              f"(осталось {info['n_samples']})")

    registry = build_registry(quick=args.quick, remove_outliers=args.remove_outliers)
    if args.models:
        wanted = args.models.split(",")
        registry = {k: v for k, v in registry.items() if k in wanted}

    scheme = (f"GroupKFold({args.splits}) по рецептурам" if args.use_groups
              else f"StratifiedKFold({args.splits})")
    if args.remove_outliers:
        scheme += "; IQR-фильтр (1.5×IQR) внутри обучающих фолдов"
    print(f"\n🔬 Comparing {len(registry)} methods on {len(X)} samples "
          f"({info['n_recipes']} рецептур), {len(feature_order)} features, "
          f"{len(target_order)} targets")
    print(f"   Валидация: {scheme}; импутация/масштабирование/подбор — внутри фолдов\n")

    rows = []
    oof_frames = {}
    for name, (pipe, _grid) in registry.items():
        t0 = time.time()
        try:
            for j, target in enumerate(target_order):
                y_col = y.iloc[:, j].values.astype(float)
                oof, _ = honest_cv_predict(pipe, _grid, X, y_col,
                                           groups=groups if args.use_groups else None,
                                           n_splits=args.splits)
                m = compute_metrics(y_col, oof)
                if m is None:
                    continue
                rows.append({"model": name, "target": target, **m})
                store = oof_frames.setdefault(name, {})
                store[f"actual_{target}"] = y_col
                store[f"oof_{target}"] = oof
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

    pivot = df.pivot(index="model", columns="target", values="r2")
    rank_by_target = pivot.rank(axis=0, ascending=False)
    rating = rank_by_target.mean(axis=1).sort_values()
    overall_r2 = df.groupby("model")["r2"].mean().sort_values(ascending=False)

    best_model_name = rating.index[0]
    best_overall = overall_r2.index[0]

    report = []
    report.append("# Сравнение методов машинного обучения\n")
    report.append(f"- Данные: `{args.input}` — {info['n_samples']} наблюдений, "
                  f"{info['n_recipes']} уникальных рецептур "
                  f"(повторные испытания у {info['n_repeated']}, "
                  f"макс. {info['max_repeats']} повторов)")
    report.append(f"- Валидация: {scheme}; вся предобработка и подбор "
                  "гиперпараметров — внутри обучающих фолдов")
    report.append(f"- Целевые переменные: {', '.join(target_order)}\n")

    report.append("## Сводная таблица (R² по целям)\n")
    report.append(pivot.round(4).to_markdown())
    report.append("")

    report.append("## Средний R² по целям\n")
    agg = df.groupby("model").agg(mean_r2=("r2", "mean")).sort_values(
        "mean_r2", ascending=False)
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
    report.append(f"**Лучший метод по совокупности критериев** (средний ранг): "
                  f"`{best_model_name}`; лучший по среднему R²: `{best_overall}`.\n")

    sig_rows = paired_significance(oof_frames, BASELINE, best_model_name, target_order)
    if sig_rows:
        df_sig = pd.DataFrame(sig_rows)
        df_sig["p_holm"] = holm_adjust(df_sig["p"].values)
        df_sig["sig_0.05"] = df_sig["p_holm"] < 0.05
        report.append("## Статистическая значимость (Уилкоксон, поправка Холма)\n")
        report.append(f"Парный односторонний критерий по абсолютным OOF-ошибкам: "
                      f"`{best_model_name}` против `{BASELINE}`; "
                      f"поправка Холма на {len(df_sig)} сравнения. "
                      f"median_gain — медианное снижение абсолютной ошибки "
                      f"(в единицах показателя).\n")
        report.append(df_sig.round(5).to_markdown(index=False))
        report.append("")

    report.append("## Ограничения и перспективы методов\n")
    for name in registry:
        sub = df[df.model == name]
        mr2 = sub["r2"].mean() if len(sub) else float("nan")
        report.append(f"### {name} (средний R² = {mr2:.4f})")
        report.append(f"- ⛔ Ограничения: {LIMITATIONS.get(name, '—')}")
        report.append(f"- 🚀 Перспективы: {PROSPECTS.get(name, '—')}\n")

    report.append("## Практические рекомендации\n")
    report.append("1. Для прогнозирования — модель-победитель (групповая CV); "
                  "дополнительно проверить на временном/технологическом holdout.")
    report.append("2. GaussianProc — инструмент неопределенности (±σ) для планирования "
                  "новых лабораторных испытаний.")
    report.append("3. PLS_VIP — компактная интерпретируемая модель с отобранными "
                  "по VIP признаками; удобна для деплоя на ограниченный вход.")
    report.append("4. Важность признаков — отдельным скриптом analyze_features.py "
                  "(permutation importance на контрольных фолдах).")
    report.append("5. При росте базы >1000 образцов повторить сравнение: ожидается "
                  "выход HistGB/GBM в лидеры.")
    report.append("6. Следующий шаг — стекинг (линейный мета-обучатель поверх "
                  "лучших ансамблей и GP).")

    md_path = outdir / "comparison_report.md"
    md_path.write_text("\n".join(report), encoding="utf-8")

    print("\n🎓 Training FINAL winner model on ALL data...")
    pipe, grid = registry[best_model_name]
    final_export = {"model_type": best_model_name, "feature_order": feature_order,
                    "target_order": target_order, "per_target": {},
                    "cv_scheme": scheme, "n_recipes": info["n_recipes"],
                    "remove_outliers": bool(args.remove_outliers)}
    g_arr = np.asarray(groups) if args.use_groups else None
    for j, target in enumerate(target_order):
        y_col = y.iloc[:, j].values.astype(float)
        idx = np.where(~np.isnan(y_col))[0]
        if g_arr is not None and len(np.unique(g_arr[idx])) >= args.splits:
            cv_final = list(GroupKFold(args.splits).split(
                X.iloc[idx], y_col[idx], g_arr[idx]))
        else:
            cv_final = args.splits
        gs = GridSearchCV(clone(pipe), grid, cv=cv_final, scoring="r2", n_jobs=1)
        gs.fit(X.iloc[idx], y_col[idx])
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

    if args.make_figures:
        try:
            import plot_comparison
            plot_comparison.main(["--indir", str(outdir), "--data", args.input])
        except SystemExit:
            pass
        except Exception as e:
            print(f"⚠️  Генерация графиков не удалась: {e}")

    return 0


if __name__ == "__main__":
    sys.exit(main())