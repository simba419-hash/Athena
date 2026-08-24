import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from ..utils import TEXT_DTYPES, to_jsonable


def describe_numeric(df: pd.DataFrame) -> dict:
    desc = df.select_dtypes(include=np.number).describe().T
    return {
        str(col): {
            "mean": to_jsonable(row["mean"]),
            "std": to_jsonable(row["std"]),
            "min": to_jsonable(row["min"]),
            "25%": to_jsonable(row["25%"]),
            "median": to_jsonable(row["50%"]),
            "75%": to_jsonable(row["75%"]),
            "max": to_jsonable(row["max"]),
        }
        for col, row in desc.iterrows()
    }


def top_correlations(df: pd.DataFrame, top_n: int = 8) -> list:
    numeric = df.select_dtypes(include=np.number)
    if numeric.shape[1] < 2:
        return []
    corr = numeric.corr(method="pearson")
    pairs = []
    cols = corr.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr.iloc[i, j]
            if not np.isnan(r):
                pairs.append(
                    {
                        "a": str(cols[i]),
                        "b": str(cols[j]),
                        "r": to_jsonable(r),
                        "abs_r": abs(float(r)),
                    }
                )
    pairs.sort(key=lambda p: p["abs_r"], reverse=True)
    return [
        {"a": p["a"], "b": p["b"], "r": p["r"], "strength": _strength(p["abs_r"])}
        for p in pairs[:top_n]
    ]


def _strength(abs_r: float) -> str:
    if abs_r >= 0.7:
        return "strong"
    if abs_r >= 0.4:
        return "moderate"
    if abs_r >= 0.2:
        return "weak"
    return "negligible"


def regression(df: pd.DataFrame, target: str, predictors: list | None = None) -> dict:
    data = df.select_dtypes(include=np.number)
    if target not in data.columns:
        raise ValueError(f"target '{target}' is not a numeric column")
    data = data.dropna()
    if predictors is None:
        predictors = [c for c in data.columns if c != target]
    predictors = [p for p in predictors if p in data.columns and p != target][:6]
    if not predictors:
        raise ValueError("no usable predictor columns for regression")
    y = data[target]
    X = sm.add_constant(data[predictors])
    model = sm.OLS(y, X).fit()
    terms = {}
    for name in model.params.index:
        label = "intercept" if name == "const" else str(name)
        terms[label] = {
            "coef": to_jsonable(model.params[name]),
            "p_value": to_jsonable(model.pvalues[name]),
            "significant": bool(model.pvalues[name] < 0.05),
        }
    return {
        "target": str(target),
        "predictors": [str(p) for p in predictors],
        "n": int(len(data)),
        "r_squared": to_jsonable(model.rsquared),
        "adj_r_squared": to_jsonable(model.rsquared_adj),
        "f_stat": to_jsonable(model.fvalue),
        "f_p_value": to_jsonable(model.f_pvalue),
        "terms": terms,
        "summary_text": str(model.summary()).splitlines()[0:2],
    }


def anova(df: pd.DataFrame, group_col: str, value_col: str) -> dict:
    grouped = [
        (name, g[value_col].dropna())
        for name, g in df.groupby(group_col)
        if len(g[value_col].dropna()) > 1
    ]
    if len(grouped) < 2:
        raise ValueError(f"group column '{group_col}' needs at least 2 viable groups")
    groups = [g for _, g in grouped]
    f_stat, p_value = stats.f_oneway(*groups)
    all_values = np.concatenate([g.values for g in groups])
    grand_mean = all_values.mean()
    ss_total = ((all_values - grand_mean) ** 2).sum()
    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
    eta_sq = float(ss_between / ss_total) if ss_total else 0.0
    group_means = {str(name): to_jsonable(g.mean()) for name, g in grouped}
    return {
        "group_column": str(group_col),
        "value_column": str(value_col),
        "groups_compared": len(groups),
        "f_statistic": to_jsonable(f_stat),
        "p_value": to_jsonable(p_value),
        "significant": bool(p_value < 0.05),
        "eta_squared": round(eta_sq, 4),
        "effect_size_label": _eta_label(eta_sq),
        "group_means": group_means,
    }


def _eta_label(eta_sq: float) -> str:
    if eta_sq >= 0.14:
        return "large effect"
    if eta_sq >= 0.06:
        return "medium effect"
    if eta_sq >= 0.01:
        return "small effect"
    return "negligible effect"


def cluster(df: pd.DataFrame, k: int = 3, feature_cols: list | None = None) -> dict:
    data = df[feature_cols].select_dtypes(include=np.number).dropna() if feature_cols \
        else df.select_dtypes(include=np.number).dropna()
    if data.shape[1] < 2 or len(data) < 20:
        raise ValueError("clustering needs ≥20 rows and ≥2 numeric features")
    max_k = min(k, len(data) // 10)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(data)
    km = KMeans(n_clusters=max_k, n_init=10, random_state=42).fit(scaled)
    labels = pd.Series(km.labels_, index=data.index)
    profiles = {}
    original = df.loc[data.index]
    for cid in sorted(labels.unique()):
        mask = labels == cid
        profile = original[mask][data.columns].mean(numeric_only=True)
        profiles[int(cid)] = {
            "size_pct": round(float(mask.mean() * 100), 1),
            "means": {str(c): to_jsonable(v) for c, v in profile.items()},
        }
    return {
        "k": int(max_k),
        "features_used": [str(c) for c in data.columns],
        "silhouette_score": to_jsonable(silhouette_score(scaled, labels)),
        "cluster_profiles": profiles,
    }


def run(df: pd.DataFrame, options: dict | None = None) -> dict:
    options = options or {}
    result = {"descriptives": describe_numeric(df)}
    result["correlations_top"] = top_correlations(df)

    target = options.get("target")
    numeric_cols = list(df.select_dtypes(include=np.number).columns)
    if target is None and len(numeric_cols) >= 3:
        target = numeric_cols[-1]
    if target:
        try:
            result["regression"] = regression(df, target, options.get("predictors"))
        except Exception as exc:
            result["regression_error"] = str(exc)

    group_col = options.get("group_col")
    if not group_col:
        candidates = [
            c
            for c in df.select_dtypes(include=TEXT_DTYPES).columns
            if 2 <= df[c].nunique() <= 6
        ]
        group_col = candidates[0] if candidates else None
    value_col = options.get("value_col") or (
        numeric_cols[-2] if len(numeric_cols) >= 2 else None
    )
    if group_col and value_col and value_col != target:
        try:
            result["anova"] = anova(df, group_col, value_col)
        except Exception as exc:
            result["anova_error"] = str(exc)

    try:
        result["clusters"] = cluster(df, k=int(options.get("k", 3)))
    except Exception as exc:
        result["clusters_error"] = str(exc)

    return result
