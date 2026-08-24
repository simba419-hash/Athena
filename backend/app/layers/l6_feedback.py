import warnings

import numpy as np
import pandas as pd
from scipy import stats

from ..utils import TEXT_DTYPES, is_textlike, to_jsonable


def ab_test(successes_a: int, n_a: int, successes_b: int, n_b: int,
            labels: tuple[str, str] = ("A", "B")) -> dict:
    if min(n_a, n_b) < 30:
        raise ValueError("each group needs at least 30 observations")
    p_a, p_b = successes_a / n_a, successes_b / n_b
    pooled = (successes_a + successes_b) / (n_a + n_b)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    z = (p_b - p_a) / se if se else 0.0
    p_value = float(2 * stats.norm.sf(abs(z)))
    lift = (p_b - p_a) / p_a if p_a else 0.0
    return {
        "test": "two-proportion z-test",
        f"rate_{labels[0]}": round(float(p_a), 4),
        f"rate_{labels[1]}": round(float(p_b), 4),
        "relative_lift_pct": round(float(lift * 100), 2),
        "z_statistic": to_jsonable(z),
        "p_value": round(p_value, 6),
        "significant_at_05": bool(p_value < 0.05),
        "recommendation": (
            f"Adopt {labels[1]} — significant improvement."
            if p_value < 0.05 and p_b > p_a
            else (
                f"Keep {labels[0]} — {labels[1]} shows no significant gain."
                if p_value < 0.05
                else "Continue testing — difference not yet significant."
            )
        ),
    }


def trend_analysis(dates: pd.Series, values: pd.Series) -> dict:
    frame = pd.DataFrame({"d": pd.to_datetime(dates, errors="coerce"),
                          "v": pd.to_numeric(values, errors="coerce")}).dropna()
    if len(frame) < 6:
        raise ValueError("trend analysis needs at least 6 dated points")
    frame = frame.sort_values("d")
    x = np.arange(len(frame))
    slope, intercept, r, p, _ = stats.linregress(x, frame["v"].values)
    pct_change = (frame["v"].iloc[-1] - frame["v"].iloc[0]) / abs(frame["v"].iloc[0]) \
        if frame["v"].iloc[0] != 0 else 0.0
    rolling = frame["v"].rolling(window=4).mean()
    recent = rolling.iloc[-1]
    prior = rolling.iloc[-5] if len(rolling) >= 5 else rolling.iloc[0]
    return {
        "points_analyzed": int(len(frame)),
        "direction": "rising" if slope > 0 else ("falling" if slope < 0 else "flat"),
        "weekly_slope": to_jsonable(slope),
        "trend_r_squared": to_jsonable(r ** 2),
        "trend_p_value": to_jsonable(p),
        "pct_change_first_to_last": round(float(pct_change * 100), 2),
        "recent_4pt_avg": to_jsonable(recent),
        "prior_4pt_avg": to_jsonable(prior),
        "momentum": "accelerating" if (recent or 0) > (prior or 0) else "cooling",
        "_series": [
            {"d": d.strftime("%Y-%m-%d"), "v": to_jsonable(v)}
            for d, v in zip(frame["d"], frame["v"])
        ],
    }


def _auto_ab(df: pd.DataFrame):
    text_cols = list(df.select_dtypes(include=TEXT_DTYPES).columns)
    binary_cols = [
        c for c in df.select_dtypes(include=np.number).columns
        if df[c].dropna().isin([0, 1]).all() and df[c].nunique() == 2
    ]
    group_cols = [c for c in text_cols if df[c].nunique() == 2]

    if binary_cols and group_cols:
        return _ab_from_binary(df, binary_cols[0], group_cols[0])

    if group_cols:
        conv_col = next(
            (c for c in df.select_dtypes(include=np.number).columns
             if any(k in c.lower() for k in ("conv", "success", "sign", "purch"))),
            None,
        )
        denom_col = next(
            (c for c in df.select_dtypes(include=np.number).columns
             if any(k in c.lower() for k in ("user", "visit", "session",
                                             "visitor", "trial", "n_"))),
            None,
        )
        if conv_col and denom_col and denom_col != conv_col:
            return _ab_from_counts(df, group_cols[0], conv_col, denom_col)
    return None


def _ab_from_binary(df, outcome, group_col):
    values = df[[group_col, outcome]].dropna()
    groups = list(values[group_col].unique())
    a = values[values[group_col] == groups[0]][outcome]
    b = values[values[group_col] == groups[1]][outcome]
    result = ab_test(
        int(a.sum()), len(a), int(b.sum()), len(b),
        labels=(str(groups[0]), str(groups[1])),
    )
    result["outcome_column"] = str(outcome)
    result["group_column"] = str(group_col)
    return result


def _ab_from_counts(df, group_col, conv_col, denom_col):
    grouped = df.groupby(group_col)[[conv_col, denom_col]].sum()
    if len(grouped) != 2:
        return None
    labels = [str(g) for g in grouped.index]
    s_a, n_a = float(grouped.iloc[0][conv_col]), float(grouped.iloc[0][denom_col])
    s_b, n_b = float(grouped.iloc[1][conv_col]), float(grouped.iloc[1][denom_col])
    if min(n_a, n_b) < 30:
        return None
    result = ab_test(int(s_a), int(n_a), int(s_b), int(n_b), tuple(labels))
    result["outcome_column"] = f"{conv_col}/{denom_col} (aggregated)"
    result["group_column"] = str(group_col)
    return result


def _auto_trend(df: pd.DataFrame):
    date_cols = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for c in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[c]):
                date_cols.append(c)
            elif is_textlike(df[c]):
                parsed = pd.to_datetime(df[c].head(20), errors="coerce")
                if (parsed.notna().mean() > 0.8
                        and df[c].astype(str).str.contains(r"\d").mean() > 0.8):
                    date_cols.append(c)
    numeric_cols = [c for c in df.select_dtypes(include=np.number).columns]
    if not date_cols or not numeric_cols:
        return None
    try:
        result = trend_analysis(df[date_cols[0]], df[numeric_cols[0]])
    except Exception:
        return None
    result["date_column"] = str(date_cols[0])
    result["value_column"] = str(numeric_cols[0])
    return result


def feedback_summary(ab: dict | None, trend: dict | None) -> list:
    notes = []
    has_ab = bool(ab) and "p_value" in ab
    has_trend = bool(trend) and "direction" in trend
    if has_ab and ab["significant_at_05"]:
        notes.append(
            f"Lock the winning variant from '{ab.get('group_column')}' into "
            "Layer 5 tactics; re-test after 4 weeks for novelty decay."
        )
    elif has_ab:
        notes.append(
            "A/B result inconclusive — increase sample size before iterating "
            "on Layer 5 nudges."
        )
    if has_trend:
        notes.append(
            f"'{trend['value_column']}' is {trend['direction']} with "
            f"{trend['momentum']} momentum ({trend['pct_change_first_to_last']}% "
            "first→last). Feed weekly deltas back into Layer 3 monitoring."
        )
    if not notes:
        notes.append(
            "No experiment groups or dated metrics detected in this dataset. "
            "Upload behavior logs (weekly metrics + variant split) to "
            "activate the full feedback loop."
        )
    return notes


def run(df: pd.DataFrame, options: dict | None = None) -> dict:
    options = options or {}
    result: dict = {}

    try:
        if {"successes_a", "n_a", "successes_b", "n_b"} <= set(options.keys()):
            result["ab_test"] = ab_test(
                int(options["successes_a"]), int(options["n_a"]),
                int(options["successes_b"]), int(options["n_b"]),
                tuple(options.get("labels", ("A", "B"))),
            )
        else:
            auto = _auto_ab(df)
            result["ab_test"] = auto or {
                "note": "no binary outcome + binary group pair found; supply "
                        "successes_a/n_a/successes_b/n_b manually"
            }
    except Exception as exc:
        result["ab_test_error"] = str(exc)

    try:
        auto_t = _auto_trend(df)
        result["trend"] = auto_t or {
            "note": "no date + metric pair detected for trend analysis"
        }
    except Exception as exc:
        result["trend_error"] = str(exc)

    result["feedback_loop_actions"] = feedback_summary(
        result.get("ab_test"), result.get("trend")
    )
    return result
