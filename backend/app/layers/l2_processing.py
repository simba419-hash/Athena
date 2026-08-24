import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from ..utils import TEXT_DTYPES, is_textlike, to_jsonable

_analyzer = SentimentIntensityAnalyzer()


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    report: dict = {"actions": [], "rows_before": int(len(df))}
    df = df.copy()

    dupes = int(df.duplicated().sum())
    if dupes:
        df = df.drop_duplicates()
        report["actions"].append(f"removed {dupes} duplicate rows")

    coerced = []
    for col in df.columns:
        if is_textlike(df[col]) and df[col].nunique(dropna=True) > 2:
            converted = pd.to_numeric(
                df[col].astype(str).str.replace(",", "").str.strip(),
                errors="coerce",
            )
            if converted.notna().mean() > 0.9:
                df[col] = converted
                coerced.append(str(col))
    if coerced:
        report["actions"].append(f"coerced text to numeric: {coerced}")

    imputed = []
    for col in df.columns:
        missing = int(df[col].isna().sum())
        if missing == 0:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
            imputed.append(f"{col} (median)")
        else:
            mode = df[col].mode(dropna=True)
            fill = mode.iloc[0] if len(mode) else ""
            df[col] = df[col].fillna(fill)
            imputed.append(f"{col} (mode)")
    if imputed:
        report["actions"].append("imputed missing values: " + ", ".join(imputed))

    report["rows_after"] = int(len(df))
    report["rows_dropped"] = report["rows_before"] - report["rows_after"]
    return df, report


def sentiment_analysis(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    text_cols = [
        c
        for c in df.select_dtypes(include=TEXT_DTYPES).columns
        if df[c].dropna().astype(str).str.len().mean() > 25
    ]
    summary = {}
    for col in text_cols:
        scores = (
            df[col]
            .astype(str)
            .apply(lambda t: _analyzer.polarity_scores(t)["compound"])
        )
        out_col = f"{col}_sentiment"
        df[out_col] = scores
        n = max(len(scores), 1)
        summary[str(col)] = {
            "column_added": out_col,
            "mean_compound": to_jsonable(scores.mean()),
            "pct_positive": round(float((scores > 0.05).mean() * 100), 1),
            "pct_negative": round(float((scores < -0.05).mean() * 100), 1),
            "pct_neutral": round(float((scores.abs() <= 0.05).mean() * 100), 1),
            "most_negative": str(df.loc[scores.idxmin(), col])[:200],
            "most_positive": str(df.loc[scores.idxmax(), col])[:200],
        }
    return df, {"analyzed_columns": summary, "columns_found": text_cols}


def cronbach_alpha(items: pd.DataFrame) -> float | None:
    items = items.dropna()
    k = items.shape[1]
    if k < 3 or len(items) < 5:
        return None
    item_variances = items.var(axis=0, ddof=1)
    total_variance = items.sum(axis=1).var(ddof=1)
    if total_variance == 0 or item_variances.sum() == 0:
        return None
    alpha = (k / (k - 1)) * (1 - item_variances.sum() / total_variance)
    return round(float(alpha), 4)


def reliability(df: pd.DataFrame) -> dict:
    likert_cols = [
        c
        for c in df.select_dtypes(include=np.number).columns
        if 3 <= df[c].nunique() <= 10
    ]
    alpha = cronbach_alpha(df[likert_cols]) if len(likert_cols) >= 3 else None
    interpretation = _interpret_alpha(alpha) if alpha is not None else None
    return {
        "candidate_scale_items": [str(c) for c in likert_cols],
        "cronbach_alpha": alpha,
        "interpretation": interpretation,
    }


def _interpret_alpha(alpha: float | None) -> str:
    if alpha is None:
        return "not enough scale-like items"
    if alpha >= 0.9:
        return "excellent internal consistency"
    if alpha >= 0.8:
        return "good internal consistency"
    if alpha >= 0.7:
        return "acceptable internal consistency"
    if alpha >= 0.6:
        return "questionable — consider revising items"
    return "poor — scale may not measure a single construct"


def run(df: pd.DataFrame, options: dict | None = None) -> tuple[pd.DataFrame, dict]:
    options = options or {}
    cleaned, cleaning_report = clean(df)
    processed, sentiment_report = sentiment_analysis(cleaned)
    reliability_report = reliability(processed)
    return processed, {
        "cleaning": cleaning_report,
        "sentiment": sentiment_report,
        "reliability": reliability_report,
    }
