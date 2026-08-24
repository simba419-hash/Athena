from io import BytesIO

import pandas as pd

from ..store import save_dataset


def read_upload(filename: str, content: bytes) -> tuple[pd.DataFrame, dict]:
    """Returns (dataframe, parse_notes). Falls back through progressively
    more tolerant CSV strategies so ragged real-world files still load."""
    lower = filename.lower()
    notes: list = []
    if lower.endswith(".csv"):
        try:
            return pd.read_csv(BytesIO(content)), notes
        except pd.errors.ParserError as exc:
            notes.append(
                f"standard parse failed ({str(exc)[:90]}); retrying tolerantly"
            )
        except UnicodeDecodeError:
            notes.append("non-UTF8 encoding detected; using latin-1")
        for kwargs in (
            {"engine": "python", "sep": None},
            {"engine": "python", "on_bad_lines": "skip"},
        ):
            try:
                df = pd.read_csv(BytesIO(content), **kwargs)
                if kwargs.get("on_bad_lines"):
                    notes.append(
                        "loaded with malformed rows skipped — "
                        "re-export from Excel/Sheets to keep every row"
                    )
                else:
                    notes.append("delimiter auto-detected")
                return df, notes
            except Exception:
                continue
        raise ValueError(
            "could not parse this CSV even tolerantly. Open it in Excel or "
            "Google Sheets and re-export as CSV (proper quoting), then retry."
        )
    if lower.endswith((".xlsx", ".xls")):
        return pd.read_excel(BytesIO(content)), notes
    if lower.endswith(".json"):
        return pd.read_json(BytesIO(content)), notes
    if lower.endswith((".txt", ".md")):
        text = content.decode("utf-8", errors="replace")
        chunks = [p.strip() for p in text.split("\n\n") if p.strip()]
        if len(chunks) <= 1:
            chunks = [line.strip() for line in text.splitlines() if line.strip()]
        return pd.DataFrame({"text": chunks}), notes
    raise ValueError(
        f"unsupported file type '{filename}'. "
        "Use .csv, .xlsx, .json, or .txt (interview transcripts)."
    )


def detect_schema(df: pd.DataFrame) -> list:
    schema = []
    for col in df.columns:
        series = df[col]
        dtype = _classify(series)
        schema.append(
            {
                "name": str(col),
                "dtype": dtype,
                "missing_pct": round(float(series.isna().mean() * 100), 2),
                "unique_count": int(series.nunique(dropna=True)),
                "samples": [
                    str(v) for v in series.dropna().unique()[:4]
                ],
            }
        )
    return schema


def _classify(series: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(series):
        if series.dropna().isin([0, 1]).all():
            return "binary"
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    non_null = series.dropna().astype(str)
    parsed = pd.to_datetime(non_null.head(30), errors="coerce")
    if parsed.notna().mean() > 0.8 and non_null.str.match(r".*\d.*").mean() > 0.8:
        return "datetime"
    avg_len = non_null.str.len().mean() if len(non_null) else 0
    if avg_len > 60:
        return "text"
    return "categorical"


def ingest(name: str, filename: str, content: bytes) -> dict:
    df, parse_notes = read_upload(filename, content)
    if df.empty:
        raise ValueError("uploaded file produced no rows")
    schema = detect_schema(df)
    record = save_dataset(df, name or filename, schema)
    record["columns"] = schema
    record["parse_notes"] = parse_notes
    return record
