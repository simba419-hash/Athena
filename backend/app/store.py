import uuid
from datetime import datetime

import pandas as pd


DATASETS: dict = {}


def save_dataset(df: pd.DataFrame, name: str, schema: dict | None = None) -> dict:
    ds_id = uuid.uuid4().hex[:10]
    record = {
        "id": ds_id,
        "name": name,
        "df": df,
        "schema": schema,
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "uploaded_at": datetime.now().isoformat(),
    }
    DATASETS[ds_id] = record
    return public_view(record)


def public_view(record: dict) -> dict:
    return {
        "id": record["id"],
        "name": record["name"],
        "rows": record["rows"],
        "cols": record["cols"],
        "schema": record["schema"],
        "uploaded_at": record["uploaded_at"],
    }


def get_dataset(ds_id: str) -> dict:
    if ds_id not in DATASETS:
        raise KeyError(f"dataset '{ds_id}' not found")
    return DATASETS[ds_id]


def list_datasets() -> list:
    return [public_view(r) for r in DATASETS.values()]


def delete_dataset(ds_id: str) -> None:
    if ds_id not in DATASETS:
        raise KeyError(f"dataset '{ds_id}' not found")
    del DATASETS[ds_id]
