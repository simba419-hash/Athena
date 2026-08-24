import numpy as np
import pandas as pd

from .layers.l1_ingestion import detect_schema
from .layers.l3_analytics import describe_numeric, top_correlations


def dataset_summary(df: pd.DataFrame, max_corr: int = 5) -> str:
    lines = [f"rows={len(df)}, columns={df.shape[1]}"]
    try:
        for col in detect_schema(df):
            line = f"- {col['name']} [{col['dtype']}]"
            if col["dtype"] == "numeric":
                s = pd.to_numeric(df[col["name"]], errors="coerce")
                line += (
                    f" mean={s.mean():.2f} std={s.std():.2f} "
                    f"min={s.min():.2f} max={s.max():.2f}"
                )
            else:
                uniq = df[col["name"]].dropna().unique()[:5]
                line += f" values~{[str(u)[:18] for u in uniq]}"
            lines.append(line)
    except Exception:
        pass

    try:
        desc = describe_numeric(df)
        corr_pairs = top_correlations(df, top_n=max_corr)
        if corr_pairs:
            lines.append("top correlations:")
            for c in corr_pairs:
                lines.append(f"- {c['a']} vs {c['b']}: r={c['r']} ({c['strength']})")
    except Exception:
        pass

    return "\n".join(lines)
