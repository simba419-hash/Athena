from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime

import pandas as pd

from .agents import get_agent
from .layers import l2_processing, l3_analytics, l4_strategy, l5_intervention, l6_feedback
from .store import get_dataset
from .utils import to_jsonable

NOTE_BUDGET_SECONDS = 90


def _note(stage: str, payload_preview: str) -> str:
    agent = get_agent("overseer")
    return agent.complete(
        f"You are the overseer of Project Athena's behavioral analytics "
        f"pipeline. In max 40 words, sanity-check this {stage} output.",
        payload_preview[:1200],
    )


def _fetch_notes(stages: dict) -> list:
    agent = get_agent("overseer")
    old_timeout = getattr(agent, "timeout", 120)
    agent.timeout = 40
    results = []
    ex = ThreadPoolExecutor(max_workers=len(stages))
    try:
        futures = {
            ex.submit(_note, label, preview): label
            for label, preview in stages.items()
        }
        done, _ = wait(futures.keys(), timeout=NOTE_BUDGET_SECONDS)
        for fut, label in futures.items():
            if fut in done:
                try:
                    results.append({"stage": label, "note": fut.result()})
                except Exception as exc:
                    results.append(
                        {"stage": label, "note": f"overseer error: {exc}"}
                    )
            else:
                results.append(
                    {"stage": label,
                     "note": "overseer busy beyond time budget — skipped"}
                )
    finally:
        agent.timeout = old_timeout
        ex.shutdown(wait=False, cancel_futures=True)
    results.sort(key=lambda r: list(stages).index(r["stage"]))
    return results


def run_pipeline(dataset_id: str, options: dict | None = None) -> dict:
    options = options or {}
    record = get_dataset(dataset_id)
    df: pd.DataFrame = record["df"].copy()

    report: dict = {
        "dataset": {"id": record["id"], "name": record["name"],
                    "rows": record["rows"], "cols": record["cols"]},
        "generated_at": datetime.now().isoformat(),
        "layers": {},
        "orchestration_notes": [],
    }
    layers_out = report["layers"]

    try:
        processed_df, layers_out["layer_2_processing"] = l2_processing.run(df, options)
    except Exception as exc:
        layers_out["layer_2_processing"] = {"error": str(exc)}
        processed_df = df

    try:
        layers_out["layer_3_analytics"] = l3_analytics.run(processed_df, options)
    except Exception as exc:
        layers_out["layer_3_analytics"] = {"error": str(exc)}

    try:
        layers_out["layer_4_strategy"] = l4_strategy.run(
            layers_out["layer_2_processing"], layers_out["layer_3_analytics"]
        )
    except Exception as exc:
        layers_out["layer_4_strategy"] = {"error": str(exc)}

    enrich = None
    try:
        enrich = get_agent("analyst")
    except Exception:
        pass
    try:
        layers_out["layer_5_intervention"] = l5_intervention.run(
            layers_out["layer_2_processing"],
            layers_out["layer_3_analytics"],
            enrich_agent=enrich,
        )
    except Exception as exc:
        layers_out["layer_5_intervention"] = {"error": str(exc)}

    try:
        layers_out["layer_6_feedback"] = l6_feedback.run(processed_df, options)
    except Exception as exc:
        layers_out["layer_6_feedback"] = {"error": str(exc)}

    if options.get("review"):
        try:
            reviewer = get_agent("reviewer")
            report["review"] = reviewer.complete(
                "You are reviewing a behavioral analytics pipeline report for "
                "methodological soundness. Be brief.",
                str(to_jsonable(layers_out))[:3000],
            )
        except Exception as exc:
            report["review_error"] = str(exc)

    overseer_on = options.get("overseer_notes", True)
    if overseer_on:
        try:
            report["orchestration_notes"] = _fetch_notes({
                "layer_2_behavioral_processing":
                    str(layers_out["layer_2_processing"]),
                "layer_3_statistical_analytics":
                    str(layers_out["layer_3_analytics"]),
                "layer_5_intervention_design":
                    str(layers_out["layer_5_intervention"]),
            })
        except Exception as exc:
            report["orchestration_notes"] = [
                {"stage": "pipeline", "note": f"overseer unavailable: {exc}"}
            ]

    return to_jsonable(report)
