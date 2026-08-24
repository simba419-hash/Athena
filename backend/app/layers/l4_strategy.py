from ..utils import to_jsonable


def build_exec_summary(l2: dict, l3: dict, l4_context: dict) -> list:
    bullets = []
    sentiment = l2.get("sentiment", {}).get("analyzed_columns", {})
    for col, s in sentiment.items():
        if s["mean_compound"] is not None and s["mean_compound"] < -0.05:
            bullets.append(
                f"Audience tone in '{col}' skews negative "
                f"({s['pct_negative']}% of entries) — perception risk."
            )
        elif s["mean_compound"] is not None and s["mean_compound"] > 0.2:
            bullets.append(
                f"Sentiment in '{col}' is strongly positive "
                f"(mean {s['mean_compound']}) — a promotable strength."
            )

    reliability = l2.get("reliability", {})
    alpha = reliability.get("cronbach_alpha")
    if alpha is not None:
        quality = "usable" if alpha >= 0.7 else "weak"
        bullets.append(
            f"Scale reliability α={alpha} ({quality}) for items "
            f"{reliability.get('candidate_scale_items', [])[:4]}…"
        )

    top_corr = (l3.get("correlations_top") or [None])[0]
    if top_corr and abs(top_corr["r"]) >= 0.3:
        bullets.append(
            f"Strongest behavioral lever: '{top_corr['a']}' ↔ '{top_corr['b']}' "
            f"(r={top_corr['r']}, {top_corr['strength']})."
        )

    reg = l3.get("regression")
    if reg:
        sig = [
            f"{name} (β={t['coef']})"
            for name, t in reg["terms"].items()
            if name != "intercept" and t["significant"]
        ]
        bullets.append(
            f"Model explains {round(reg['r_squared'] * 100, 1)}% of variance in "
            f"'{reg['target']}'"
            + (f"; significant drivers: {', '.join(sig)}." if sig else
               ", but no single predictor reached significance.")
        )

    an = l3.get("anova")
    if an and an["significant"]:
        bullets.append(
            f"Group differences on '{an['value_column']}' by '{an['group_column']}' "
            f"are statistically significant ({an['effect_size_label']})."
        )

    clusters = l3.get("clusters")
    if clusters:
        bullets.append(
            f"Population segments into {clusters['k']} distinct profiles "
            f"(silhouette {clusters['silhouette_score']}) — target the extremes, "
            "not the average."
        )

    return bullets or ["No headline findings cleared reporting thresholds."]


def roi_projection(l3: dict, value_per_conversion: float = 100.0) -> dict:
    baseline_rate = 0.1
    conv_col = None
    descriptives = l3.get("descriptives", {})
    for col, stats in descriptives.items():
        if stats["min"] == 0 and stats["max"] == 1:
            conv_col = col
            baseline_rate = stats["mean"]
            break
    scenarios = {}
    for uplift_pct in (5, 10, 20):
        new_rate = min(baseline_rate * (1 + uplift_pct / 100), 1.0)
        scenarios[f"+{uplift_pct}%"] = {
            "baseline_rate": round(baseline_rate, 4),
            "projected_rate": round(new_rate, 4),
            "extra_value_per_1000_people": round(
                (new_rate - baseline_rate) * 1000 * value_per_conversion, 2
            ),
        }
    return {
        "conversion_column_used": conv_col,
        "value_assumption_per_unit": value_per_conversion,
        "scenarios": scenarios,
    }


def risk_register(l3: dict) -> list:
    risks = []
    reg = l3.get("regression")
    if reg:
        weak_fit = reg["r_squared"] < 0.3
        risks.append(
            {
                "risk": (
                    f"Predictive model for '{reg['target']}' explains only "
                    f"{round(reg['r_squared'] * 100, 1)}% of variance"
                    if weak_fit
                    else f"Over-reliance on single model for '{reg['target']}'"
                ),
                "likelihood": "high" if weak_fit else "medium",
                "impact": "medium",
                "mitigation": (
                    "Add behavioral/attitudinal features before strategic bets."
                    if weak_fit
                    else "Validate out-of-sample before scaling decisions."
                ),
            }
        )
    clusters = l3.get("clusters")
    if clusters and clusters.get("silhouette_score", 1) < 0.25:
        risks.append(
            {
                "risk": "Segment boundaries are fuzzy (low silhouette).",
                "likelihood": "high",
                "impact": "medium",
                "mitigation": "Re-run clustering with engineered features.",
            }
        )
    corr_top = (l3.get("correlations_top") or [None])[0]
    if corr_top and abs(corr_top["r"]) > 0.85:
        risks.append(
            {
                "risk": f"Near-collinear pair '{corr_top['a']}'/'{corr_top['b']}'",
                "likelihood": "medium",
                "impact": "low",
                "mitigation": "Drop one from models; keep as single index.",
            }
        )
    return risks


def run(l2: dict, l3: dict) -> dict:
    summary = build_exec_summary(l2, l3, {})
    roi = roi_projection(l3)
    risks = risk_register(l3)
    return {
        "executive_summary": summary,
        "roi_projection": roi,
        "risk_register": risks,
    }
