from ..utils import to_jsonable


def _worst_sentiment(l2):
    sentiment = l2.get("sentiment", {}).get("analyzed_columns", {})
    worst = None
    for col, s in sentiment.items():
        if s["mean_compound"] is not None:
            if worst is None or s["mean_compound"] < worst[1]:
                worst = (col, s["mean_compound"], s["pct_negative"])
    return worst


def _context_from_findings(l2: dict, l3: dict) -> dict:
    top_corr = (l3.get("correlations_top") or [None])[0]
    reg = l3.get("regression")
    sig_drivers = []
    if reg:
        sig_drivers = [
            {"name": name, "coef": t["coef"]}
            for name, t in reg["terms"].items()
            if name != "intercept" and t.get("significant")
        ]
    return {
        "worst_sentiment": _worst_sentiment(l2),
        "top_corr": top_corr,
        "sig_drivers": sig_drivers,
        "anova": l3.get("anova"),
        "clusters": l3.get("clusters"),
        "reliability": l2.get("reliability", {}),
    }


RULES = [
    {
        "id": "R1_negative_perception",
        "condition": lambda c: c["worst_sentiment"] is not None
        and c["worst_sentiment"][1] < -0.05,
        "title": lambda c: "Repair perceived voice & belonging before persuasion",
        "sdt_need": "Relatedness",
        "east": ["Social", "Easy"],
        "tactics_fn": lambda c: [
            "Surface peer voices: testimonials or forum quotes inside key flows",
            "Respond publicly to the most common complaint themes within 48h",
            "Train front-line staff/scripts on validation language",
        ],
        "rationale": (
            "Negative audience tone predicts resistance to influence attempts; "
            "relatedness repair raises receptivity first."
        ),
    },
    {
        "id": "R2_leverage_default",
        "condition": lambda c: c["top_corr"] is not None
        and abs(c["top_corr"]["r"]) >= 0.4,
        "title": lambda c: (
            f"Make '{c['top_corr']['b']}' the default path"
            if c["top_corr"] else ""
        ),
        "sdt_need": "Autonomy (choice architecture)",
        "east": ["Easy", "Attractive"],
        "tactics_fn": lambda c: [
            f"Pre-select '{c['top_corr']['b']}' as opt-out default where ethical",
            f"Reduce steps required to perform '{c['top_corr']['a']}' to two or fewer",
            f"Show personalized progress toward '{c['top_corr']['b']}'",
        ],
        "rationale": (
            "The behavior most coupled to outcomes should be the path of least "
            "resistance, not a feature users must discover."
        ),
    },
    {
        "id": "R3_driver_prompts",
        "condition": lambda c: bool(c["sig_drivers"]),
        "title": lambda c: "Time prompts to statistically proven drivers",
        "sdt_need": "Competence",
        "east": ["Timely"],
        "tactics_fn": lambda c: [
            f"When '{d['name']}' dips, trigger an encouragement prompt "
            "(implementation intention: if X dips, then do Y)"
            for d in c["sig_drivers"][:2]
        ],
        "rationale": (
            "Significant regression drivers respond best to just-in-time, "
            "specific if-then plans (Gollwitzer)."
        ),
    },
    {
        "id": "R4_segment_messaging",
        "condition": lambda c: c["anova"] is not None
        and c["anova"].get("significant"),
        "title": lambda c: (
            f"Segment messaging by '{c['anova']['group_column']}'"
            if c["anova"] else ""
        ),
        "sdt_need": "Autonomy",
        "east": ["Social", "Timely"],
        "tactics_fn": lambda c: [
            f"Frame '{c['anova']['value_column']}' benefits per "
            f"'{c['anova']['group_column']}' group norms",
            "A/B test framed messages against generic copy",
        ],
        "rationale": (
            "Significant ANOVA differences mean average-framing wastes signal; "
            "normative fit increases uptake."
        ),
    },
    {
        "id": "R5_cluster_tailoring",
        "condition": lambda c: c["clusters"] is not None,
        "title": lambda c: "Design for cluster extremes, not the average user",
        "sdt_need": "Competence & Autonomy",
        "east": ["Easy", "Attractive"],
        "tactics_fn": lambda c: [
            "Build a 'starter journey' for the lowest-engaging cluster only",
            "Offer mastery badges/levels for the highest-potential cluster",
        ],
        "rationale": (
            "Cluster profiles show heterogeneous needs; uniform UX flattens "
            "the tails where most change potential sits."
        ),
    },
]


def generate_interventions(l2: dict, l3: dict) -> list:
    ctx = _context_from_findings(l2, l3)
    interventions = []
    for rule in RULES:
        try:
            if not rule["condition"](ctx):
                continue
            interventions.append(
                {
                    "rule_id": rule["id"],
                    "title": rule["title"](ctx),
                    "sdt_need": rule["sdt_need"],
                    "east_principles": rule["east"],
                    "tactics": rule["tactics_fn"](ctx),
                    "rationale": rule["rationale"],
                    "source": "athena_rule_engine",
                }
            )
        except Exception:
            continue
    return interventions


def measurement_plan(l2: dict) -> dict:
    reliability = l2.get("reliability", {})
    plan = {
        "primary_metrics": [
            "adoption rate of targeted behavior",
            "sentiment mean of open-text channels",
        ],
        "guardrail_metrics": ["opt-out rate", "complaint volume"],
        "scale_note": None,
    }
    alpha = reliability.get("cronbach_alpha")
    if alpha is not None and alpha < 0.7:
        plan["scale_note"] = (
            f"α={alpha}: revise or drop weak items before trusting "
            "scale-based KPIs."
        )
    return plan


def run(l2: dict, l3: dict, enrich_agent=None) -> dict:
    result = {
        "frameworks": {
            "SDT": "Autonomy, Competence, Relatedness — why the nudge motivates",
            "EAST": "Easy, Attractive, Social, Timely — how the nudge is designed",
        },
        "interventions": generate_interventions(l2, l3),
        "measurement_plan": measurement_plan(l2),
    }
    if enrich_agent is not None and enrich_agent.available():
        try:
            extra = enrich_agent.complete(
                "You are a behavioral scientist applying Self-Determination "
                "Theory and EAST frameworks. Be concrete and brief.",
                "Given these behavioral analytics findings:\n"
                f"{to_jsonable({'layer2': l2, 'layer3': l3})}\n\n"
                "Propose exactly 2 additional evidence-based behavioral "
                "interventions not covered above. For each: title, SDT need, "
                "EAST principles, 2 tactics, one-line rationale.",
            )
            result["ai_enrichment"] = {
                "source": enrich_agent.display_name,
                "text": extra,
            }
        except Exception as exc:
            result["ai_enrichment_error"] = str(exc)
    return result
