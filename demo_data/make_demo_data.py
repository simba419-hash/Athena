"""Generates realistic demo datasets for Project Athena.

survey_data.csv          240 respondents: likert scales, behavior, conversion,
                         open-text feedback (mixed sentiment)
behavior_timeseries.csv  26 weeks of engagement + A/B variant conversions
"""
import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(42)
OUT = Path(__file__).parent


def latent(n, mean=0.0, sd=1.0):
    return rng.normal(mean, sd, n)


def likert(latent_var, k=7):
    raw = np.clip(np.round(latent_var * 1.4 + k / 2), 1, k)
    noise = rng.integers(-1, 2, len(raw)) * (rng.random(len(raw)) < 0.25)
    return np.clip(raw + noise, 1, k).astype(int)


def main() -> None:
    n = 240

    motivation = latent(n)
    engagement_lat = motivation * 0.75 + latent(n, sd=0.8)
    satisfaction_lat = motivation * 0.5 + engagement_lat * 0.3 + latent(n, sd=0.7)

    df = pd.DataFrame({
        "respondent_id": [f"R{i:04d}" for i in range(1, n + 1)],
        "age_group": rng.choice(["18-24", "25-34", "35-44", "45+"], n,
                                p=[0.32, 0.38, 0.2, 0.1]),
        "gender": rng.choice(["female", "male", "other"], n, p=[0.52, 0.45, 0.03]),
        "condition": rng.choice(["control", "treatment"], n, p=[0.5, 0.5]),
        "motivation_1": likert(motivation),
        "motivation_2": likert(motivation),
        "motivation_3": likert(motivation + latent(n, sd=0.25)),
        "autonomy_1": likert(motivation * 0.8 + latent(n, sd=0.5)),
        "competence_1": likert(engagement_lat * 0.6 + latent(n, sd=0.6)),
        "relatedness_1": likert(latent(n)),
        "engagement_min_weekly": np.clip(
            20 + engagement_lat * 22 + rng.normal(0, 9, n), 2, 120
        ).round(1),
        "sessions_per_week": np.clip(
            2 + engagement_lat * 2.4 + rng.normal(0, 1.1, n), 0, 14
        ).round(0).astype(int),
        "satisfaction_1": likert(satisfaction_lat),
        "satisfaction_2": likert(satisfaction_lat + latent(n, sd=0.2)),
        "nps_score": np.clip(
            np.round((motivation * 3.2 + 7) + rng.normal(0, 2.2, n)), 0, 10
        ).astype(int),
    })

    conv_logit = (
        (df["motivation_1"] - 4) * 0.55
        + (df["engagement_min_weekly"] - 40) / 30
        + np.where(df["condition"] == "treatment", 0.65, 0)
        - 0.4
    )
    prob = 1 / (1 + np.exp(-conv_logit))
    df["converted"] = (rng.random(n) < prob).astype(int)

    pos_pool = [
        "I genuinely enjoy using this platform, it fits my routine perfectly.",
        "The program helped me feel more in control of my progress.",
        "Great experience overall, the support team actually listens.",
        "I feel more confident since I started, highly recommend it.",
        "The weekly insights keep me motivated and engaged.",
    ]
    neg_pool = [
        "This is frustrating and confusing, I almost gave up twice.",
        "Notifications are annoying and the app feels impersonal.",
        "I do not feel like anyone cares about my individual goals here.",
        "Too many steps for simple things, honestly disappointing.",
        "The content feels generic and ignores my actual needs.",
    ]
    neu_pool = [
        "It works as expected so far, nothing special to report.",
        "I use it mainly on weekends when I have time.",
        "Signed up through work, still exploring the features.",
        "The interface is fine, onboarding could be shorter.",
        "Results are mixed for me, depends on the week.",
    ]
    pools = []
    for p in prob:
        r = rng.random()
        if r < p + 0.12:
            pool = pos_pool if rng.random() < 0.72 else neu_pool
        elif p < 0.28 and r > 0.62:
            pool = neg_pool if rng.random() < 0.78 else neu_pool
        else:
            pool = neu_pool if rng.random() < 0.85 else neg_pool
        pools.append(rng.choice(pool))
    df["open_feedback"] = pools

    weeks = pd.date_range("2026-02-02", periods=26, freq="7D")
    trend = np.linspace(1180, 1720, 26) + rng.normal(0, 42, 26).cumsum() * 0.35
    ts = pd.DataFrame({
        "week": weeks.strftime("%Y-%m-%d"),
        "active_users": np.clip(trend, 800, None).round().astype(int),
        "avg_session_min": np.clip(
            11 + np.linspace(0, 3.4, 26) + rng.normal(0, 0.8, 26), 5, None
        ).round(2),
    })
    split_a = rng.binomial(1, 0.5, 26)
    base_rate = 0.11
    ts["variant"] = np.where(split_a == 1, "A", "B")
    rates = np.where(split_a == 1, base_rate, base_rate * 1.24)
    ts["conversions"] = (ts["active_users"] * rates
                         * rng.normal(1, 0.05, 26)).round().astype(int)

    df.to_csv(OUT / "survey_data.csv", index=False)
    ts.to_csv(OUT / "behavior_timeseries.csv", index=False)
    print(f"survey_data.csv          {df.shape[0]} rows × {df.shape[1]} cols")
    print(f"behavior_timeseries.csv  {ts.shape[0]} rows × {ts.shape[1]} cols")
    print(f"conversion rate: {df.converted.mean():.1%}")


if __name__ == "__main__":
    main()
