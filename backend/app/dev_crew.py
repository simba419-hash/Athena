"""Dev-time collaboration console: consults the three AI collaborators
(NVIDIA/OpenAI-compatible overseer, Gemini analyst, Claude reviewer).

Usage (from the athena folder):
    .venv/bin/python -m backend.app.dev_crew "Review layers/l5_intervention.py"
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

from .agents import get_agent

CREW_DIR = Path(__file__).resolve().parents[2] / "dev_crew"

ROLE_BRIEFS = {
    "overseer": (
        "You are Project Athena's overseer. Decompose the task below, set "
        "priorities, flag risks, and define acceptance criteria. Be concise."
    ),
    "analyst": (
        "You are the logical body of Project Athena. For the task below, "
        "validate or propose the technical/logical approach. Check statistical "
        "correctness where relevant. Be concise."
    ),
    "reviewer": (
        "You are the frontend/design and code-review lead of Project Athena. "
        "For the task below, review code quality, UI/UX implications, and "
        "deployment concerns. Give actionable fixes. Be concise."
    ),
}

ORDER = ["overseer", "analyst", "reviewer"]


def consult(task: str, context_files: list[str] | None = None) -> dict:
    context = ""
    for path in context_files or []:
        p = Path(path)
        if p.exists():
            content = p.read_text(encoding="utf-8", errors="replace")
            context += f"\n--- FILE: {p.name} ---\n{content[:4000]}\n"

    results = {}
    for role in ORDER:
        try:
            agent = get_agent(role)
            answer = agent.complete(
                ROLE_BRIEFS[role],
                f"TASK: {task}\n{context or '(no files attached)'}",
            )
            results[role] = {
                "agent": agent.display_name,
                "live": agent.available(),
                "response": answer,
            }
        except Exception as exc:
            results[role] = {
                "agent": role,
                "live": False,
                "error": str(exc),
            }
    return results


def save_report(task: str, results: dict) -> Path:
    CREW_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = CREW_DIR / f"session_{stamp}.md"
    lines = [f"# Dev Crew Session — {stamp}", f"**Task:** {task}", ""]
    for role, res in results.items():
        lines += [f"## {role} ({res['agent']}, {'LIVE' if res['live'] else 'MOCK'})", ""]
        if "error" in res:
            lines.append(f"> error: {res['error']}")
        else:
            lines.append(res["response"])
        lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Athena dev crew console")
    parser.add_argument("task", help="what you want the crew to work on")
    parser.add_argument("-f", "--files", nargs="*", default=[],
                        help="optional files to attach as context")
    args = parser.parse_args()
    print(f"Consulting crew on: {args.task}\n")
    results = consult(args.task, args.files)
    report = save_report(args.task, results)
    for role, res in results.items():
        status = "LIVE" if res.get("live") else "mock"
        print(f"=== {role.upper()} [{status}] ===")
        print(res.get("response") or f"error: {res.get('error')}")
        print()
    print(f"Saved: {report}")


if __name__ == "__main__":
    main()
