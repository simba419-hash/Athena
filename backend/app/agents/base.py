from abc import ABC, abstractmethod


class AthenaAgent(ABC):
    role: str = "base"
    display_name: str = "Base Agent"

    @abstractmethod
    def complete(self, system: str, prompt: str) -> str:
        raise NotImplementedError

    def available(self) -> bool:
        return True

    def info(self) -> dict:
        return {
            "role": self.role,
            "display_name": self.display_name,
            "provider": type(self).__name__,
            "live": self.available(),
        }


class MockAgent(AthenaAgent):
    TEMPLATES = {
        "overseer": (
            "[OFFLINE ORCHESTRATION] Stage '{stage}' validated against pipeline "
            "contract. Inputs well-formed; outputs JSON-safe. No anomalies flagged."
        ),
        "analyst": (
            "[OFFLINE ANALYSIS] Heuristic reading of the provided statistics: "
            "focus on the largest standardized effects first; treat p<0.05 as "
            "provisional until replication; check segment stability before "
            "acting on any single finding. Prompt received ({chars} chars)."
        ),
        "reviewer": (
            "[OFFLINE REVIEW] Structure looks coherent; numeric outputs are "
            "JSON-serializable; no nulls leaked into report sections. Add live "
            "API keys to enable full Claude review passes."
        ),
    }

    def __init__(self, role: str):
        self.role = role
        self.display_name = f"Mock {role.capitalize()}"

    def complete(self, system: str, prompt: str) -> str:
        template = self.TEMPLATES.get(
            self.role,
            "[OFFLINE] Agent '{role}' received prompt of {n} chars.",
        )
        if self.role in ("overseer",):
            stage = "pipeline"
            for token in ("layer", "stage"):
                if token in system.lower():
                    idx = system.lower().index(token)
                    stage = system[idx : idx + 30].split("\n")[0]
                    break
            return template.format(stage=stage.strip(": ").title() or "pipeline")
        return template.format(role=self.role, chars=len(prompt))

    def available(self) -> bool:
        return False
