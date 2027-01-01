"""The ordered, installed analysis workflow shared by the CLI, MCP, and replay skill."""

from importlib.resources import files

STEPS = ("step_01_scope", "step_02_measure", "step_03_review", "step_04_findings")


def instructions(step: str | None) -> str:
    if step is None:
        return "Analysis steps (in order)\n" + "\n".join(f"  {name}/" for name in STEPS)
    if step not in STEPS:
        raise ValueError(f"unknown analysis step: {step}")
    return files(__package__).joinpath(step, "STEP.md").read_text(encoding="utf-8")
