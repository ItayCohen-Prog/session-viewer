"""Measure and rank evidence locally, including repeats in turns below the incident threshold."""


def run(index, selection, sessions):
    from ...incidents import triage_sessions

    return triage_sessions(index, selection, sessions)


def require_measurement(found):
    if not found.repeated_calls or "runs" not in found.repeated_calls:
        raise ValueError("analysis step 02 is incomplete: repeated calls were not measured")
