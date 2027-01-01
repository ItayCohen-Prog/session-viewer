"""Review representative evidence within the analyst budget."""

from importlib.resources import files

from ..step_02_measure import require_measurement

SYSTEM = files(__package__).joinpath("analyst.md").read_text(encoding="utf-8").strip()


def run(found, index, analyst, *, save=True, **options):
    from ...diagnose import Cache, diagnose
    from ...history import ledger

    require_measurement(found)
    return diagnose(found, index, analyst, cache=Cache(ledger()) if save else None, **options)
