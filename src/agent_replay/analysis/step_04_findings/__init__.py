"""Build a complete result and optionally write a private Markdown report."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..step_02_measure import require_measurement


def run(found, reviewed, *, save=True):
    from ...diagnose import summary
    from ...history import save_fixes

    require_measurement(found)
    result = summary(found, reviewed)
    if save and result["fixes"]:
        save_fixes(result["fixes"])
    return result


@contextmanager
def destination(path: Path):
    """Reserve a private file beside the destination before paid analysis begins."""
    if path.is_dir():
        raise ValueError(f"findings destination is a directory: {path}")
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        pending = Path(file.name)
        try:
            yield file
            file.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
