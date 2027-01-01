"""Former name of this package. ``session_viewer.X`` is ``agent_replay.sessions.X``.

Installs and scripts from before the rename still import these names, run
``python -m session_viewer.X`` or start ``session_viewer.cli:main``.
"""

import importlib
import sys
from importlib.abc import Loader, MetaPathFinder
from importlib.util import find_spec, spec_from_loader


def _current(name: str) -> str:
    return "agent_replay.sessions" + name.removeprefix(__name__)


class _Renamed(MetaPathFinder, Loader):
    def find_spec(self, name, path=None, target=None):
        if not name.startswith(__name__ + "."):
            return None
        spec = find_spec(_current(name))
        return spec and spec_from_loader(name, self, origin=spec.origin)

    def exec_module(self, module):
        # Hand out the same module under both names, never a second copy with its own state.
        sys.modules[module.__name__] = importlib.import_module(_current(module.__name__))

    def get_code(self, name):  # for python -m
        return find_spec(_current(name)).loader.get_code(_current(name))


# First, because the path of a renamed package would otherwise load its modules again.
sys.meta_path.insert(0, _Renamed())
