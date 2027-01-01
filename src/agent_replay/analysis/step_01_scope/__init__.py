"""Select sessions from the read-only index before loading any transcript rows."""


def run(index, selection, *, source=None, project=None, recent=None):
    return index.visible_sessions(source, project, recent, selection)
