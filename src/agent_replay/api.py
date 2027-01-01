"""Read-only Replay views mounted under the web server's existing host checks."""

from contextlib import closing
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Response

from .diagnose import preview_fix
from .evals import draft_fields
from .history import history, saved_fixes
from .index import Index, IndexMissing
from .mining import SignalCache, mine_index, session_page
from .models import select_models
from .taxonomy import CATEGORY_HELP, FailureCategory

ModelNames = Annotated[list[str] | None, Query(max_length=20)]


def replay_router(db_path: Path) -> APIRouter:
    router = APIRouter(prefix="/api/replay", tags=["Agent Replay"])
    cache = SignalCache()

    def open_index():
        try:
            return Index.open(db_path)
        except IndexMissing:
            raise HTTPException(503, "Index not built yet. Run agent-replay collect first.") from None

    @router.get("/report")
    def report(
        source: str | None = None,
        project: str | None = None,
        category: FailureCategory | None = None,
        model: ModelNames = None,
        all_models: bool = False,
        recent: int = Query(500, ge=1, le=2000),
        limit: int = Query(20, ge=1, le=50),
        offset: int = Query(0, ge=0),
    ):
        with closing(open_index()) as idx:
            full = mine_index(
                idx,
                source=source,
                project=project,
                limit=recent,
                cache=cache,
                evidence=False,
                selection=select_models(idx, use=model, all_models=all_models),
            )
            full.load_evidence(idx, limit=limit, offset=offset, category=category, hits_per_session=12)
            sources = [
                r[0]
                for r in idx.conn.execute(
                    "SELECT DISTINCT source FROM sessions WHERE hidden=0 AND n_messages>0 ORDER BY source"
                )
            ]
        return {
            **full.page(limit, offset, category),
            "sources": sources,
            "signals": [
                {"category": key, "sessions": n, "description": CATEGORY_HELP[FailureCategory(key)]}
                for key, n in full.by_category.items()
            ],
        }

    @router.get("/hits")
    def hits(
        session_id: str,
        response: Response,
        category: FailureCategory | None = None,
        model: ModelNames = None,
        all_models: bool = False,
        offset: int = Query(0, ge=0),
        limit: int = Query(12, ge=1, le=50),
    ):
        response.headers["Cache-Control"] = "no-store"
        with closing(open_index()) as idx:
            try:
                scope = select_models(idx, use=model, all_models=all_models)
                return session_page(idx, cache, session_id, category, offset, limit, scope)
            except KeyError:
                raise HTTPException(404, "Session unavailable") from None

    @router.get("/draft")
    def draft(session_id: str, seq: int, response: Response):
        response.headers["Cache-Control"] = "no-store"
        with closing(open_index()) as idx:
            try:
                draft = draft_fields(idx, session_id, seq=seq)
                return {**{k: v for k, v in draft.items() if v is not None}, "files": {}, "checks": []}
            except KeyError:
                raise HTTPException(404, "Session unavailable") from None
            except ValueError:
                raise HTTPException(422, "Select a turn with a replayable prompt.") from None

    @router.get("/fixes")
    def fixes(response: Response, limit: int = Query(50, ge=1, le=100)):
        response.headers["Cache-Control"] = "no-store"
        return {"fixes": [preview_fix(item) for item in saved_fixes(limit, index=db_path)]}

    @router.get("/runs")
    def runs(limit: int = Query(25, ge=1, le=100)):
        return {"runs": history(limit, index=db_path)}

    @router.get("/runs/{run_id}")
    def details(run_id: str):
        results = history(run_id=run_id, index=db_path)
        if not results:
            raise HTTPException(404, "Run unavailable")
        return results[0]

    return router
