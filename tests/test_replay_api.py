import asyncio

import httpx
from replay_index import FIXTURE_SESSIONS, write_index

from agent_replay.sessions.config import Config
from agent_replay.sessions.server import create_app


def test_read_only_routes_and_scope(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_REPLAY_HOME", raising=False)
    monkeypatch.setenv("AGENT_REPLAY_DB", str(tmp_path / "ignored.db"))
    cfg = Config(data_dir=tmp_path)

    async def check():
        transport = httpx.ASGITransport(app=create_app(cfg))
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
            assert (await client.get("/api/replay/report")).status_code == 503
            write_index(cfg.db_path, FIXTURE_SESSIONS)
            assert (
                await client.get("/api/replay/report", headers={"Host": "external.invalid"})
            ).status_code == 400
            data = (await client.get("/api/replay/report?category=test_failure")).json()
            assert data["sessions_scanned"] == 4 and data["matching"] == 1
            assert data["sessions_with_failures"] == 3
            assert len(data["sessions"]) == 1
            assert data["sessions"][0]["hits"][0]["category"] == "test_failure"
            url = "/api/replay/hits?session_id=codex:fixture-tests&category=test_failure"
            page = (await client.get(url)).json()
            assert page["hits"] == data["sessions"][0]["hits"]
            assert (await client.get(url + "&offset=1")).json()["hits"] == []
            assert (await client.get(url + "&limit=51")).status_code == 422
            assert (
                await client.get("/api/replay/hits?session_id=claude:fixture-hidden")
            ).status_code == 404
            assert (await client.get("/api/replay/report?source=codex&offset=1")).json()[
                "sessions"
            ] == []
            assert (await client.get("/api/replay/report?recent=2001")).status_code == 422
            assert (
                await client.get("/api/replay/draft?session_id=claude:fixture-hidden&seq=0")
            ).status_code == 404
            draft = await client.get("/api/replay/draft?session_id=codex:fixture-tests&seq=2")
            assert draft.headers["cache-control"] == "no-store"
            assert draft.json()["prompt"] == "Make the unit tests pass."
            assert (await client.get("/api/replay/runs")).json() == {"runs": []}
            assert (await client.get("/api/replay/runs/unknown")).status_code == 404
            assert (await client.post("/api/replay/runs")).status_code == 405
            assert not (tmp_path / "agent-replay").exists()
            assert (await client.get("/api/status")).status_code == 200

    asyncio.run(check())
