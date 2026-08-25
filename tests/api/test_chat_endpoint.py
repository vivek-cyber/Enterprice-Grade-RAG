"""Tests for the /api/chat endpoint's contract and error handling."""

from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from rag_app.api.app import create_app
from rag_app.api.config import ApiSettings
from tests.api.conftest_helpers import CANNED_REPLY, FakeRunner, make_chunk


def build_client(runner: FakeRunner | None = None) -> TestClient:
    # TestClient outside a `with` block never runs the lifespan, which is what
    # keeps these tests off Qdrant and off the embedding model -- the runner is
    # injected directly instead of being built at startup.
    app = create_app(ApiSettings(warm_up_on_start=False))
    app.state.agent = runner
    app.state.ready = runner is not None
    return TestClient(app)


class ChatResponseShapeTests(unittest.TestCase):
    def test_returns_reply_source_and_documents(self) -> None:
        client = build_client(FakeRunner())

        response = client.post("/api/chat", json={"message": "how do cron jobs work"})

        self.assertEqual(200, response.status_code)
        body = response.json()
        self.assertEqual(CANNED_REPLY, body["reply"])
        self.assertEqual("rag", body["source"])
        self.assertEqual(1, body["turn"])
        self.assertTrue(body["session_id"])
        self.assertEqual(1, len(body["documents"]))

    def test_source_path_is_relative_to_the_repo(self) -> None:
        client = build_client(FakeRunner())

        body = client.post("/api/chat", json={"message": "hi"}).json()

        document = body["documents"][0]
        self.assertEqual("DATA/true_data/cronjobs.docx", document["source_path"])
        self.assertEqual("cronjobs.docx", document["source_name"])
        self.assertEqual(".docx", document["source_type"])

    def test_conversational_turn_has_no_documents(self) -> None:
        client = build_client(FakeRunner(source="llm", documents=[]))

        body = client.post("/api/chat", json={"message": "hello"}).json()

        self.assertEqual("llm", body["source"])
        self.assertEqual([], body["documents"])

    def test_documents_keep_their_rank_order(self) -> None:
        chunks = [make_chunk(rank=1, score=0.71), make_chunk(rank=2, score=0.64)]
        client = build_client(FakeRunner(documents=chunks))

        body = client.post("/api/chat", json={"message": "hi"}).json()

        self.assertEqual([1, 2], [d["rank"] for d in body["documents"]])
        self.assertEqual([0.71, 0.64], [d["score"] for d in body["documents"]])


class ChatSessionTests(unittest.TestCase):
    def test_history_accumulates_across_turns_in_one_session(self) -> None:
        runner = FakeRunner()
        client = build_client(runner)

        first = client.post("/api/chat", json={"message": "first"}).json()
        second = client.post(
            "/api/chat",
            json={"message": "second", "session_id": first["session_id"]},
        ).json()

        self.assertEqual(first["session_id"], second["session_id"])
        self.assertEqual(2, second["turn"])
        # The second turn saw the human + AI messages the first one appended.
        self.assertEqual([("first", 0), ("second", 2)], runner.calls)

    def test_unknown_session_is_rejected_rather_than_recreated(self) -> None:
        client = build_client(FakeRunner())

        response = client.post(
            "/api/chat", json={"message": "hi", "session_id": "does-not-exist"}
        )

        self.assertEqual(404, response.status_code)
        self.assertEqual("session_not_found", response.json()["detail"]["code"])


class ChatErrorTests(unittest.TestCase):
    def test_empty_message_is_rejected_by_validation(self) -> None:
        client = build_client(FakeRunner())

        self.assertEqual(
            422, client.post("/api/chat", json={"message": ""}).status_code
        )

    def test_missing_agent_reports_not_ready(self) -> None:
        client = build_client(None)

        response = client.post("/api/chat", json={"message": "hi"})

        self.assertEqual(503, response.status_code)
        self.assertEqual("agent_not_ready", response.json()["detail"]["code"])

    def test_agent_failure_leaves_history_untouched(self) -> None:
        runner = FakeRunner(raises=RuntimeError("groq is down"))
        client = build_client(runner)
        session_id = client.post("/api/sessions").json()["session_id"]

        response = client.post(
            "/api/chat", json={"message": "hi", "session_id": session_id}
        )

        self.assertEqual(502, response.status_code)
        self.assertEqual("agent_failed", response.json()["detail"]["code"])
        store = client.app.state.sessions
        self.assertEqual(0, store.get(session_id).turns)
        self.assertEqual([], store.get(session_id).chat_history)


class SessionEndpointTests(unittest.TestCase):
    def test_create_and_delete_a_session(self) -> None:
        client = build_client(FakeRunner())

        created = client.post("/api/sessions")
        self.assertEqual(201, created.status_code)
        session_id = created.json()["session_id"]

        self.assertEqual(204, client.delete(f"/api/sessions/{session_id}").status_code)
        # Deleting twice is a no-op, not an error.
        self.assertEqual(204, client.delete(f"/api/sessions/{session_id}").status_code)

        follow_up = client.post(
            "/api/chat", json={"message": "hi", "session_id": session_id}
        )
        self.assertEqual(404, follow_up.status_code)


class HealthTests(unittest.TestCase):
    def test_reports_ready_and_the_configured_collection(self) -> None:
        client = build_client(FakeRunner())

        body = client.get("/api/health").json()

        self.assertEqual("ok", body["status"])
        self.assertTrue(body["ready"])
        self.assertEqual("rag_documents", body["collection"])

    def test_reports_starting_before_the_agent_is_built(self) -> None:
        client = build_client(None)

        body = client.get("/api/health").json()

        self.assertEqual("starting", body["status"])
        self.assertFalse(body["ready"])
