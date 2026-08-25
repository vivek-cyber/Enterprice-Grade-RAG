"""Tests for the in-memory conversation store's eviction and expiry."""

from __future__ import annotations

import time
import unittest

from langchain_core.messages import HumanMessage

from rag_app.api.sessions import SessionNotFoundError, SessionStore


class SessionStoreTests(unittest.TestCase):
    def test_created_sessions_have_unique_ids(self) -> None:
        store = SessionStore()

        ids = {store.create().id for _ in range(5)}

        self.assertEqual(5, len(ids))
        self.assertEqual(5, len(store))

    def test_get_returns_the_same_session_with_its_history(self) -> None:
        store = SessionStore()
        session = store.create()
        session.chat_history.append(HumanMessage("hi"))

        self.assertEqual(1, len(store.get(session.id).chat_history))

    def test_unknown_id_raises(self) -> None:
        store = SessionStore()

        with self.assertRaises(SessionNotFoundError):
            store.get("nope")

    def test_discard_of_an_unknown_id_is_a_no_op(self) -> None:
        store = SessionStore()

        store.discard("nope")

        self.assertEqual(0, len(store))

    def test_oldest_session_is_evicted_past_the_cap(self) -> None:
        store = SessionStore(max_sessions=2)
        first = store.create()
        second = store.create()
        third = store.create()

        with self.assertRaises(SessionNotFoundError):
            store.get(first.id)
        self.assertEqual(second.id, store.get(second.id).id)
        self.assertEqual(third.id, store.get(third.id).id)

    def test_recently_used_session_survives_eviction(self) -> None:
        store = SessionStore(max_sessions=2)
        first = store.create()
        second = store.create()
        store.get(first.id)  # first is now the most recently used

        third = store.create()

        self.assertEqual(first.id, store.get(first.id).id)
        with self.assertRaises(SessionNotFoundError):
            store.get(second.id)

    def test_session_expires_once_idle_past_the_ttl(self) -> None:
        store = SessionStore(ttl_seconds=60)
        session = store.create()
        # Age the session rather than patching the clock: last_used_at is
        # what the sweep actually reads, and Session's default_factory holds
        # a direct reference to time.monotonic that a patch can't reach.
        session.last_used_at = time.monotonic() - 61

        with self.assertRaises(SessionNotFoundError):
            store.get(session.id)

    def test_session_just_inside_the_ttl_survives(self) -> None:
        store = SessionStore(ttl_seconds=60)
        session = store.create()
        session.last_used_at = time.monotonic() - 30

        self.assertEqual(session.id, store.get(session.id).id)

    def test_ttl_of_zero_disables_expiry(self) -> None:
        store = SessionStore(ttl_seconds=0)
        session = store.create()
        session.last_used_at = time.monotonic() - 9_999

        self.assertEqual(session.id, store.get(session.id).id)
