from __future__ import annotations

import os
import unittest
from datetime import UTC, datetime, timedelta
from unittest.mock import patch
from uuid import uuid4

from sqlalchemy import insert, select, text, update
from sqlalchemy.ext.asyncio import create_async_engine

from universal_memory import (
    Conversation,
    Event,
    Lane,
    MemoryError,
    MemoryStore,
    Node,
    OpenInput,
    Record,
    SearchInput,
    TailscaleSubmission,
    normalize_event,
)
from universal_memory.policy import (
    ARCHIVE_GENERATION,
    NODE_HARD_BYTES,
    RESULT_BYTES,
    TOOL_OMISSION_MARKER,
    encoded_size,
)
from universal_memory.schema import install_guards, memory_state, metadata
from universal_memory.types import Occurrence, Provenance


@unittest.skipUnless(
    os.getenv("MEMORY_TEST_DATABASE_URL"), "isolated postgres required"
)
class Completion(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.engine = create_async_engine(os.environ["MEMORY_TEST_DATABASE_URL"])
        async with self.engine.begin() as connection:
            await connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            await connection.run_sync(metadata.drop_all)
            await connection.run_sync(metadata.create_all)
            await connection.execute(insert(memory_state).values(id=1))
            await install_guards(connection)
        self.store = MemoryStore(self.engine)

    async def asyncTearDown(self) -> None:
        await self.engine.dispose()

    async def test_tailscale_note_replay_and_read(self) -> None:
        submission = TailscaleSubmission(
            principal="ts-node:stable",
            label="agy-personal",
            submission_id=uuid4(),
            native_conversation_id="thread",
        )
        async with self.engine.begin() as connection:
            receipt = await self.store.append_note(connection, "pilot", submission)
        other = submission.model_copy(update={"native_conversation_id": None})
        async with self.engine.begin() as connection:
            for save in (self.store.append_note, self.store.recover_note):
                self.assertEqual(await save(connection, "pilot", submission), receipt)
                with self.assertRaisesRegex(MemoryError, "^submission_conflict$"):
                    await save(connection, "changed", submission)
                with self.assertRaisesRegex(MemoryError, "^submission_conflict$"):
                    await save(connection, "pilot", other)
        self.assertEqual(await self.store.cutoff(), 1)
        found = await self.store.search(
            SearchInput(query="pilot"), [1.0] + [0.0] * 1535
        )
        (hit,) = found.records
        self.assertEqual(hit.id, receipt.id)
        opened = await self.store.open(OpenInput(identities=(hit.reference,)))
        (original,) = opened.records
        assert original.kind == "note"
        self.assertEqual(
            original.provenance,
            Provenance(
                machine=submission.principal,
                account=submission.label,
                native_conversation_id="thread",
                created_at=receipt.created_at,
                agent_submission=submission,
            ),
        )
        self.assertEqual(hit.provenance, original.provenance)

    async def append_notes(self, sizes: list[int]) -> None:
        async with self.engine.begin() as connection:
            for size in sizes:
                await self.store.append_note(
                    connection,
                    "x" * size,
                    TailscaleSubmission(
                        principal="ts-node:a", label="jarvis", submission_id=uuid4()
                    ),
                )

    async def test_legacy_error_is_due_and_counts_as_one_failure(self) -> None:
        await self.append_notes([1_200, 1_200])
        leaves = await self.store.next_compaction()
        assert leaves is not None
        self.assertEqual(len(leaves.copies), 2)
        async with self.engine.begin() as connection:
            await self.store.complete_compaction(connection, leaves, ())

        error = select(memory_state.c.compaction_error)
        for start in (52978, 0):
            legacy = {"code": "inference_failed", "count": 2, "start": start}
            async with self.engine.begin() as connection:
                await connection.execute(
                    update(memory_state).values(compaction_error=legacy)
                )
            batch = await MemoryStore(self.engine).next_compaction()
            assert batch is not None
            self.assertEqual([(t.start, t.count) for t in batch.tasks], [(0, 2)])
            async with self.engine.begin() as connection:
                recorded = await connection.scalar(error)
                self.assertEqual(recorded, legacy)
                assert recorded is not None
                self.assertIsNone(recorded.get("retry_after"))
                await self.store.park_compaction(connection, batch.tasks[0])
                parked = await connection.scalar(error)
                assert parked is not None
                self.assertEqual(parked["attempts"], 2)

    async def test_compaction_backoff(self) -> None:
        await self.append_notes([NODE_HARD_BYTES])
        batch = await self.store.next_compaction()
        assert batch is not None
        (task,) = batch.tasks
        error = memory_state.c.compaction_error
        now = datetime(2026, 12, 15, tzinfo=UTC)
        with patch("universal_memory.tree.datetime", wraps=datetime) as clock:
            for attempts, delay in enumerate((5, 10, 20, 40, 60, 60), 1):
                clock.now.return_value = now
                now += timedelta(minutes=delay)
                expected = {
                    "start": task.start,
                    "count": task.count,
                    "attempts": attempts,
                    "retry_after": now.isoformat(),
                }
                async with self.engine.begin() as connection:
                    await self.store.park_compaction(connection, task)
                    self.assertEqual(await connection.scalar(select(error)), expected)
                clock.now.return_value = now - timedelta(microseconds=1)
                self.assertIsNone(await self.store.next_compaction())
                clock.now.return_value = now
                self.assertEqual(await self.store.next_compaction(), batch)

    async def test_only_exact_completion_clears_compaction_error(self) -> None:
        await self.append_notes([1_200] * 16 + [NODE_HARD_BYTES])
        batch = await self.store.next_compaction()
        assert batch is not None
        self.assertEqual(len(batch.copies), 16)
        (task,) = batch.tasks
        self.assertEqual((task.start, task.count), (16, 1))
        error = memory_state.c.compaction_error
        async with self.engine.begin() as connection:
            await self.store.park_compaction(connection, task)
            parked = await connection.scalar(select(error))
            assert parked is not None
            await self.store.complete_compaction(
                connection, batch.model_copy(update={"tasks": ()}), ()
            )
            self.assertEqual(await connection.scalar(select(error)), parked)

        with patch("universal_memory.tree.datetime", wraps=datetime) as clock:
            clock.now.return_value = datetime.fromisoformat(parked["retry_after"])
            parents = await self.store.next_compaction()
            assert parents is not None
            self.assertEqual(
                [(item.start, item.count) for item in parents.tasks],
                [(start, 2) for start in range(0, 16, 2)],
            )
            results = tuple(
                Node(start=item.start, count=item.count, text="parent")
                for item in parents.tasks
            )
            async with self.engine.begin() as connection:
                await self.store.complete_compaction(connection, parents, results)
                self.assertEqual(await connection.scalar(select(error)), parked)

            retry = await self.store.next_compaction()
            assert retry is not None
            self.assertEqual(retry.tasks, (task,))
            async with self.engine.begin() as connection:
                summary = Node(start=task.start, count=task.count, text=" summary ")
                await self.store.complete_compaction(connection, retry, (summary,))
                self.assertTrue(await connection.scalar(select(error.is_(None))))
        view = await self.store.ready_view()
        self.assertEqual(view.nodes[-1], Node(start=16, count=1, text="summary"))

    async def test_orientation_recovers_retained_originals_and_late_history(
        self,
    ) -> None:
        now = datetime(2026, 11, 17, tzinfo=UTC)
        lane = Lane(machine="desktop", account="codex-work", provider="codex")
        context = "context " * (NODE_HARD_BYTES // len("context ") + 1)
        correction = Event(
            native_event_id="correction",
            native_digest="correction-digest",
            role="owner",
            kind="text",
            attributes={"secret_omissions": 0},
            text="correction: use cobalt for the project. " + context,
            occurred_at=now,
        )
        raw_tool_text = (
            "retained beginning "
            + "甲乙丙丁 " * 5_000
            + "unretained-middle-sentinel"
            + "甲乙丙丁 " * 5_000
            + " retained ending"
        )
        tool = normalize_event(
            {
                "native_event_id": "tool",
                "native_digest": "complete-native-tool-digest",
                "role": "tool",
                "kind": "tool_result",
                "attributes": {"native_call_id": "call", "outcome": "ok"},
                "text": raw_tool_text,
                "occurred_at": now,
            }
        )
        old_decision = correction.model_copy(
            update={
                "native_event_id": "old-decision",
                "native_digest": "old-decision-digest",
                "text": "use amber for the project. " + context,
                "occurred_at": now - timedelta(days=7),
            }
        )
        async with self.engine.begin() as connection:
            await self.store.activate_lane(connection, lane, (), now)
            main_lane = Lane(machine="devbox", account="jarvis", provider="jarvis")
            await self.store.activate_lane(connection, main_lane, (), now)
            (current,) = await self.store.sync_conversations(
                connection, main_lane, (Conversation(native_id="current"),), now, True
            )
            (late,) = await self.store.sync_conversations(
                connection,
                lane,
                (Conversation(native_id="late"),),
                now,
                True,
            )
            await self.store.append_main_events(
                connection, current.id, (correction, tool)
            )
            await self.store.append_occurrences(
                connection,
                lane,
                late.id,
                None,
                None,
                None,
                (
                    Occurrence(
                        native_event_id=old_decision.native_event_id,
                        native_digest=old_decision.native_digest,
                        capture_digest="f" * 64,
                        records=(old_decision,),
                    ),
                ),
                True,
                now + timedelta(hours=1),
                expected_capture_generation=late.capture_generation,
            )
        while batch := await self.store.next_compaction():
            async with self.engine.begin() as connection:
                await self.store.complete_compaction(
                    connection,
                    batch,
                    tuple(
                        Node(
                            start=task.start,
                            count=task.count,
                            text="project discussion and output",
                        )
                        for task in batch.tasks
                    ),
                )

        view = await self.store.view()
        self.assertIsNone(view.cursor)
        self.assertEqual(view.through, view.admitted_through)
        self.assertNotIn("cobalt", " ".join(node.text for node in view.nodes))
        # The supplied view routes to a source part, not a complete native event.
        node = next(node for node in view.nodes if node.start == 1)
        zoomed = await self.store.zoom(
            node.start, node.count, generation=view.generation
        )
        assert zoomed.record is not None and zoomed.full_event is not None
        self.assertEqual(zoomed.record.native_event_id, "tool")
        self.assertNotEqual(zoomed.record.text, tool.text)
        records: list[Record] = []
        cursor = None
        pages = 0
        while True:
            page = await self.store.open(
                OpenInput(event=zoomed.full_event, cursor=cursor)
            )
            pages += 1
            self.assertLessEqual(
                encoded_size(page.model_dump(mode="json")), RESULT_BYTES
            )
            for record in page.records:
                assert record.kind != "missing"
                records.append(record)
            part_count = records[0].part_count
            assert part_count is not None
            self.assertEqual(page.remaining, part_count - len(records))
            cursor = page.cursor
            if cursor is None:
                break
            self.assertRegex(cursor, r"^[0-9a-f]{64}:[0-9]+:[0-9]+$")
        self.assertGreater(pages, 1)
        self.assertEqual([record.part for record in records], list(range(len(records))))
        self.assertEqual("".join(record.text for record in records), tool.text)
        self.assertIn(TOOL_OMISSION_MARKER, tool.text)
        self.assertNotIn("unretained-middle-sentinel", tool.text)
        self.assertTrue(tool.text.startswith("retained beginning"))
        self.assertTrue(tool.text.endswith("retained ending"))
        for record in records:
            assert record.kind == "tool_result"
            self.assertFalse(record.clipped)
            self.assertEqual(record.native_digest, tool.native_digest)
            self.assertEqual(record.provenance.conversation_id, current.id)
            self.assertEqual(
                record.attributes.omitted_characters,
                len(raw_tool_text) - len(tool.text) + len(TOOL_OMISSION_MARKER),
            )

        found = await self.store.search(
            SearchInput(query="cobalt"), [1.0] + [0.0] * 1535
        )
        self.assertGreater(found.lexical_candidates, 0)
        opened = await self.store.open(
            OpenInput(identities=(found.records[0].reference,))
        )
        original = opened.records[0]
        assert original.kind == "text"
        self.assertEqual(original.role, "owner")
        self.assertEqual(original.text, correction.text)
        self.assertEqual(original.provenance.occurred_at, now)
        late_date = await self.store.date(
            view.through - 1, generation=ARCHIVE_GENERATION
        )
        self.assertEqual(late_date.occurred_at, now - timedelta(days=7))
        assert original.provenance.received_at is not None
        self.assertGreaterEqual(late_date.received_at, original.provenance.received_at)
        late_zoom = await self.store.zoom(
            view.through - 1, 1, generation=ARCHIVE_GENERATION
        )
        assert late_zoom.record is not None
        self.assertEqual(late_zoom.record.text, old_decision.text)
        self.assertEqual(late_zoom.record.provenance.machine, "desktop")
        self.assertEqual(late_date.received_at, late_zoom.record.provenance.received_at)
