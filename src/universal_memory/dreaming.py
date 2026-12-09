from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import cast
from uuid import uuid4

from pydantic import JsonValue
from sqlalchemy import func, insert, literal, select, union_all, update
from sqlalchemy.ext.asyncio import AsyncConnection

from . import graph
from .archive import lock_state
from .graph import ViewSize
from .policy import (
    ARCHIVE_GENERATION,
    DREAM_RESULT_BYTES,
    DREAM_SAMPLE_BYTES,
    DREAM_SEED_BYTES,
    MemoryError,
    encoded_size,
    validate_note,
)
from .retrieval import visible
from .schema import (
    RECORD_TABLES,
    conversational_text,
    memory_leaf,
    memory_log,
    memory_state,
    source_record,
)
from .types import (
    ArchiveGeneration,
    ChatRef,
    DreamInput,
    DreamReference,
    DreamResult,
    Node,
    NoteReceipt,
    RecordReference,
    Reference,
    Sample,
)


def render_lines(nodes: Sequence[Node]) -> str:
    from llm_tools import prompt_json_text

    lines: list[str] = []
    for line in nodes:
        body = line.text
        if line.activity is not None:
            date = "receipt time" if line.activity.receipt else "source time"
            body = (
                f"frozen coverage: {line.count} retained parts, latest {date} "
                f"{line.activity.at.isoformat()}\n{body}"
            )
        lines.append(f"{line.node.model_dump_json()}|{prompt_json_text(body)}")
    return "\n".join(lines)


def _original_reference(node: Node) -> DreamReference:
    if node.activity is not None or isinstance(node.node, ChatRef):
        raise MemoryError("source_conflict")
    return node.node


def render_dream_view(
    nodes: Sequence[Node], start: int, end: int, *, generation: ArchiveGeneration = 2
) -> str:
    return (
        f"new historical evidence\n{render_lines(nodes)}\n"
        f"eligible ledger interval [{start},{end}), generation={generation}"
    )


async def dream_input(
    connection: AsyncConnection, cutoff: int, view_size: ViewSize
) -> DreamInput:
    from llm_tools import prompt_json_text

    state = (await connection.execute(select(memory_state))).mappings().one()
    start = cast(int, state["dream_through"])
    if type(cutoff) is not int or not start <= cutoff <= state["leaf_count"]:
        raise MemoryError("invalid_input")
    end = min(cutoff, cast(int, state["view_through"]))
    if end <= start:
        return DreamInput(
            generation=ARCHIVE_GENERATION,
            seed_start=start,
            seed_end=start,
            cutoff=cutoff,
            nodes=(),
            sample=(),
            references=(),
        )
    revision = await graph.graph_revision(connection)
    # A nonadjacent pair may straddle either boundary. Reproject the whole
    # shortened interval so its checkpoint can never skip an original.
    while True:
        rows = await graph.graph_frontier(
            connection,
            start=start,
            cutoff=end,
            revision=revision,
            exclude_syntheses=True,
        )
        accepted = [Node.from_graph(row) for row in rows]
        if view_size(render_dream_view(accepted, start, end)) <= DREAM_SEED_BYTES:
            break
        if end == start + 1:
            raise MemoryError("unavailable")
        end = start + max(1, (end - start) // 2)
    references: list[DreamReference] = [_original_reference(item) for item in accepted]
    # One ticket per conversational original, regardless of its part count.
    originals = (
        select(
            literal("source_record").label("store"),
            source_record.c.id.label("id"),
            memory_leaf.c.position.label("position"),
        )
        .join(memory_leaf, memory_leaf.c.source_record_id == source_record.c.id)
        .where(
            conversational_text,
            source_record.c.part == 0,
            memory_leaf.c.position + source_record.c.part_count <= start,
        )
    )
    notes = (
        select(
            literal("memory_log").label("store"),
            memory_log.c.id.label("id"),
            memory_leaf.c.position.label("position"),
        )
        .join(memory_leaf, memory_leaf.c.note_id == memory_log.c.id)
        .where(
            memory_log.c.synthesis.is_(None),
            memory_log.c.agent_submission.is_not(None),
            memory_leaf.c.position < start,
        )
    )
    candidates = union_all(originals, notes).subquery()
    selected = (
        (await connection.execute(select(candidates).order_by(func.random()).limit(4)))
        .mappings()
        .all()
    )
    sample: list[dict[str, JsonValue]] = []
    for choice in selected:
        position = cast(int, choice["position"])
        count = 1
        if choice["store"] == "source_record":
            count = int(
                await connection.scalar(
                    select(source_record.c.part_count).where(
                        source_record.c.id == choice["id"]
                    )
                )
                or 1
            )
        represented = [
            Node.from_graph(row)
            for row in await graph.graph_frontier(
                connection,
                start=position,
                cutoff=position + count,
                revision=revision,
            )
        ]
        preview: list[Node] = []
        for item in represented:
            proposed: dict[str, JsonValue] = {
                "store": choice["store"],
                "id": str(choice["id"]),
                "nodes": [value.model_dump(mode="json") for value in [*preview, item]],
                "partial_coverage": len(preview) + 1 < len(represented),
            }
            if view_size(prompt_json_text([*sample, proposed])) > DREAM_SAMPLE_BYTES:
                break
            preview.append(item)
        if preview:
            sample.append(
                {
                    "store": choice["store"],
                    "id": str(choice["id"]),
                    "nodes": [item.model_dump(mode="json") for item in preview],
                    "partial_coverage": len(preview) != len(represented),
                }
            )
            references.append(RecordReference(store=choice["store"], id=choice["id"]))
            references.extend(_original_reference(item) for item in preview)
    return DreamInput(
        generation=ARCHIVE_GENERATION,
        seed_start=start,
        seed_end=end,
        cutoff=cutoff,
        nodes=tuple(accepted),
        sample=tuple(Sample.model_validate_json(json.dumps(item)) for item in sample),
        references=tuple(dict.fromkeys(references)),
    )


async def complete_dream(
    connection: AsyncConnection,
    seed: DreamInput,
    result: DreamResult,
    allowed_references: Sequence[Reference],
) -> tuple[NoteReceipt, ...]:
    if seed.generation != ARCHIVE_GENERATION:
        raise MemoryError("retired_range")
    if encoded_size(result.model_dump(mode="json")) > DREAM_RESULT_BYTES or (
        not seed.nodes and result.notes
    ):
        raise MemoryError("invalid_input")
    available = set(seed.references) | set(allowed_references)
    for note in result.notes:
        validate_note(note.text)
        if len(set(note.references)) != len(note.references):
            raise MemoryError("invalid_input")
        for reference in note.references:
            if reference not in available:
                raise MemoryError("invalid_input")
            if reference.kind == "leaf" and reference.position >= seed.cutoff:
                raise MemoryError("invalid_input")
            if (
                reference.kind == "parent"
                and await graph.graph_node(
                    connection,
                    reference.id,
                    cutoff=seed.cutoff,
                    revision=await graph.graph_revision(connection),
                )
                is None
            ):
                raise MemoryError("invalid_input")
    state = await lock_state(connection)
    if state["dream_through"] != seed.seed_start:
        raise MemoryError("stale_checkpoint")
    if not seed.seed_start <= seed.seed_end <= seed.cutoff <= state["leaf_count"]:
        raise MemoryError("invalid_input")
    for reference in dict.fromkeys(
        item for note in result.notes for item in note.references
    ):
        if reference.kind == "record":
            table = RECORD_TABLES[reference.store]
            existing = await connection.scalar(
                select(table.c.id).where(
                    table.c.id == reference.id, visible(reference.store, seed.cutoff)
                )
            )
            if existing is None:
                raise MemoryError("invalid_input")
    receipts: list[NoteReceipt] = []
    position = cast(int, state["leaf_count"])
    for note in result.notes:
        identifier = uuid4()
        created_at = await connection.scalar(
            insert(memory_log)
            .values(
                id=identifier,
                text=note.text,
                synthesis={
                    "generation": ARCHIVE_GENERATION,
                    "seed_start": seed.seed_start,
                    "seed_end": seed.seed_end,
                    "references": [
                        item.model_dump(mode="json") for item in note.references
                    ],
                },
            )
            .returning(memory_log.c.created_at)
        )
        await connection.execute(
            insert(memory_leaf).values(position=position, note_id=identifier)
        )
        position += 1
        receipts.append(
            NoteReceipt(
                id=identifier,
                created_at=cast(datetime, created_at),
                native_conversation_id=None,
            )
        )
    await connection.execute(
        update(memory_state)
        .where(memory_state.c.id == 1)
        .values(leaf_count=position, dream_through=seed.seed_end)
    )
    return tuple(receipts)


async def claim_nightly(
    connection: AsyncConnection,
    occurrence: datetime,
    attempted_at: datetime | None = None,
) -> bool:
    attempted = attempted_at or datetime.now(UTC)
    if (
        occurrence.utcoffset() is None
        or attempted.utcoffset() is None
        or attempted < occurrence
    ):
        raise MemoryError("invalid_input")
    state = await lock_state(connection)
    previous = state["last_nightly_attempt_at"]
    if previous is not None and previous >= occurrence:
        return False
    await connection.execute(
        update(memory_state)
        .where(memory_state.c.id == 1)
        .values(last_nightly_attempt_at=attempted)
    )
    return True
