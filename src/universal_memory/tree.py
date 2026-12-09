from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from typing import Literal, TypedDict, cast
from uuid import UUID, uuid4

from sqlalchemy import (
    BigInteger,
    and_,
    delete,
    exists,
    func,
    insert,
    literal,
    or_,
    select,
    update,
)
from sqlalchemy import (
    text as sql,
)
from sqlalchemy.engine import RowMapping
from sqlalchemy.ext.asyncio import AsyncConnection

from .archive import lock_state
from .graph import (
    ChatSnapshot,
    OrdinaryBlock,
    SingleSource,
    chat_member,
    compaction_context,
    fixed_sibling,
    graph_entry,
    latest_chat_snapshot,
    native_blocks,
    pairable,
    parent_origin,
    preceding_group,
    semantic_peers,
)
from .graph import (
    GraphNode as GraphNode,
)
from .graph import (
    ViewSize as ViewSize,
)
from .graph import (
    graph_children as graph_children,
)
from .graph import (
    graph_edges as graph_edges,
)
from .graph import (
    graph_frontier as graph_frontier,
)
from .graph import (
    graph_frontier_ids as graph_frontier_ids,
)
from .graph import (
    graph_node as graph_node,
)
from .graph import (
    graph_nodes as graph_nodes,
)
from .graph import (
    graph_revision as graph_revision,
)
from .policy import (
    COMPACTION_BATCH_SIZE,
    COMPACTION_CALLS,
    COMPACTION_READY_WINDOW,
    COMPACTION_RETRY_SECONDS,
    EMBEDDING_BATCH_SIZE,
    NODE_HARD_BYTES,
    PAIR_SEARCH_CALLS,
    MemoryError,
    bounded_text,
    canonical_json,
    clip_utf8,
    encoded_size,
    utf8_size,
    validate_embedding,
)
from .retrieval import (
    ResultSize,
    pair_candidate,
    pair_embedding_parked,
    preceding_speech,
    search_pair_nodes,
)
from .schema import (
    memory_compaction_work,
    memory_leaf,
    memory_log,
    memory_node,
    memory_node_child,
    memory_state,
    source_conversation,
    source_record,
)
from .types import (
    PairSearchCandidate,
    PairSearchInput,
    PairSearchResult,
    RecordReference,
)

WORK_LEASE_SECONDS = 360


@dataclass(frozen=True, slots=True)
class _WorkInput:
    work_id: int
    source: str
    children: tuple[GraphNode, ...]
    context: str
    context_through: int
    input_digest: str
    claim: UUID
    attempts: int
    diagnostic: str | None


@dataclass(frozen=True, slots=True)
class CompressionTask(_WorkInput):
    kind: Literal["leaf", "snapshot", "merge"]
    publish_cutoff: int | None
    fixed: bool


@dataclass(frozen=True, slots=True)
class ChoiceTask(_WorkInput):
    preferred: PairSearchCandidate | None
    may_abstain_without_search: bool
    kind: Literal["select"] = "select"


type WorkTask = ChoiceTask | CompressionTask


class _SearchReceipt(TypedDict):
    query_sha256: str
    ids: list[str]
    retryable_missing: int
    parked: int
    model: str


def _issued_ids(preferred: str | None, reads: Sequence[_SearchReceipt]) -> set[str]:
    ids = {id for read in reads for id in read["ids"]}
    if preferred is not None:
        ids.add(preferred)
    return ids


@dataclass(frozen=True, slots=True)
class WorkBatch:
    tasks: tuple[WorkTask, ...]
    copies: tuple[CompressionTask, ...]
    progressed: bool = False

    @property
    def context(self) -> str:
        return self.tasks[0].context if self.tasks else ""

    @property
    def context_through(self) -> int:
        return self.tasks[0].context_through if self.tasks else 0


@dataclass(frozen=True, slots=True)
class NodeEmbeddingTask:
    work_id: int
    node_id: int
    text: str
    model: str
    input_digest: str
    claim: UUID
    attempts: int


@dataclass(frozen=True, slots=True)
class NodeEmbeddingBatch:
    tasks: tuple[NodeEmbeddingTask, ...]
    reused: int


def _digest(packet: Mapping[str, object]) -> str:
    # IDs may occupy the full PostgreSQL bigint range. Keep them as strings in
    # canonical digest input rather than relying on interoperable JSON numbers.
    return sha256(canonical_json(dict(packet)).encode()).hexdigest()


def _lease(now: datetime) -> datetime:
    return now + timedelta(seconds=WORK_LEASE_SECONDS)


def _bound(total: int, cutoff: int | None) -> int:
    if cutoff is None:
        return total
    if type(cutoff) is not int or not 0 <= cutoff <= total:
        raise MemoryError("invalid_input")
    return cutoff


def _work_at_cutoff(cutoff: int):
    return or_(
        memory_compaction_work.c.leaf_position < cutoff,
        memory_compaction_work.c.snapshot_position < cutoff,
        memory_node.c.last_position < cutoff,
    )


def _compaction_at_cutoff(cutoff: int):
    packet = memory_compaction_work.c.packet
    return and_(
        _work_at_cutoff(cutoff),
        or_(
            packet.is_(None), packet["source_through"].astext.cast(BigInteger) <= cutoff
        ),
    )


async def _work_row(connection: AsyncConnection, work_id: int) -> RowMapping:
    row = (
        (
            await connection.execute(
                select(memory_compaction_work)
                .where(memory_compaction_work.c.id == work_id)
                .with_for_update()
            )
        )
        .mappings()
        .one_or_none()
    )
    if row is None:
        raise MemoryError("not_found")
    return row


async def _change_work(
    connection: AsyncConnection, work_id: int, **values: object
) -> None:
    await connection.execute(
        update(memory_compaction_work)
        .where(memory_compaction_work.c.id == work_id)
        .values(**values)
    )


async def _leaf_record(connection: AsyncConnection, position: int) -> RowMapping:
    row = (
        (
            await connection.execute(
                select(
                    memory_leaf.c.note_id,
                    memory_log.c.text.label("note_text"),
                    memory_log.c.agent_submission,
                    memory_log.c.synthesis,
                    memory_log.c.created_at,
                    source_record.c.id,
                    source_record.c.conversation_id,
                    source_record.c.sequence,
                    source_record.c.native_event_id,
                    source_record.c.part,
                    source_record.c.part_count,
                    source_record.c.role,
                    source_record.c.kind,
                    source_record.c.attributes,
                    source_record.c.text,
                    source_record.c.occurred_at,
                    source_record.c.received_at,
                    source_conversation.c.provider,
                    source_conversation.c.machine,
                    source_conversation.c.account,
                    source_conversation.c.native_id,
                )
                .select_from(
                    memory_leaf.outerjoin(
                        memory_log, memory_log.c.id == memory_leaf.c.note_id
                    )
                    .outerjoin(
                        source_record,
                        source_record.c.id == memory_leaf.c.source_record_id,
                    )
                    .outerjoin(
                        source_conversation,
                        source_conversation.c.id == source_record.c.conversation_id,
                    )
                )
                .where(memory_leaf.c.position == position)
            )
        )
        .mappings()
        .one_or_none()
    )
    if row is None:
        raise MemoryError("not_found")
    return row


def _render_leaf_source(row: RowMapping) -> str:
    if row["note_id"] is not None:
        provenance = row["agent_submission"] or {"dreamer": row["synthesis"]}
        return (
            f"note {row['note_id']}; {canonical_json(provenance)}; "
            f"created {cast(object, row['created_at'])}\n{row['note_text']}"
        )
    source = "/".join(
        str(value)
        for value in (row["provider"], row["machine"], row["account"])
        if value is not None
    )
    header = (
        f"source {row['id']}; {source}; "
        f"{row['role']}/{row['kind']}; native_conversation_id {row['native_id']}; "
        f"event {row['native_event_id']}; part {row['part']}/{row['part_count']}; "
        f"occurred {row['occurred_at']}; received {row['received_at']}"
    )
    attributes = cast(Mapping[str, object], row["attributes"])
    if isinstance(attributes.get("nexus"), dict):
        nexus = cast(dict[str, object], attributes["nexus"])
        attributes = {
            **attributes,
            "nexus": {
                name: value
                for name, value in nexus.items()
                if name
                not in {"capture_id", "export_seq", "envelope_sha256", "event_count"}
            },
        }
        if nexus["tool"] is not None:
            header += "; stored tool receipt"
    if (
        row["kind"] != "text"
        or attributes.get("inherited_origin") is not None
        or attributes.get("nexus") is not None
    ):
        header += "; " + canonical_json(attributes)
    return header + "\n" + cast(str, row["text"])


def _retained_words(record: RowMapping) -> str:
    body = cast(
        str, record["note_text"] if record["note_id"] is not None else record["text"]
    )
    # An exact copy also lets embedding reuse check the same bytes as the raw index.
    return body if body.strip() else ""


async def _discover_leaves(
    connection: AsyncConnection, state: RowMapping, cutoff: int
) -> bool:
    start = cast(int, state["leaf_scheduled_through"])
    stop = min(cutoff, start + COMPACTION_READY_WINDOW)
    if start >= stop:
        return False
    await connection.execute(
        sql("""
            WITH native_parts AS (
                SELECT l.position, r.conversation_id,
                    min(r.sequence) OVER (PARTITION BY r.conversation_id) AS first_seq,
                    row_number() OVER (
                        PARTITION BY r.conversation_id ORDER BY l.position
                    ) - 1 AS offset
                FROM memory_leaf l
                JOIN source_record r ON r.id = l.source_record_id
                JOIN source_conversation c ON c.id = r.conversation_id
                WHERE l.position >= :start AND l.position < :stop
                    AND c.provider IN ('codex', 'claude')
            ), bases AS (
                SELECT n.conversation_id, coalesce(previous.start_slot + 1, 0) AS base
                FROM native_parts n
                LEFT JOIN LATERAL (
                    SELECT w.start_slot
                    FROM source_record r
                    JOIN memory_leaf l ON l.source_record_id = r.id
                    JOIN memory_compaction_work w ON w.leaf_position = l.position
                    WHERE r.conversation_id = n.conversation_id
                        AND r.sequence < n.first_seq
                    ORDER BY r.sequence DESC LIMIT 1
                ) previous ON true
                WHERE n.offset = 0
            )
            INSERT INTO memory_compaction_work (kind, leaf_position, start_slot)
            SELECT 'leaf', l.position, b.base + n.offset
            FROM memory_leaf l
            LEFT JOIN native_parts n ON n.position = l.position
            LEFT JOIN bases b ON b.conversation_id = n.conversation_id
            WHERE l.position >= :start AND l.position < :stop
            ORDER BY l.position
            """),
        {"start": start, "stop": stop},
    )
    await connection.execute(
        update(memory_state)
        .where(memory_state.c.id == 1)
        .values(leaf_scheduled_through=stop)
    )
    return True


_UNPLANNED_CHAT_SNAPSHOTS = """
    WITH ends AS (
        SELECT DISTINCT ON (n.conversation_id)
            n.conversation_id, n.leaf_position AS position
        FROM memory_node n
        JOIN memory_leaf l ON l.position = n.leaf_position
        JOIN source_record r ON r.id = l.source_record_id
        WHERE n.start_slot IS NOT NULL AND n.leaf_position < :cutoff
            AND r.part + 1 = r.part_count
        ORDER BY n.conversation_id, n.start_slot DESC
    )
    SELECT e.position
    FROM ends e
    WHERE NOT EXISTS (
        SELECT 1 FROM memory_node_child WHERE chat_id = e.conversation_id
    ) AND NOT EXISTS (
        SELECT 1 FROM memory_compaction_work WHERE snapshot_position = e.position
    ) AND NOT EXISTS (
        SELECT 1 FROM memory_compaction_work w
        JOIN memory_node n ON n.leaf_position = w.snapshot_position
        WHERE w.kind = 'snapshot' AND w.state = 'pending'
            AND n.conversation_id = e.conversation_id
    ) AND NOT EXISTS (
        SELECT 1 FROM memory_compaction_work w
        JOIN memory_node n ON n.id = w.node_id
        WHERE w.kind = 'pair' AND w.state <> 'done'
            AND n.conversation_id = e.conversation_id
            AND n.start_slot IS NOT NULL AND n.last_position <= e.position
    )
"""


async def _discover_chat_snapshots(connection: AsyncConnection, cutoff: int) -> bool:
    queued = await connection.execute(
        sql(f"""
        INSERT INTO memory_compaction_work (kind, snapshot_position)
        SELECT 'snapshot', position FROM ({_UNPLANNED_CHAT_SNAPSHOTS}) due
        ORDER BY position
        ON CONFLICT (snapshot_position) DO NOTHING
        """),
        {"cutoff": cutoff},
    )
    return queued.rowcount > 0


async def _snapshot_input(
    connection: AsyncConnection, position: int, revision: int, role_revision: str
) -> dict[str, object]:
    node = memory_node.c
    end = (
        await connection.execute(
            select(node.conversation_id, node.start_slot, node.first_sequence).where(
                node.leaf_position == position, node.start_slot.is_not(None)
            )
        )
    ).one()
    count = cast(int, end.start_slot) + 1
    blocks = await native_blocks(
        connection, end.conversation_id, count, position + 1, revision
    )
    if sum(block.count for block in blocks) != count:
        raise MemoryError("source_conflict")
    initial, *remaining = blocks
    assert initial.origin is not None
    latest = max(
        blocks, key=lambda node: (node.activity_at, not node.activity_is_receipt)
    )
    packet: dict[str, object] = {
        "phase": "snapshot",
        "source": initial.text,
        "match_text": initial.match_text,
        "has_words": bool(initial.match_text),
        "children": cast(list[str], []),
        "context": f"whole-chat first block {initial.handle}",
        "context_through": str(position + 1),
        "source_through": str(position + 1),
        "chat_revision": str(revision),
        "chat_part_count": str(count),
        "chat_id": str(end.conversation_id),
        "chat_end_sequence": str(end.first_sequence),
        "chat_first_sequence": str(initial.origin.first_sequence),
        "chat_first_position": str(initial.first_position),
        "chat_activity_at": latest.activity_at.isoformat(),
        "chat_activity_is_receipt": latest.activity_is_receipt,
        "remaining": [str(block.id) for block in remaining],
        "role_revision": role_revision,
    }
    await _fold_snapshot(
        connection, packet, initial.text, initial.match_text, initial.handle
    )
    return packet


async def _fold_snapshot(
    connection: AsyncConnection,
    packet: dict[str, object],
    text: str,
    match_text: str,
    prior_handle: str,
) -> bool:
    remaining = cast(list[str], packet["remaining"])
    if not remaining:
        return False
    block = await graph_node(
        connection,
        int(remaining[0]),
        cutoff=int(cast(str, packet["source_through"])),
        revision=int(cast(str, packet["chat_revision"])),
    )
    if block is None:
        raise MemoryError("source_conflict")
    source = text + "\n" + block.text
    words = "\n".join(value for value in (match_text, block.match_text) if value)
    packet.update(
        source=source,
        context=f"{prior_handle}. following fixed block {block.handle}.",
        has_words=bool(words),
        match_text=words if utf8_size(source) <= NODE_HARD_BYTES else "",
        remaining=remaining[1:],
    )
    return True


async def _advance_ready(connection: AsyncConnection, state: RowMapping) -> None:
    start = cast(int, state["view_through"])
    stop = cast(int, state["leaf_scheduled_through"])
    first_gap = await connection.scalar(
        select(memory_leaf.c.position)
        .where(
            memory_leaf.c.position >= start,
            memory_leaf.c.position < stop,
            ~exists(
                select(memory_node.c.id).where(
                    memory_node.c.leaf_position == memory_leaf.c.position
                )
            ),
        )
        .order_by(memory_leaf.c.position)
        .limit(1)
    )
    through = stop if first_gap is None else int(first_gap)
    if through > start:
        await connection.execute(
            update(memory_state)
            .where(memory_state.c.id == 1)
            .values(view_through=through)
        )


async def _unconsumed(connection: AsyncConnection, ids: Sequence[int]) -> bool:
    return not bool(
        await connection.scalar(
            select(exists().where(memory_node_child.c.child_id.in_(ids)))
        )
    )


def _selection_digest(packet: Mapping[str, object]) -> str:
    return _digest(
        {
            key: value
            for key, value in packet.items()
            if key not in ("reads", "waiting_model")
        }
    )


def _task_digest(packet: Mapping[str, object]) -> str:
    return (
        _selection_digest(packet)
        if packet.get("phase") == "select"
        else _digest(packet)
    )


def _claimed_packet(
    row: RowMapping, claim: UUID, digest: str
) -> dict[str, object] | None:
    packet = cast(dict[str, object] | None, row["packet"])
    if (
        row["state"] == "pending"
        and row["claim"] == claim
        and packet is not None
        and _task_digest(packet) == digest
    ):
        return packet
    return None


async def _thread_context(
    connection: AsyncConnection, anchor: GraphNode, cutoff: int, revision: int
) -> tuple[str, PairSearchCandidate | None]:
    origin = anchor.origin
    if origin is None:
        return "", None
    record = source_record.c
    leaf = memory_leaf.c
    previous = (
        await connection.execute(
            select(record.id, leaf.position)
            .join(memory_leaf, leaf.source_record_id == record.id)
            .where(
                record.conversation_id == origin.conversation_id,
                record.sequence < origin.first_sequence,
                leaf.position < anchor.first_position,
            )
            .order_by(record.sequence.desc())
            .limit(1)
        )
    ).one_or_none()
    if previous is None:
        return "", None
    anchor_record = await connection.scalar(
        select(record.id).where(
            record.conversation_id == origin.conversation_id,
            record.sequence == origin.first_sequence,
        )
    )
    if anchor_record is None:
        raise MemoryError("source_conflict")
    preceding = await preceding_speech(
        connection,
        RecordReference(store="source_record", id=anchor_record),
        anchor.first_position + 1,
    )
    pieces = [
        canonical_json(
            {
                "role": row.role,
                "provider": row.provenance.provider,
                "occurred_at": row.provenance.occurred_at.isoformat()
                if row.provenance.occurred_at
                else None,
                "part": row.part,
                "part_count": row.part_count,
                "text": row.text,
                "clipped": row.clipped,
            }
        )
        for row in preceding
        if row.id != previous.id
    ]
    retained = _render_leaf_source(await _leaf_record(connection, previous.position))
    part = clip_utf8(retained, NODE_HARD_BYTES)
    pieces.append(
        canonical_json(
            {
                "preceding_part": part,
                "clipped": part != retained,
            }
        )
    )
    group = await preceding_group(
        connection, previous.position, anchor.first_position, revision
    )
    if group is None:
        return "\n".join(pieces), None
    candidate = (
        (
            await connection.execute(
                select(memory_node).where(
                    memory_node.c.id == group.id,
                    semantic_peers(anchor, cutoff, revision),
                )
            )
        )
        .mappings()
        .one_or_none()
    )
    if group.level > 0 and candidate is None:
        pieces.append(
            canonical_json({"containing_group": group.text, "clipped": False})
        )
    return "\n".join(pieces), None if candidate is None else pair_candidate(candidate)


async def _stage_selection(
    connection: AsyncConnection,
    row: RowMapping,
    *,
    cutoff: int,
    publish_cutoff: int | None,
    revision: int,
    anchor: GraphNode,
    role_revision: str,
    now: datetime,
) -> WorkTask | None:
    work_id = cast(int, row["id"])
    packet = cast(dict[str, object] | None, row["packet"])
    scope = str(publish_cutoff) if publish_cutoff is not None else None
    if (
        packet
        and packet["phase"] == "select"
        and packet["role_revision"] == role_revision
        and int(cast(str, packet["cutoff"])) <= cutoff
        and packet["publish_cutoff"] == scope
    ):
        preferred = cast(dict[str, object] | None, packet["preferred"])
        selected = (
            PairSearchCandidate.model_validate_json(canonical_json(preferred))
            if preferred is not None
            else None
        )
        attempts = cast(int, row["attempts"])
        diagnostic = cast(str | None, row["error"])
        model = packet.get("waiting_model")
        if model and await connection.scalar(
            select(
                exists(
                    select(memory_node.c.id).where(
                        semantic_peers(
                            anchor,
                            int(cast(str, packet["cutoff"])),
                            int(cast(str, packet["revision"])),
                        ),
                        ~pair_embedding_parked(),
                        or_(
                            memory_node.c.embedding.is_(None),
                            memory_node.c.embedding_model.is_distinct_from(model),
                        ),
                    )
                )
            )
        ):
            await _change_work(
                connection,
                work_id,
                due=now + timedelta(seconds=COMPACTION_RETRY_SECONDS),
            )
            return None
    else:
        eligible = semantic_peers(anchor, cutoff, revision)
        if not await connection.scalar(select(exists().where(eligible))):
            await _change_work(
                connection,
                work_id,
                state="done",
                claim=None,
                error=None,
                packet={"phase": "structural", "reason": "empty"},
            )
            return None
        context, selected = (
            await _thread_context(connection, anchor, cutoff, revision)
            if anchor.domain == "shared"
            else ("", None)
        )
        alternatives = selected is None or await connection.scalar(
            select(exists().where(eligible, memory_node.c.id != int(selected.id)))
        )
        packet = {
            "phase": "select",
            "source": anchor.text,
            "children": [str(anchor.id)],
            "context": context,
            "context_through": str(anchor.first_position),
            "preferred": selected.model_dump(mode="json") if selected else None,
            "may_abstain_without_search": not alternatives,
            "source_through": str(anchor.last_position + 1),
            "cutoff": str(cutoff),
            "revision": str(revision),
            "publish_cutoff": scope,
            "role_revision": role_revision,
        }
        attempts = 0
        diagnostic = None
    packet.pop("waiting_model", None)
    packet["reads"] = []
    claim = uuid4()
    await _change_work(
        connection,
        work_id,
        claim=claim,
        due=_lease(now),
        packet=packet,
        attempts=attempts,
        error=diagnostic,
    )
    return ChoiceTask(
        work_id,
        anchor.text,
        (anchor,),
        cast(str, packet["context"]),
        int(cast(str, packet["context_through"])),
        _selection_digest(packet),
        claim,
        attempts,
        diagnostic,
        selected,
        cast(bool, packet["may_abstain_without_search"]),
    )


async def search_pair(
    connection: AsyncConnection,
    work_id: int,
    claim: UUID,
    value: PairSearchInput,
    vector: Sequence[float],
    *,
    model: str,
    result_size: ResultSize = encoded_size,
) -> PairSearchResult:
    row = await _work_row(connection, work_id)
    packet = cast(dict[str, object] | None, row["packet"])
    if (
        row["kind"] != "pair"
        or row["state"] != "pending"
        or row["claim"] != claim
        or row["due"] <= datetime.now(UTC)
        or packet is None
        or packet.get("phase") != "select"
        or not model
    ):
        raise MemoryError("stale_checkpoint")
    anchor_id = cast(int, row["node_id"])
    cutoff = int(cast(str, packet["cutoff"]))
    revision = int(cast(str, packet["revision"]))
    anchor = await graph_node(connection, anchor_id, cutoff=cutoff, revision=revision)
    if anchor is None or not await _unconsumed(connection, (anchor_id,)):
        raise MemoryError("stale_checkpoint")
    reads = cast(list[_SearchReceipt], packet["reads"])
    if len(reads) >= PAIR_SEARCH_CALLS:
        raise MemoryError("invalid_input")
    preferred = cast(dict[str, str] | None, packet["preferred"])
    issued = _issued_ids(preferred["id"] if preferred else None, reads)
    result = await search_pair_nodes(
        connection,
        value,
        vector,
        semantic_peers(anchor, cutoff, revision),
        model,
        result_size,
        exclude_ids=tuple(int(id) for id in sorted(issued)),
    )
    reads.append(
        {
            "query_sha256": _digest(value.model_dump()),
            "ids": [node.id for node in result.nodes],
            "retryable_missing": result.retryable_missing_embeddings,
            "parked": result.parked_embeddings,
            "model": model,
        }
    )
    await _change_work(connection, work_id, packet=packet)
    return result


async def _merge_input(
    connection: AsyncConnection,
    children: tuple[GraphNode, ...],
    *,
    cutoff: int,
    publish_cutoff: str | None,
    ready: int,
    role_revision: str,
    view_size: ViewSize,
    decision: object,
) -> dict[str, object]:
    source = "\n".join(node.text for node in children)
    source_through = max(node.last_position for node in children) + 1
    context_through = min(source_through, ready)
    copying = utf8_size(source) <= NODE_HARD_BYTES
    matches = tuple(node.match_text for node in children if node.match_text)
    return {
        "phase": "merge",
        "source": source,
        "match_text": "\n".join(matches) if copying else "",
        "has_words": bool(matches),
        "children": [str(node.id) for node in children],
        "context": ""
        if copying
        else await compaction_context(connection, context_through, view_size),
        "context_through": str(context_through),
        "source_through": str(source_through),
        "cutoff": str(cutoff),
        "publish_cutoff": publish_cutoff,
        "role_revision": role_revision,
        "decision": decision,
    }


async def complete_pair_choice(
    connection: AsyncConnection,
    task: WorkTask,
    partner_id: int | None,
    *,
    merge_role_revision: str,
    view_size: ViewSize = utf8_size,
) -> Literal["selected", "abstained", "stale"]:
    if task.kind != "select" or (
        partner_id is not None and type(partner_id) is not int
    ):
        raise MemoryError("invalid_input")
    row = await _work_row(connection, task.work_id)
    packet = cast(dict[str, object] | None, row["packet"])
    partner = None if partner_id is None else str(partner_id)
    if packet is not None:
        decision = cast(dict[str, object] | None, packet.get("decision"))
        if (
            decision
            and decision.get("claim") == str(task.claim)
            and decision.get("input_digest") == task.input_digest
        ):
            if decision["partner"] != partner:
                raise MemoryError("invalid_input")
            return "abstained" if partner is None else "selected"
    packet = _claimed_packet(row, task.claim, task.input_digest)
    if packet is None or packet["phase"] != "select":
        return "stale"
    reads = cast(list[_SearchReceipt], packet["reads"])
    preferred = cast(dict[str, str] | None, packet["preferred"])
    preferred_id = preferred["id"] if preferred else None
    if partner is not None and partner not in _issued_ids(preferred_id, reads):
        raise MemoryError("invalid_input")
    if partner is None:
        if not reads and not packet["may_abstain_without_search"]:
            raise MemoryError("invalid_input")
        if reads and all(item["retryable_missing"] != 0 for item in reads):
            raise MemoryError("pair_search_pending_index")
    cutoff = int(cast(str, packet["cutoff"]))
    anchor_id = cast(int, row["node_id"])
    revision = int(cast(str, packet["revision"]))
    anchor = await graph_node(connection, anchor_id, cutoff=cutoff, revision=revision)
    if anchor is None:
        raise MemoryError("source_conflict")
    chosen = None
    if partner_id is not None:
        chosen = await graph_node(
            connection, partner_id, cutoff=cutoff, revision=revision
        )
        if (
            chosen is None
            or chosen.level != anchor.level
            or chosen.id >= anchor.id
            or chosen.domain != anchor.domain
            or anchor.domain == "ordinary"
            or (anchor.snapshot is not None and chosen.origin == anchor.origin)
        ):
            raise MemoryError("invalid_input")
    roots = (anchor.id,) if chosen is None else (anchor.id, chosen.id)
    if not await _unconsumed(connection, roots):
        await _change_work(
            connection,
            task.work_id,
            packet=None,
            claim=None,
            error=None,
            attempts=0,
            due=datetime.now(UTC),
        )
        return "stale"
    decision = {
        "kind": "model",
        "partner": partner,
        "preferred": preferred_id,
        "claim": str(task.claim),
        "input_digest": task.input_digest,
        "role_revision": packet["role_revision"],
        "reads": reads,
    }
    if chosen is None:
        await _change_work(
            connection,
            task.work_id,
            packet={"phase": "abstained", "decision": decision},
            state="done",
            claim=None,
            error=None,
        )
        return "abstained"
    children = tuple(
        sorted((anchor, chosen), key=lambda node: (node.first_position, node.id))
    )
    ready = int(await connection.scalar(select(memory_state.c.view_through)) or 0)
    merge = await _merge_input(
        connection,
        children,
        cutoff=cutoff,
        publish_cutoff=cast(str | None, packet["publish_cutoff"]),
        ready=ready,
        role_revision=merge_role_revision,
        view_size=view_size,
        decision=decision,
    )
    await _change_work(
        connection,
        task.work_id,
        packet=merge,
        claim=None,
        attempts=0,
        error=None,
        due=datetime.now(UTC),
    )
    return "selected"


async def _stage_work(
    connection: AsyncConnection,
    row: RowMapping,
    *,
    cutoff: int,
    publish_cutoff: int | None,
    ready: int,
    revision: int,
    role_revision: str,
    select_role_revision: str,
    view_size: ViewSize,
    now: datetime,
) -> WorkTask | None:
    id = cast(int, row["id"])
    packet = cast(dict[str, object] | None, row["packet"])
    previous = packet
    scope = str(publish_cutoff) if publish_cutoff is not None else None
    position = cast(int | None, row["leaf_position"])
    children: tuple[GraphNode, ...] = ()
    fixed = False
    snapshot_position = cast(int | None, row["snapshot_position"])
    if snapshot_position is not None:
        if packet is None or packet["role_revision"] != role_revision:
            packet = await _snapshot_input(
                connection, snapshot_position, revision, role_revision
            )
    elif position is not None:
        if packet is None or packet["role_revision"] != role_revision:
            original = await _leaf_record(connection, position)
            source = _render_leaf_source(original)
            words = _retained_words(original)
            copying = utf8_size(source) <= NODE_HARD_BYTES
            through = min(position, ready)
            packet = {
                "phase": "leaf",
                "source": source,
                "has_words": bool(words),
                "match_text": words if copying else "",
                "children": cast(list[str], []),
                "source_through": str(position + 1),
                "context": ""
                if copying
                else await compaction_context(connection, through, view_size),
                "context_through": str(through),
                "cutoff": str(cutoff),
                "role_revision": role_revision,
            }
    else:
        anchor_id = cast(int, row["node_id"])
        anchor = await graph_node(
            connection, anchor_id, cutoff=cutoff, revision=revision
        )
        if anchor is None:
            raise MemoryError("source_conflict")
        sibling = await fixed_sibling(connection, anchor, cutoff, revision)
        obsolete = False
        if anchor.snapshot is not None:
            assert anchor.origin is not None
            obsolete = not anchor.match_text or bool(
                await connection.scalar(
                    select(
                        exists().where(
                            memory_node.c.id == anchor.id,
                            or_(
                                chat_member(anchor.origin.conversation_id),
                                ~latest_chat_snapshot(cutoff, revision)
                                if packet is None
                                else literal(False),
                            ),
                        )
                    )
                )
            )
        if (
            obsolete
            or not await _unconsumed(connection, (anchor_id,))
            or (sibling is not None and sibling.id > anchor_id)
            or (sibling is None and anchor.domain == "ordinary")
        ):
            await _change_work(
                connection,
                id,
                state="done",
                claim=None,
                error=None,
                packet={"phase": "structural", "reason": "settled"},
            )
            return None
        if sibling is not None:
            fixed = True
            children = (
                (anchor, sibling)
                if anchor.first_position < sibling.first_position
                else (sibling, anchor)
            )
            decision: Mapping[str, object] = {
                "kind": "fixed",
                "partner": str(sibling.id),
            }
        else:
            decision = (
                cast(dict[str, object], packet["decision"])
                if packet is not None and packet["phase"] == "merge"
                else {}
            )
            partner = cast(str | None, decision.get("partner"))
            if (
                decision.get("kind") == "model"
                and decision["role_revision"] == select_role_revision
                and partner is not None
                and await _unconsumed(connection, (int(partner),))
            ):
                peer = await graph_node(
                    connection, int(partner), cutoff=cutoff, revision=revision
                )
                if peer is None:
                    raise MemoryError("source_conflict")
                children = (
                    (anchor, peer)
                    if anchor.first_position < peer.first_position
                    else (peer, anchor)
                )
        if not children:
            return await _stage_selection(
                connection,
                row,
                cutoff=cutoff,
                publish_cutoff=publish_cutoff,
                revision=revision,
                anchor=anchor,
                role_revision=select_role_revision,
                now=now,
            )
        if (
            packet is None
            or packet["phase"] != "merge"
            or packet["role_revision"] != role_revision
            or packet["decision"] != decision
            or packet["publish_cutoff"] != scope
        ):
            packet = await _merge_input(
                connection,
                children,
                cutoff=cutoff,
                publish_cutoff=scope,
                ready=ready,
                role_revision=role_revision,
                view_size=view_size,
                decision=decision,
            )
    assert packet is not None
    attempts = cast(int, row["attempts"]) if packet is previous else 0
    diagnostic = cast(str | None, row["error"]) if packet is previous else None
    claim = uuid4()
    await _change_work(
        connection,
        id,
        claim=claim,
        due=_lease(now),
        packet=packet,
        attempts=attempts,
        error=diagnostic,
    )
    return CompressionTask(
        id,
        cast(str, packet["source"]),
        children,
        cast(str, packet["context"]),
        int(cast(str, packet["context_through"])),
        _digest(packet),
        claim,
        attempts,
        diagnostic,
        "snapshot"
        if snapshot_position is not None
        else "leaf"
        if position is not None
        else "merge",
        publish_cutoff,
        fixed,
    )


async def next_compaction(
    connection: AsyncConnection,
    cutoff: int | None = None,
    *,
    role_revision: str = "",
    select_role_revision: str = "",
    view_size: ViewSize = utf8_size,
) -> WorkBatch | None:
    if not connection.in_transaction():
        raise MemoryError("invalid_input")
    state = await lock_state(connection)
    bound = _bound(cast(int, state["leaf_count"]), cutoff)
    ready = min(bound, cast(int, state["view_through"]))
    now = datetime.now(UTC)
    work = memory_compaction_work
    query = (
        select(work)
        .outerjoin(memory_node, memory_node.c.id == work.c.node_id)
        .where(
            work.c.kind.in_(("leaf", "snapshot", "pair")),
            work.c.state == "pending",
            work.c.due <= now,
            _compaction_at_cutoff(bound),
        )
        .order_by(work.c.id)
        .limit(COMPACTION_BATCH_SIZE)
        .with_for_update(of=work, skip_locked=True)
    )
    local_work = query.where(memory_node.c.chat_part_count.is_(None))
    rows = (await connection.execute(local_work)).mappings().all()
    if not rows:
        if await _discover_leaves(connection, state, bound) or (
            (cutoff is None or ready == bound)
            and await _discover_chat_snapshots(connection, ready)
        ):
            rows = (await connection.execute(local_work)).mappings().all()
        else:
            rows = (await connection.execute(query)).mappings().all()
        if not rows:
            return None
    revision = await graph_revision(connection)
    copies: list[CompressionTask] = []
    progressed = False
    for row in rows:
        task = await _stage_work(
            connection,
            row,
            cutoff=bound,
            publish_cutoff=cutoff,
            revision=revision,
            ready=ready,
            select_role_revision=select_role_revision,
            role_revision=role_revision,
            view_size=view_size,
            now=now,
        )
        if task is None:
            progressed = True
        elif task.kind != "select" and utf8_size(task.source) <= NODE_HARD_BYTES:
            copies.append(task)
        else:
            return WorkBatch((task,), tuple(copies), progressed)
    return WorkBatch((), tuple(copies), progressed) if copies or progressed else None


async def _store_node(
    connection: AsyncConnection,
    *,
    level: int,
    position: int | None,
    first: int,
    last: int,
    text: str,
    match_text: str,
    children: tuple[GraphNode, ...],
    origin: SingleSource | None,
    activity_at: datetime,
    activity_is_receipt: bool,
    chat_part_count: int | None,
    snapshot: ChatSnapshot | None,
) -> GraphNode:
    row = (
        (
            await connection.execute(
                insert(memory_node)
                .values(
                    level=level,
                    leaf_position=position,
                    first_position=first,
                    last_position=last,
                    conversation_id=origin.conversation_id
                    if origin is not None
                    else None,
                    first_sequence=origin.first_sequence
                    if origin is not None
                    else None,
                    start_slot=origin.start_slot
                    if isinstance(origin, OrdinaryBlock)
                    else None,
                    activity_at=activity_at,
                    activity_is_receipt=activity_is_receipt,
                    chat_part_count=chat_part_count,
                    chat_end_sequence=snapshot.end_sequence if snapshot else None,
                    chat_revision=snapshot.revision if snapshot else None,
                    text=text,
                    match_text=match_text,
                )
                .returning(memory_node)
            )
        )
        .mappings()
        .one()
    )
    node = graph_entry(row)
    if children:
        await connection.execute(
            insert(memory_node_child),
            [
                {
                    "child_id": child.id,
                    "parent_id": node.id,
                    "side": side,
                    "chat_id": child.origin.conversation_id
                    if child.snapshot is not None and child.origin is not None
                    else None,
                }
                for side, child in enumerate(children)
            ],
        )
    work = [{"kind": "pair", "node_id": node.id}]
    if match_text and node.domain != "ordinary":
        work.append({"kind": "embedding", "node_id": node.id})
    await connection.execute(insert(memory_compaction_work), work)
    return node


async def complete_compaction(
    connection: AsyncConnection, batch: WorkBatch, results: Mapping[int, str]
) -> tuple[GraphNode, ...]:
    expected = {task.work_id for task in batch.tasks}
    tasks = (*batch.copies, *batch.tasks)
    if (
        set(results) != expected
        or len({task.work_id for task in tasks}) != len(tasks)
        or any(task.kind == "select" for task in tasks)
    ):
        raise MemoryError("invalid_input")
    state = await lock_state(connection)
    admitted = cast(int, state["leaf_count"])
    revision = await graph_revision(connection)
    work = memory_compaction_work
    rows = (
        await connection.execute(
            select(work)
            .where(work.c.id.in_(task.work_id for task in tasks))
            .order_by(work.c.id)
            .with_for_update()
        )
    ).mappings()
    by_id = {row["id"]: row for row in rows}
    reset = {
        "packet": None,
        "claim": None,
        "error": None,
        "attempts": 0,
        "due": datetime.now(UTC),
    }
    accepted: list[GraphNode] = []
    leaves = False
    for task in tasks:
        row = by_id.get(task.work_id)
        if row is None:
            raise MemoryError("not_found")
        packet = cast(dict[str, object] | None, row["packet"])
        if (
            row["claim"] != task.claim
            or not packet
            or packet["phase"] != task.kind
            or _digest(packet) != task.input_digest
        ):
            continue
        if row["state"] == "done":
            prior = await graph_node(
                connection,
                cast(int, row["result_node_id"]),
                cutoff=admitted,
                revision=revision,
            )
            if prior is None:
                raise MemoryError("source_conflict")
            accepted.append(prior)
            continue
        if row["state"] != "pending":
            continue
        copied = task.work_id not in expected
        source = cast(str, packet["source"])
        if copied != (utf8_size(source) <= NODE_HARD_BYTES):
            raise MemoryError("invalid_input")
        text = bounded_text(
            source if copied else results[task.work_id].strip(), NODE_HARD_BYTES
        )
        match_text = (
            cast(str, packet["match_text"])
            if copied
            else text
            if packet["has_words"]
            else ""
        )
        ids = tuple(int(value) for value in cast(list[str], packet["children"]))
        position = cast(int | None, row["leaf_position"])
        snapshot_position = cast(int | None, row["snapshot_position"])
        origin: SingleSource | None = None
        bound_children: tuple[GraphNode, ...] = ()
        snapshot = None
        chat_part_count = None
        if snapshot_position is not None:
            if await _fold_snapshot(
                connection, packet, text, match_text, "synopsis of earlier fixed blocks"
            ):
                await _change_work(
                    connection, task.work_id, **(reset | {"packet": packet})
                )
                continue
            snapshot = ChatSnapshot(
                int(cast(str, packet["chat_end_sequence"])),
                int(cast(str, packet["chat_revision"])),
            )
            origin = SingleSource(
                UUID(cast(str, packet["chat_id"])),
                int(cast(str, packet["chat_first_sequence"])),
            )
            chat_part_count = int(cast(str, packet["chat_part_count"]))
            activity_at = datetime.fromisoformat(cast(str, packet["chat_activity_at"]))
            activity_is_receipt = cast(bool, packet["chat_activity_is_receipt"])
            level, first, last = (
                0,
                int(cast(str, packet["chat_first_position"])),
                snapshot_position,
            )
        elif position is not None:
            original = await _leaf_record(connection, position)
            chat, seq = (
                cast(UUID | None, original["conversation_id"]),
                cast(int, original["sequence"]),
            )
            slot = cast(int | None, row["start_slot"])
            if chat is not None:
                origin = (
                    SingleSource(chat, seq)
                    if slot is None
                    else OrdinaryBlock(chat, seq, slot)
                )
            occurred = cast(datetime | None, original["occurred_at"])
            activity_is_receipt = chat is not None and occurred is None
            activity_at = occurred or cast(
                datetime,
                original["created_at"] if chat is None else original["received_at"],
            )
            level, first, last, leaves = 0, position, position, True
        else:
            frozen = int(cast(str, packet["cutoff"]))
            children = await graph_nodes(
                connection, ids, cutoff=frozen, revision=revision
            )
            if len(ids) != 2 or len(children) != 2:
                raise MemoryError("source_conflict")
            left, right = (children[id] for id in ids)
            bound_children = (left, right)
            if (
                left.level != right.level
                or left.domain != right.domain
                or (left.first_position, left.id) > (right.first_position, right.id)
            ):
                raise MemoryError("source_conflict")
            decision = cast(dict[str, object], packet["decision"])
            fixed = decision["kind"] == "fixed"
            scope = cast(str | None, packet["publish_cutoff"])
            live_bound = _bound(admitted, None if scope is None else int(scope))
            if not await _unconsumed(connection, ids):
                valid = False
            elif fixed:
                sibling = await fixed_sibling(connection, left, live_bound, revision)
                valid = sibling is not None and sibling.id == right.id
            else:
                anchor = children[cast(int, row["node_id"])]
                partner = cast(str, decision["partner"])
                issued = _issued_ids(
                    cast(str | None, decision["preferred"]),
                    cast(list[_SearchReceipt], decision["reads"]),
                )
                if (
                    partner not in issued
                    or {anchor.id, int(partner)} != set(ids)
                    or anchor.domain == "ordinary"
                ):
                    raise MemoryError("source_conflict")
                valid = bool(
                    await connection.scalar(
                        select(
                            exists().where(
                                memory_node.c.id == int(partner),
                                semantic_peers(
                                    anchor, live_bound, revision, latest=False
                                ),
                            )
                        )
                    )
                )
                if valid and anchor.snapshot is not None:
                    assert anchor.origin is not None
                    valid = not bool(
                        await connection.scalar(
                            select(chat_member(anchor.origin.conversation_id))
                        )
                    )
            if not valid:
                await _change_work(connection, task.work_id, **reset)
                continue
            level, first, last = (
                left.level + 1,
                left.first_position,
                max(left.last_position, right.last_position),
            )
            origin = parent_origin(left, right, fixed=fixed)
            if left.domain == "chat":
                chat_part_count = left.count + right.count
            recent = max(
                (left, right),
                key=lambda node: (node.activity_at, not node.activity_is_receipt),
            )
            activity_at, activity_is_receipt = (
                recent.activity_at,
                recent.activity_is_receipt,
            )
        node = await _store_node(
            connection,
            level=level,
            position=position,
            first=first,
            last=last,
            text=text,
            match_text=match_text,
            children=bound_children,
            origin=origin,
            activity_at=activity_at,
            activity_is_receipt=activity_is_receipt,
            chat_part_count=chat_part_count,
            snapshot=snapshot,
        )
        revision = node.id
        await _change_work(
            connection,
            task.work_id,
            state="done",
            error=None,
            result_node_id=node.id,
        )
        accepted.append(node)
    if leaves:
        await _advance_ready(connection, state)
    return tuple(accepted)


async def _defer_work(
    connection: AsyncConnection,
    *,
    row: RowMapping,
    claim: UUID,
    digest: str,
    code: str,
    defer_seconds: float,
    charge: bool,
    permanent: bool,
) -> bool:
    packet = _claimed_packet(row, claim, digest)
    if packet is None:
        return False
    if not 0 <= defer_seconds <= 86400:
        raise MemoryError("invalid_input")
    if code == "pair_search_pending_index" and packet.get("phase") == "select":
        reads = cast(list[dict[str, object]], packet["reads"])
        if reads:
            packet["waiting_model"] = reads[-1]["model"]
        charge = False
    attempts = cast(int, row["attempts"]) + int(charge)
    await _change_work(
        connection,
        cast(int, row["id"]),
        state="failed" if permanent or attempts >= COMPACTION_CALLS else "pending",
        attempts=attempts,
        error=bounded_text(code, 240),
        packet=packet,
        due=datetime.now(UTC) + timedelta(seconds=defer_seconds),
        claim=None,
    )
    return True


async def record_compaction_failure(
    connection: AsyncConnection,
    task: WorkTask,
    code: str,
    *,
    defer_seconds: float = COMPACTION_RETRY_SECONDS,
    charge: bool = True,
    permanent: bool = False,
) -> bool:
    return await _defer_work(
        connection,
        row=await _work_row(connection, task.work_id),
        claim=task.claim,
        digest=task.input_digest,
        code=code,
        defer_seconds=defer_seconds,
        charge=charge,
        permanent=permanent,
    )


async def park_compaction(
    connection: AsyncConnection, task: WorkTask, code: str
) -> None:
    await record_compaction_failure(connection, task, code, permanent=True)


async def release_compaction_claim(connection: AsyncConnection, task: WorkTask) -> bool:
    """Make a provably unsent claim due without changing its staged input."""
    try:
        row = await _work_row(connection, task.work_id)
    except MemoryError as error:
        if error.code != "not_found":
            raise
        return False
    if _claimed_packet(row, task.claim, task.input_digest) is None:
        return False
    await _change_work(connection, task.work_id, claim=None, due=datetime.now(UTC))
    return True


async def retry_compression(connection: AsyncConnection, work_id: int) -> bool:
    row = await _work_row(connection, work_id)
    if row["state"] != "failed":
        return False
    packet = cast(dict[str, object] | None, row["packet"])
    if row["kind"] == "pair" and packet is not None and packet.get("phase") == "merge":
        children = tuple(int(value) for value in cast(list[str], packet["children"]))
        if not await _unconsumed(connection, children):
            packet = None
    await _change_work(
        connection,
        work_id,
        state="pending",
        packet=packet,
        attempts=0,
        error=None,
        claim=None,
        due=datetime.now(UTC),
    )
    return True


async def _store_embedding(
    connection: AsyncConnection,
    work_id: int,
    node_id: int,
    model: str,
    vector: list[float],
) -> None:
    changed = await connection.execute(
        update(memory_node)
        .where(memory_node.c.id == node_id, memory_node.c.embedding.is_(None))
        .values(embedding_model=model, embedding=vector)
    )
    if changed.rowcount != 1:
        raise MemoryError("source_conflict")
    await _change_work(
        connection,
        work_id,
        state="done",
        claim=None,
        error=None,
        result_node_id=node_id,
    )


async def next_node_embeddings(
    connection: AsyncConnection,
    limit: int = EMBEDDING_BATCH_SIZE,
    cutoff: int | None = None,
    *,
    model: str,
    reusable_model: str | None = None,
) -> NodeEmbeddingBatch:
    if (
        not connection.in_transaction()
        or not 1 <= limit <= EMBEDDING_BATCH_SIZE
        or not model
    ):
        raise MemoryError("invalid_input")
    state = (await connection.execute(select(memory_state))).mappings().one()
    bound = _bound(cast(int, state["leaf_count"]), cutoff)
    now = datetime.now(UTC)
    work = memory_compaction_work
    rows = (
        (
            await connection.execute(
                select(
                    work,
                    memory_node.c.match_text,
                    memory_node.c.leaf_position.label("origin"),
                )
                .join(memory_node, memory_node.c.id == work.c.node_id)
                .where(
                    work.c.kind == "embedding",
                    work.c.state == "pending",
                    work.c.due <= now,
                    memory_node.c.last_position < bound,
                )
                .order_by(work.c.id)
                .limit(limit)
                .with_for_update(of=work, skip_locked=True)
            )
        )
        .mappings()
        .all()
    )
    tasks: list[NodeEmbeddingTask] = []
    reused = 0
    for row in rows:
        work_id = cast(int, row["id"])
        node_id = cast(int, row["node_id"])
        text = cast(str, row["match_text"])
        packet = {"model": model, "text": text, "node": str(node_id)}
        previous = cast(dict[str, object] | None, row["packet"])
        claim = uuid4()
        attempts = cast(int, row["attempts"]) if previous == packet else 0
        await _change_work(
            connection,
            work_id,
            packet=packet,
            claim=claim,
            due=_lease(now),
            attempts=attempts,
            error=row["error"] if previous == packet else None,
        )
        if reusable_model == model and row["origin"] is not None:
            raw = (
                (
                    await connection.execute(
                        select(source_record.c.embedding, memory_log.c.embedding)
                        .select_from(
                            memory_leaf.outerjoin(
                                source_record,
                                source_record.c.id == memory_leaf.c.source_record_id,
                            ).outerjoin(
                                memory_log, memory_log.c.id == memory_leaf.c.note_id
                            )
                        )
                        .where(
                            memory_leaf.c.position == row["origin"],
                            or_(
                                source_record.c.text == text, memory_log.c.text == text
                            ),
                        )
                    )
                )
                .tuples()
                .one_or_none()
            )
            if raw is not None:
                value = raw[0] if raw[0] is not None else raw[1]
                if value is not None:
                    await _store_embedding(
                        connection,
                        work_id,
                        node_id,
                        model,
                        validate_embedding(cast(Sequence[float], value)),
                    )
                    reused += 1
                    continue
        tasks.append(
            NodeEmbeddingTask(
                work_id, node_id, text, model, _digest(packet), claim, attempts
            )
        )
    return NodeEmbeddingBatch(tuple(tasks), reused)


async def complete_node_embeddings(
    connection: AsyncConnection,
    tasks: Sequence[NodeEmbeddingTask],
    vectors: Sequence[Sequence[float]],
) -> int:
    if len(tasks) != len(vectors) or len({task.work_id for task in tasks}) != len(
        tasks
    ):
        raise MemoryError("invalid_input")
    rows = {
        task.work_id: await _work_row(connection, task.work_id)
        for task in sorted(tasks, key=lambda task: task.work_id)
    }
    count = 0
    for task, embedding in zip(tasks, vectors, strict=True):
        row = rows[task.work_id]
        packet = cast(dict[str, object] | None, row["packet"])
        if (
            row["kind"] != "embedding"
            or row["state"] != "pending"
            or row["claim"] != task.claim
            or packet is None
            or _digest(packet) != task.input_digest
        ):
            continue
        await _store_embedding(
            connection,
            task.work_id,
            int(cast(str, packet["node"])),
            cast(str, packet["model"]),
            validate_embedding(embedding),
        )
        count += 1
    return count


async def defer_node_embeddings(
    connection: AsyncConnection,
    tasks: Sequence[NodeEmbeddingTask],
    code: str,
    *,
    defer_seconds: float = COMPACTION_RETRY_SECONDS,
    charge: bool = True,
    permanent: bool = False,
) -> int:
    count = 0
    for task in sorted(tasks, key=lambda task: task.work_id):
        count += await _defer_work(
            connection,
            row=await _work_row(connection, task.work_id),
            claim=task.claim,
            digest=task.input_digest,
            code=code,
            defer_seconds=defer_seconds,
            charge=charge,
            permanent=permanent,
        )
    return count


def _cutover_embedding_roots(cutoff: int):
    node = memory_node.c
    parent = memory_node.alias("index_parent")
    edge = memory_node_child.c
    return and_(
        node.last_position < cutoff,
        pairable(),
        ~exists(
            select(edge.parent_id)
            .join(parent, parent.c.id == edge.parent_id)
            .where(edge.child_id == node.id, parent.c.last_position < cutoff)
        ).correlate(memory_node),
    )


async def _cutover_embedding_counts(
    connection: AsyncConnection, cutoff: int
) -> dict[str, int]:
    work = memory_compaction_work.c
    missing, parked = (
        (
            await connection.execute(
                select(
                    func.count(),
                    func.count().filter(work.state == "failed"),
                )
                .select_from(
                    memory_node.outerjoin(
                        memory_compaction_work,
                        and_(
                            work.kind == "embedding", work.node_id == memory_node.c.id
                        ),
                    )
                )
                .where(
                    _cutover_embedding_roots(cutoff),
                    or_(
                        work.state.is_distinct_from("done"),
                        memory_node.c.embedding.is_(None),
                    ),
                )
            )
        )
        .tuples()
        .one()
    )
    return {"retryable_missing": int(missing - parked), "parked": int(parked)}


async def compaction_due(
    connection: AsyncConnection,
    cutoff: int | None = None,
    *,
    include_embeddings: bool = False,
) -> datetime | None:
    state = (await connection.execute(select(memory_state))).mappings().one()
    bound = _bound(cast(int, state["leaf_count"]), cutoff)
    if bound > state["leaf_scheduled_through"]:
        return datetime.now(UTC)
    work = memory_compaction_work
    scope = and_(work.c.kind != "embedding", _compaction_at_cutoff(bound))
    if include_embeddings:
        scope = or_(
            scope, and_(work.c.kind == "embedding", _cutover_embedding_roots(bound))
        )
    due = cast(
        datetime | None,
        await connection.scalar(
            select(func.min(work.c.due))
            .outerjoin(memory_node, memory_node.c.id == work.c.node_id)
            .where(work.c.state == "pending", scope)
        ),
    )
    ready = min(bound, cast(int, state["view_through"]))
    if (
        due is None
        and (cutoff is None or ready == bound)
        and await connection.scalar(
            sql(f"SELECT EXISTS ({_UNPLANNED_CHAT_SNAPSHOTS})"), {"cutoff": ready}
        )
    ):
        return datetime.now(UTC)
    return due


class CompactionStatus(TypedDict):
    through: int
    admitted_through: int
    work: dict[str, dict[str, int]]
    failed_jobs: list[dict[str, int | str | None]]
    cutover_embeddings: dict[str, int]
    next_compaction_at: str | None


async def compaction_status(
    connection: AsyncConnection, cutoff: int | None = None
) -> CompactionStatus:
    state = (await connection.execute(select(memory_state))).mappings().one()
    bound = _bound(cast(int, state["leaf_count"]), cutoff)
    work = memory_compaction_work
    grouped = (
        await connection.execute(
            select(work.c.kind, work.c.state, func.count())
            .outerjoin(memory_node, memory_node.c.id == work.c.node_id)
            .where(_work_at_cutoff(bound))
            .group_by(work.c.kind, work.c.state)
        )
    ).tuples()
    counts = {
        kind: {"pending": 0, "failed": 0, "done": 0}
        for kind in ("leaf", "snapshot", "embedding", "pair")
    }
    for kind, status, count in grouped:
        counts[kind][status] = int(count)
    failed = (
        (
            await connection.execute(
                select(
                    work.c.id,
                    work.c.kind,
                    func.coalesce(work.c.leaf_position, work.c.snapshot_position).label(
                        "leaf_position"
                    ),
                    work.c.node_id,
                    work.c.attempts,
                    work.c.error,
                )
                .outerjoin(memory_node, memory_node.c.id == work.c.node_id)
                .where(work.c.state == "failed", _work_at_cutoff(bound))
                .order_by(work.c.id)
                .limit(32)
            )
        )
        .mappings()
        .all()
    )
    due = await compaction_due(connection, cutoff)
    return {
        "through": min(bound, cast(int, state["view_through"])),
        "admitted_through": bound,
        "work": counts,
        "failed_jobs": [dict(row) for row in failed],
        "cutover_embeddings": await _cutover_embedding_counts(connection, bound),
        "next_compaction_at": due.isoformat() if due is not None else None,
    }


async def verify_pairing(connection: AsyncConnection, cutoff: int) -> dict[str, int]:
    state = (await connection.execute(select(memory_state))).mappings().one()
    bound = _bound(cast(int, state["leaf_count"]), cutoff)
    if bound > state["view_through"]:
        raise MemoryError("compaction_blocked")
    node = memory_node
    work = memory_compaction_work
    awaiting = await connection.scalar(
        select(
            exists(
                select(work.c.id)
                .outerjoin(node, node.c.id == work.c.node_id)
                .where(
                    _work_at_cutoff(bound),
                    work.c.kind != "embedding",
                    work.c.state != "done",
                )
            )
        )
    )
    if awaiting or await connection.scalar(
        sql(f"SELECT EXISTS ({_UNPLANNED_CHAT_SNAPSHOTS})"), {"cutoff": bound}
    ):
        raise MemoryError("compaction_blocked")
    exact = int(
        await connection.scalar(
            select(func.count()).select_from(node).where(node.c.leaf_position < bound)
        )
        or 0
    )
    if exact != bound:
        raise MemoryError("source_conflict")
    invalid_leaves = await connection.scalar(
        sql("""
        WITH expected AS (
            SELECT l.position, r.conversation_id, r.sequence, c.provider,
                row_number() OVER chat_order - 1 AS slot,
                lag(r.sequence) OVER chat_order AS prior
            FROM memory_leaf l
            LEFT JOIN source_record r ON r.id = l.source_record_id
            LEFT JOIN source_conversation c ON c.id = r.conversation_id
            WHERE l.position < :bound
            WINDOW chat_order AS (PARTITION BY r.conversation_id ORDER BY l.position)
        )
        SELECT EXISTS(
            SELECT FROM expected e JOIN memory_node n ON n.leaf_position = e.position
            WHERE e.sequence <= e.prior
            OR n.conversation_id IS DISTINCT FROM e.conversation_id
            OR n.first_sequence IS DISTINCT FROM e.sequence
            OR n.start_slot IS DISTINCT FROM (
                CASE WHEN e.provider IN ('codex', 'claude') THEN e.slot END
            )
        )
        """),
        {"bound": bound},
    )
    if invalid_leaves or await connection.scalar(
        sql("""
            SELECT EXISTS (
                SELECT FROM memory_node n
                JOIN LATERAL (
                    SELECT count(*) AS parts, min(l.position) AS first,
                        max(l.position) AS last, max(r.sequence) AS end_sequence
                    FROM source_record r
                    JOIN memory_leaf l ON l.source_record_id = r.id
                    JOIN memory_node leaf ON leaf.leaf_position = l.position
                    WHERE r.conversation_id = n.conversation_id
                        AND r.sequence <= n.chat_end_sequence
                        AND leaf.id <= n.chat_revision
                ) prefix ON true
                WHERE n.chat_end_sequence IS NOT NULL AND n.last_position < :bound AND (
                    prefix.parts <> n.chat_part_count
                    OR prefix.first <> n.first_position
                    OR prefix.last <> n.last_position
                    OR prefix.end_sequence <> n.chat_end_sequence
                    OR n.chat_revision >= n.id
                    OR n.chat_part_count <> (
                        -- Set bits select the maximal aligned blocks of the prefix.
                        SELECT coalesce(sum(1::bigint << b.level), 0)
                        FROM memory_node b
                        WHERE b.conversation_id = n.conversation_id
                            AND b.id <= n.chat_revision
                            AND b.last_position <= n.last_position
                            AND (n.chat_part_count & (1::bigint << b.level)) <> 0
                            AND b.start_slot =
                                (((n.chat_part_count >> b.level) - 1) << b.level)
                    )
                    OR NOT EXISTS (
                        SELECT FROM memory_leaf l
                        JOIN source_record r ON r.id = l.source_record_id
                        JOIN memory_compaction_work w
                            ON w.snapshot_position = l.position
                        WHERE l.position = n.last_position AND r.part + 1 = r.part_count
                            AND w.state = 'done' AND w.result_node_id = n.id
                    )
                )
            )
        """),
        {"bound": bound},
    ):
        raise MemoryError("source_conflict")
    invalid = await connection.scalar(
        sql("""
            SELECT EXISTS (
                SELECT FROM memory_node n
                LEFT JOIN memory_node_child ea ON ea.parent_id = n.id AND ea.side = 0
                LEFT JOIN memory_node_child eb ON eb.parent_id = n.id AND eb.side = 1
                LEFT JOIN memory_node a ON a.id = ea.child_id
                LEFT JOIN memory_node b ON b.id = eb.child_id
                LEFT JOIN memory_compaction_work w
                    ON w.node_id = n.id AND w.kind = 'pair'
                LEFT JOIN memory_compaction_work receipt
                    ON receipt.kind = 'pair' AND receipt.result_node_id = n.id
                CROSS JOIN LATERAL (
                    SELECT receipt.packet -> 'decision' AS decision,
                        CASE WHEN a.conversation_id = b.conversation_id
                             THEN a.conversation_id END AS chat,
                        CASE WHEN a.conversation_id = b.conversation_id
                             THEN least(a.first_sequence, b.first_sequence) END AS seq,
                        greatest(a.activity_at, b.activity_at) AS activity,
                        CASE WHEN a.activity_at = b.activity_at
                             THEN a.activity_is_receipt AND b.activity_is_receipt
                             WHEN a.activity_at > b.activity_at
                             THEN a.activity_is_receipt
                             ELSE b.activity_is_receipt END AS is_receipt
                ) expected
                WHERE n.last_position < :bound AND (
                    w.state IS DISTINCT FROM 'done'
                    OR NOT coalesce((w.packet ->> 'phase') = ANY (
                        CASE WHEN w.result_node_id IS NOT NULL THEN ARRAY['merge']
                             ELSE ARRAY['abstained','structural'] END
                    ), false)
                    OR (n.level = 0 AND (a.id IS NOT NULL OR b.id IS NOT NULL))
                    OR (n.level > 0 AND (
                        a.id IS NULL OR b.id IS NULL
                        OR a.level <> n.level - 1 OR b.level <> n.level - 1
                        OR (a.chat_part_count IS NULL) <> (b.chat_part_count IS NULL)
                        OR n.chat_part_count IS DISTINCT FROM
                            a.chat_part_count + b.chat_part_count
                        OR ea.chat_id IS DISTINCT FROM CASE
                            WHEN a.chat_end_sequence IS NOT NULL
                            THEN a.conversation_id END
                        OR eb.chat_id IS DISTINCT FROM CASE
                            WHEN b.chat_end_sequence IS NOT NULL
                            THEN b.conversation_id END
                        OR a.first_position <> n.first_position
                        OR a.first_position > b.first_position
                        OR n.last_position <> greatest(a.last_position, b.last_position)
                        OR n.conversation_id IS DISTINCT FROM expected.chat
                        OR n.first_sequence IS DISTINCT FROM expected.seq
                        OR n.activity_at IS DISTINCT FROM expected.activity
                        OR n.activity_is_receipt IS DISTINCT FROM expected.is_receipt
                        OR (n.match_text <> '') <>
                            (a.match_text <> '' OR b.match_text <> '')
                        OR receipt.state IS DISTINCT FROM 'done'
                        OR receipt.packet ->> 'phase' IS DISTINCT FROM 'merge'
                        OR receipt.claim IS NULL
                        OR expected.decision ->> 'partner' IS NULL
                        OR ARRAY[
                            receipt.node_id, (expected.decision ->> 'partner')::bigint
                        ]
                            NOT IN (ARRAY[a.id,b.id], ARRAY[b.id,a.id])
                        OR CASE expected.decision ->> 'kind'
                            WHEN 'fixed' THEN
                                expected.chat IS NULL OR n.start_slot IS NULL
                                OR a.start_slot IS DISTINCT FROM n.start_slot
                                OR b.start_slot IS DISTINCT FROM
                                    n.start_slot + (1::bigint << a.level)
                            WHEN 'model' THEN
                                n.start_slot IS NOT NULL OR receipt.node_id <=
                                    (expected.decision ->> 'partner')::bigint
                                OR a.start_slot IS NOT NULL OR b.start_slot IS NOT NULL
                                OR expected.decision ->> 'input_digest' IS NULL
                                OR NOT (
                                    coalesce(expected.decision ->> 'preferred'
                                        = expected.decision ->> 'partner', false)
                                    OR EXISTS (
                                        SELECT FROM jsonb_array_elements(
                                            expected.decision -> 'reads'
                                        ) search
                                        WHERE search -> 'ids'
                                            ? (expected.decision ->> 'partner')
                                    )
                                )
                            ELSE true END
                    ))
                )
            )
            """),
        {"bound": bound},
    )
    if invalid:
        raise MemoryError("source_conflict")
    embeddings = await _cutover_embedding_counts(connection, bound)
    if embeddings["parked"]:
        raise MemoryError("pairing_parked_embeddings")
    if embeddings["retryable_missing"]:
        raise MemoryError("pairing_index_pending")
    parents, snapshots = (
        (
            await connection.execute(
                select(
                    func.count().filter(node.c.level > 0),
                    func.count().filter(node.c.chat_end_sequence.is_not(None)),
                ).where(node.c.last_position < bound)
            )
        )
        .tuples()
        .one()
    )
    return {
        "cutoff": bound,
        "leaves": exact,
        "parents": int(parents),
        "roots": exact + int(snapshots) - int(parents),
    }


async def rebuild(connection: AsyncConnection) -> None:
    await lock_state(connection)
    if await connection.scalar(
        sql("""
        SELECT EXISTS(
            SELECT FROM (
                SELECT r.sequence, lag(r.sequence) OVER (
                    PARTITION BY r.conversation_id ORDER BY l.position
                ) AS prior
                FROM memory_leaf l JOIN source_record r ON l.source_record_id = r.id
            ) reading_order WHERE sequence <= prior
        )
        """)
    ):
        raise MemoryError("source_conflict")
    await connection.execute(delete(memory_compaction_work))
    await connection.execute(delete(memory_node_child))
    await connection.execute(delete(memory_node))
    await connection.execute(
        update(memory_state)
        .where(memory_state.c.id == 1)
        .values(
            view_through=0,
            leaf_scheduled_through=0,
            rebuild_declaration_sha256=None,
            rebuild_policy_sha256=None,
        )
    )
