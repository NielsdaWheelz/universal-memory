from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from typing import Literal, cast
from uuid import UUID, uuid4

from sqlalchemy import (
    BigInteger,
    and_,
    delete,
    exists,
    func,
    insert,
    or_,
    select,
    update,
)
from sqlalchemy.engine import RowMapping
from sqlalchemy.ext.asyncio import AsyncConnection

from .archive import lock_state
from .graph import (
    GraphNode as GraphNode,
)
from .graph import (
    ViewSize as ViewSize,
)
from .graph import (
    compaction_context,
    graph_entry,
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
    COMPACTION_CALLS,
    COMPACTION_READY_WINDOW,
    COMPACTION_RETRY_SECONDS,
    EMBEDDING_BATCH_SIZE,
    NODE_HARD_BYTES,
    MemoryError,
    bounded_text,
    canonical_json,
    utf8_size,
    validate_embedding,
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

# Candidate calibration is separate from historical archive search.
PAIR_SIMILARITY = 0.64
_WORK_LEASE_SECONDS = 360


@dataclass(frozen=True, slots=True)
class WorkTask:
    work_id: int
    kind: Literal["leaf", "merge"]
    source: str
    children: tuple[GraphNode, ...]
    context: str
    context_through: int
    input_digest: str
    claim: UUID
    attempts: int
    diagnostic: str | None


@dataclass(frozen=True, slots=True)
class WorkBatch:
    tasks: tuple[WorkTask, ...]
    copies: tuple[WorkTask, ...]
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
    return now + timedelta(seconds=_WORK_LEASE_SECONDS)


def _bound(total: int, cutoff: int | None) -> int:
    if cutoff is None:
        return total
    if type(cutoff) is not int or not 0 <= cutoff <= total:
        raise MemoryError("invalid_input")
    return cutoff


def _work_at_cutoff(cutoff: int):
    return or_(
        memory_compaction_work.c.leaf_position < cutoff,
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


async def _discover_leaves(connection: AsyncConnection, cutoff: int) -> bool:
    state = await lock_state(connection)
    start = cast(int, state["leaf_scheduled_through"])
    stop = min(cutoff, start + COMPACTION_READY_WINDOW)
    if start >= stop:
        return False
    await connection.execute(
        insert(memory_compaction_work),
        [
            {"kind": "leaf", "leaf_position": position}
            for position in range(start, stop)
        ],
    )
    await connection.execute(
        update(memory_state)
        .where(memory_state.c.id == 1)
        .values(leaf_scheduled_through=stop)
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


async def _best_partner(
    connection: AsyncConnection, anchor_id: int, cutoff: int, similarity: float
) -> RowMapping | None:
    anchor = memory_node.alias("anchor")
    distance = memory_node.c.embedding.cosine_distance(anchor.c.embedding)
    return (
        (
            await connection.execute(
                select(memory_node)
                .select_from(memory_node.join(anchor, anchor.c.id == anchor_id))
                .where(
                    memory_node.c.level == anchor.c.level,
                    memory_node.c.offer_order < anchor.c.offer_order,
                    memory_node.c.embedding_model == anchor.c.embedding_model,
                    memory_node.c.last_position < cutoff,
                    ~exists(
                        select(memory_node_child.c.child_id).where(
                            memory_node_child.c.child_id == memory_node.c.id
                        )
                    ),
                    distance <= 1 - similarity,
                )
                .order_by(distance, memory_node.c.first_position, memory_node.c.id)
                .limit(1)
            )
        )
        .mappings()
        .one_or_none()
    )


async def _merge_packet(
    connection: AsyncConnection, row: RowMapping, cutoff: int, similarity: float
) -> tuple[tuple[GraphNode, ...], str] | None:
    anchor_id = cast(int, row["node_id"])
    if not await _unconsumed(connection, (anchor_id,)):
        return None
    partner = await _best_partner(connection, anchor_id, cutoff, similarity)
    if partner is None:
        return None
    anchor = (
        (
            await connection.execute(
                select(memory_node).where(memory_node.c.id == anchor_id)
            )
        )
        .mappings()
        .one()
    )
    children = sorted(
        (anchor, partner), key=lambda node: (node["first_position"], node["id"])
    )
    return (
        tuple(graph_entry(node) for node in children),
        "\n".join(
            cast(str, node["match_text"]) for node in children if node["match_text"]
        ),
    )


async def _stage_work(
    connection: AsyncConnection,
    row: RowMapping,
    *,
    cutoff: int,
    ready: int,
    similarity: float,
    role_revision: str,
    view_size: ViewSize,
    now: datetime,
) -> WorkTask | None:
    id = cast(int, row["id"])
    leaf = row["kind"] == "leaf"
    packet = cast(dict[str, object] | None, row["packet"])
    attempts = cast(int, row["attempts"])
    diagnostic = cast(str | None, row["error"])
    children: tuple[GraphNode, ...] = ()
    if packet is not None and not leaf:
        ids = tuple(int(value) for value in cast(list[str], packet["children"]))
        if not await _unconsumed(connection, ids):
            await _change_work(connection, id, packet=None, error=None, attempts=0)
            packet = None
            attempts = 0
            diagnostic = None
        else:
            nodes = await graph_nodes(connection, ids, cutoff=cutoff, revision=max(ids))
            if len(nodes) != 2:
                await _change_work(connection, id, due=_lease(now))
                return None
            children = tuple(nodes[child] for child in ids)
    if packet is None or packet["role_revision"] != role_revision:
        if packet is not None:
            attempts = 0
            diagnostic = None
        match_text = ""
        if leaf:
            position = cast(int, row["leaf_position"])
            original = await _leaf_record(connection, position)
            source = _render_leaf_source(original)
            match_text = _retained_words(original)
            context_through = min(position, ready)
            source_through = position + 1
        else:
            if not children:
                proposal = await _merge_packet(connection, row, cutoff, similarity)
                if proposal is None:
                    await _change_work(
                        connection,
                        id,
                        state="done",
                        claim=None,
                        error=None,
                        packet={
                            "settled": True,
                            "similarity": str(similarity),
                            "cutoff": str(cutoff),
                            "role_revision": role_revision,
                        },
                    )
                    return None
                children, match_text = proposal
            else:
                records = (
                    (
                        await connection.execute(
                            select(memory_node.c.id, memory_node.c.match_text).where(
                                memory_node.c.id.in_(node.id for node in children)
                            )
                        )
                    )
                    .tuples()
                    .all()
                )
                matches = dict(records)
                match_text = "\n".join(
                    matches[node.id] for node in children if matches[node.id]
                )
            source = "\n".join(node.text for node in children)
            source_through = max(node.last_position for node in children) + 1
            context_through = min(source_through, ready)
        # Fitting nodes never spend context I/O or a generative call.
        copying = utf8_size(source) <= NODE_HARD_BYTES
        if copying and utf8_size(match_text) > NODE_HARD_BYTES:
            raise MemoryError("source_conflict")
        packet = {
            "source": source,
            "match_text": match_text if copying else "",
            "children": [str(node.id) for node in children],
            "context": ""
            if copying
            else await compaction_context(connection, context_through, view_size),
            "context_through": str(context_through),
            "source_through": str(source_through),
            "cutoff": str(cutoff),
            "similarity": str(similarity),
            "role_revision": role_revision,
        }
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
    return WorkTask(
        id,
        "leaf" if leaf else "merge",
        cast(str, packet["source"]),
        children,
        cast(str, packet["context"]),
        int(cast(str, packet["context_through"])),
        _digest(packet),
        claim,
        attempts,
        diagnostic,
    )


async def next_compaction(
    connection: AsyncConnection,
    cutoff: int | None = None,
    *,
    role_revision: str = "",
    similarity: float = PAIR_SIMILARITY,
    view_size: ViewSize = utf8_size,
) -> WorkBatch | None:
    if not connection.in_transaction() or not -1 <= similarity <= 1:
        raise MemoryError("invalid_input")
    state = (await connection.execute(select(memory_state))).mappings().one()
    bound = _bound(cast(int, state["leaf_count"]), cutoff)
    now = datetime.now(UTC)
    work = memory_compaction_work
    query = (
        select(work)
        .outerjoin(memory_node, memory_node.c.id == work.c.node_id)
        .where(
            work.c.kind.in_(("leaf", "pair")),
            work.c.state == "pending",
            work.c.due <= now,
            _compaction_at_cutoff(bound),
        )
        .order_by(work.c.id)
        .limit(COMPACTION_READY_WINDOW)
        .with_for_update(of=work, skip_locked=True)
    )
    rows = (await connection.execute(query)).mappings().all()
    if not rows:
        if not await _discover_leaves(connection, bound):
            return None
        rows = (await connection.execute(query)).mappings().all()
    copies: list[WorkTask] = []
    progressed = False
    for row in rows:
        task = await _stage_work(
            connection,
            row,
            cutoff=bound,
            ready=min(bound, cast(int, state["view_through"])),
            similarity=similarity,
            role_revision=role_revision,
            view_size=view_size,
            now=now,
        )
        if task is None:
            progressed = True
        elif utf8_size(task.source) <= NODE_HARD_BYTES:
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
    children: tuple[int, ...],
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
                {"child_id": child, "parent_id": node.id, "side": side}
                for side, child in enumerate(children)
            ],
        )
    await connection.execute(
        insert(memory_compaction_work).values(
            kind="embedding" if match_text else "pair",
            node_id=node.id,
            state="pending" if match_text else "done",
        )
    )
    return node


async def complete_compaction(
    connection: AsyncConnection, batch: WorkBatch, results: Mapping[int, str]
) -> tuple[GraphNode, ...]:
    expected = {task.work_id for task in batch.tasks}
    tasks = (*batch.copies, *batch.tasks)
    if set(results) != expected or len({task.work_id for task in tasks}) != len(tasks):
        raise MemoryError("invalid_input")
    # Read/lock work before taking the admission lock. Preparation takes a
    # work lock but ordinarily does not lock archive state.
    rows = {
        task.work_id: await _work_row(connection, task.work_id)
        for task in sorted(tasks, key=lambda task: task.work_id)
    }
    state = await lock_state(connection)
    accepted: list[GraphNode] = []
    leaves = False
    for task in tasks:
        row = rows[task.work_id]
        packet = cast(dict[str, object] | None, row["packet"])
        if packet is None or _digest(packet) != task.input_digest:
            continue
        if row["state"] == "done":
            if row["result_node_id"] is not None:
                prior = await graph_node(
                    connection,
                    cast(int, row["result_node_id"]),
                    cutoff=cast(int, state["leaf_count"]),
                    revision=cast(int, row["result_node_id"]),
                )
                if prior is None:
                    raise MemoryError("source_conflict")
                accepted.append(prior)
            continue
        if row["state"] != "pending" or row["claim"] != task.claim:
            continue
        copied = task.work_id not in expected
        source = cast(str, packet["source"])
        if copied != (utf8_size(source) <= NODE_HARD_BYTES):
            raise MemoryError("invalid_input")
        candidate = source if copied else results[task.work_id].strip()
        text = bounded_text(candidate, NODE_HARD_BYTES)
        ids = tuple(int(value) for value in cast(list[str], packet["children"]))
        position = cast(int | None, row["leaf_position"])
        if position is not None:
            level = 0
            first = last = position
            leaves = True
        else:
            if len(ids) != 2 or not await _unconsumed(connection, ids):
                # A competitor may have consumed either child. Keep the still
                # unconsumed anchor eligible for a new proposal.
                await _change_work(
                    connection,
                    task.work_id,
                    packet=None,
                    claim=None,
                    attempts=0,
                    error=None,
                    due=datetime.now(UTC),
                )
                continue
            children = await graph_nodes(
                connection,
                ids,
                cutoff=int(cast(str, packet["cutoff"])),
                revision=max(ids),
            )
            if len(children) != 2 or children[ids[0]].level != children[ids[1]].level:
                raise MemoryError("source_conflict")
            level = children[ids[0]].level + 1
            first = min(node.first_position for node in children.values())
            last = max(node.last_position for node in children.values())
        node = await _store_node(
            connection,
            level=level,
            position=position,
            first=first,
            last=last,
            text=text,
            match_text=cast(str, packet["match_text"]) if copied else text,
            children=ids,
        )
        await _change_work(
            connection,
            task.work_id,
            state="done",
            claim=None,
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
    packet = cast(dict[str, object] | None, row["packet"])
    if (
        row["state"] != "pending"
        or row["claim"] != claim
        or packet is None
        or _digest(packet) != digest
    ):
        return False
    if not 0 <= defer_seconds <= 86400:
        raise MemoryError("invalid_input")
    attempts = cast(int, row["attempts"]) + int(charge)
    await _change_work(
        connection,
        cast(int, row["id"]),
        state="failed" if permanent or attempts >= COMPACTION_CALLS else "pending",
        attempts=attempts,
        error=bounded_text(code, 240),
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


async def retry_compression(connection: AsyncConnection, work_id: int) -> bool:
    row = await _work_row(connection, work_id)
    if row["state"] != "failed":
        return False
    packet = cast(dict[str, object] | None, row["packet"])
    if row["kind"] == "pair" and packet is not None:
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


async def _offer_node(
    connection: AsyncConnection,
    work_id: int,
    node_id: int,
    model: str,
    vector: list[float],
) -> None:
    # Offer count is advanced inside the same state-locked transaction as the
    # vector, readiness, and pairing job. Completion order is readiness order.
    order = await connection.scalar(
        update(memory_state)
        .where(memory_state.c.id == 1)
        .values(offer_count=memory_state.c.offer_count + 1)
        .returning(memory_state.c.offer_count)
    )
    if order is None:
        raise MemoryError("source_conflict")
    changed = await connection.execute(
        update(memory_node)
        .where(memory_node.c.id == node_id, memory_node.c.offer_order.is_(None))
        .values(offer_order=order, embedding_model=model, embedding=vector)
    )
    if changed.rowcount != 1:
        raise MemoryError("source_conflict")
    await connection.execute(
        insert(memory_compaction_work).values(kind="pair", node_id=node_id)
    )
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
                    await _offer_node(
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
        await _offer_node(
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


async def compaction_due(
    connection: AsyncConnection, cutoff: int | None = None
) -> datetime | None:
    state = (await connection.execute(select(memory_state))).mappings().one()
    bound = _bound(cast(int, state["leaf_count"]), cutoff)
    if bound > state["leaf_scheduled_through"]:
        return datetime.now(UTC)
    work = memory_compaction_work
    return cast(
        datetime | None,
        await connection.scalar(
            select(func.min(work.c.due))
            .outerjoin(memory_node, memory_node.c.id == work.c.node_id)
            .where(
                work.c.kind != "embedding",
                work.c.state == "pending",
                _compaction_at_cutoff(bound),
            )
        ),
    )


async def compaction_status(connection: AsyncConnection, cutoff: int | None = None):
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
        for kind in ("leaf", "embedding", "pair")
    }
    for kind, status, count in grouped:
        counts[kind][status] = int(count)
    failed = (
        (
            await connection.execute(
                select(
                    work.c.id,
                    work.c.kind,
                    work.c.leaf_position,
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
    due = await compaction_due(connection, bound)
    return {
        "through": min(bound, cast(int, state["view_through"])),
        "admitted_through": bound,
        "work": counts,
        "failed_jobs": [dict(row) for row in failed],
        "next_compaction_at": due.isoformat() if due is not None else None,
    }


async def verify_pairing(connection: AsyncConnection, cutoff: int) -> dict[str, int]:
    state = (await connection.execute(select(memory_state))).mappings().one()
    bound = _bound(cast(int, state["leaf_count"]), cutoff)
    if bound > state["view_through"]:
        raise MemoryError("compaction_blocked")
    node = memory_node
    edge = memory_node_child
    work = memory_compaction_work
    awaiting = await connection.scalar(
        select(
            exists(
                select(work.c.id)
                .outerjoin(node, node.c.id == work.c.node_id)
                .where(_work_at_cutoff(bound), work.c.state != "done")
            )
        )
    )
    if awaiting:
        raise MemoryError("compaction_blocked")
    exact = int(
        await connection.scalar(
            select(func.count()).select_from(node).where(node.c.leaf_position < bound)
        )
        or 0
    )
    if exact != bound:
        raise MemoryError("source_conflict")
    child = node.alias("child")
    child_a = edge.alias("child_a")
    child_b = edge.alias("child_b")
    left = child.alias("left_node")
    right = child.alias("right_node")
    invalid = await connection.scalar(
        select(
            exists(
                select(node.c.id)
                .outerjoin(
                    child_a, and_(child_a.c.parent_id == node.c.id, child_a.c.side == 0)
                )
                .outerjoin(
                    child_b, and_(child_b.c.parent_id == node.c.id, child_b.c.side == 1)
                )
                .outerjoin(left, left.c.id == child_a.c.child_id)
                .outerjoin(right, right.c.id == child_b.c.child_id)
                .where(
                    node.c.last_position < bound,
                    or_(
                        and_(
                            node.c.level == 0,
                            or_(left.c.id.is_not(None), right.c.id.is_not(None)),
                        ),
                        and_(
                            node.c.level > 0,
                            or_(
                                left.c.id.is_(None),
                                right.c.id.is_(None),
                                left.c.level != node.c.level - 1,
                                right.c.level != node.c.level - 1,
                                node.c.first_position
                                != func.least(
                                    left.c.first_position, right.c.first_position
                                ),
                                node.c.last_position
                                != func.greatest(
                                    left.c.last_position, right.c.last_position
                                ),
                                left.c.first_position > right.c.first_position,
                            ),
                        ),
                        ~exists(
                            select(work.c.id).where(
                                work.c.kind == "pair",
                                work.c.node_id == node.c.id,
                                work.c.state == "done",
                            )
                        ),
                        and_(node.c.match_text != "", node.c.offer_order.is_(None)),
                    ),
                )
            )
        )
    )
    if invalid:
        raise MemoryError("source_conflict")
    parents = int(
        await connection.scalar(
            select(func.count())
            .select_from(node)
            .where(node.c.last_position < bound, node.c.level > 0)
        )
        or 0
    )
    return {
        "cutoff": bound,
        "leaves": exact,
        "parents": parents,
        "roots": exact - parents,
    }


async def rebuild(connection: AsyncConnection) -> None:
    await lock_state(connection)
    await connection.execute(delete(memory_compaction_work))
    await connection.execute(delete(memory_node_child))
    await connection.execute(delete(memory_node))
    await connection.execute(
        update(memory_state)
        .where(memory_state.c.id == 1)
        .values(view_through=0, leaf_scheduled_through=0, offer_count=0)
    )
