from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import cast
from uuid import UUID

from llm_tools import prompt_json_text
from sqlalchemy import BigInteger, and_, exists, func, literal, select
from sqlalchemy.engine import RowMapping
from sqlalchemy.ext.asyncio import AsyncConnection
from sqlalchemy.sql import ColumnElement, Select

from .policy import COMPACT_UPPER_BYTES
from .schema import (
    memory_leaf,
    memory_log,
    memory_node,
    memory_node_child,
    nonblank_text,
)

type ViewSize = Callable[[str], int]


@dataclass(frozen=True, slots=True)
class SingleSource:
    conversation_id: UUID
    first_sequence: int


@dataclass(frozen=True, slots=True)
class OrdinaryBlock(SingleSource):
    start_slot: int


_NODE_FIELDS = (
    memory_node.c.id,
    memory_node.c.level,
    memory_node.c.first_position,
    memory_node.c.last_position,
    memory_node.c.leaf_position,
    memory_node.c.text,
    memory_node.c.match_text,
    memory_node.c.conversation_id,
    memory_node.c.first_sequence,
    memory_node.c.start_slot,
    memory_node.c.activity_at,
    memory_node.c.activity_is_receipt,
)


@dataclass(frozen=True, slots=True)
class GraphNode:
    id: int
    level: int
    first_position: int
    last_position: int
    leaf_position: int | None
    text: str
    match_text: str
    origin: SingleSource | None
    activity_at: datetime
    activity_is_receipt: bool

    @property
    def count(self) -> int:
        return 1 << self.level

    @property
    def handle(self) -> str:
        if self.leaf_position is not None:
            return f"leaf:{self.leaf_position}"
        return f"parent:{self.id}"


def graph_entry(row: RowMapping) -> GraphNode:
    origin = None
    if row["conversation_id"] is not None:
        chat = cast(UUID, row["conversation_id"])
        sequence = cast(int, row["first_sequence"])
        slot = cast(int | None, row["start_slot"])
        origin = (
            SingleSource(chat, sequence)
            if slot is None
            else OrdinaryBlock(chat, sequence, slot)
        )
    return GraphNode(
        cast(int, row["id"]),
        cast(int, row["level"]),
        cast(int, row["first_position"]),
        cast(int, row["last_position"]),
        cast(int | None, row["leaf_position"]),
        cast(str, row["text"]),
        cast(str, row["match_text"]),
        origin,
        cast(datetime, row["activity_at"]),
        cast(bool, row["activity_is_receipt"]),
    )


async def graph_revision(connection: AsyncConnection) -> int:
    return int(await connection.scalar(select(func.max(memory_node.c.id))) or 0)


async def graph_nodes(
    connection: AsyncConnection,
    ids: Sequence[int],
    *,
    cutoff: int,
    revision: int,
) -> dict[int, GraphNode]:
    if not ids:
        return {}
    rows = await connection.execute(
        select(*_NODE_FIELDS).where(
            memory_node.c.id.in_(ids),
            memory_node.c.id <= revision,
            memory_node.c.last_position < cutoff,
        )
    )
    nodes = tuple(graph_entry(row) for row in rows.mappings())
    return {node.id: node for node in nodes}


async def graph_node(
    connection: AsyncConnection, id: int, *, cutoff: int, revision: int
) -> GraphNode | None:
    return (await graph_nodes(connection, (id,), cutoff=cutoff, revision=revision)).get(
        id
    )


def free_node(id: ColumnElement[int] | int, revision: int) -> ColumnElement[bool]:
    return ~exists().where(
        memory_node_child.c.child_id == id, memory_node_child.c.parent_id <= revision
    ).correlate(memory_node)


def pairable() -> ColumnElement[bool]:
    return and_(
        nonblank_text(memory_node.c.match_text),
        (memory_node.c.level > 0) | memory_node.c.start_slot.is_(None),
    )


def semantic_peers(
    anchor: GraphNode, cutoff: int, revision: int
) -> ColumnElement[bool]:
    node = memory_node.c
    sibling_table = memory_node.alias("fixed_sibling")
    sibling = sibling_table.c
    edge = memory_node_child.alias("sibling_parent").c
    width = literal(1, BigInteger).bitwise_lshift(node.level)
    fixed_ready = (
        exists()
        .where(
            sibling.conversation_id == node.conversation_id,
            sibling.level == node.level,
            sibling.start_slot == node.start_slot.bitwise_xor(width),
            sibling.id <= revision,
            sibling.last_position < cutoff,
            ~exists()
            .where(edge.child_id == sibling.id, edge.parent_id <= revision)
            .correlate(sibling_table),
        )
        .correlate(memory_node)
    )
    return and_(
        node.id < anchor.id,
        node.level == anchor.level,
        node.last_position < cutoff,
        pairable(),
        free_node(node.id, revision),
        ~fixed_ready,
    )


async def fixed_sibling(
    connection: AsyncConnection, node: GraphNode, cutoff: int, revision: int
) -> GraphNode | None:
    block = node.origin
    if not isinstance(block, OrdinaryBlock):
        return None
    row = (
        (
            await connection.execute(
                select(*_NODE_FIELDS).where(
                    memory_node.c.conversation_id == block.conversation_id,
                    memory_node.c.level == node.level,
                    memory_node.c.start_slot == (block.start_slot ^ node.count),
                    memory_node.c.id <= revision,
                    memory_node.c.last_position < cutoff,
                    free_node(memory_node.c.id, revision),
                )
            )
        )
        .mappings()
        .one_or_none()
    )
    return None if row is None else graph_entry(row)


def parent_origin(
    left: GraphNode, right: GraphNode, *, fixed: bool
) -> SingleSource | None:
    a, b = left.origin, right.origin
    if a is None or b is None or a.conversation_id != b.conversation_id:
        return None
    first_sequence = min(a.first_sequence, b.first_sequence)
    if fixed:
        assert isinstance(a, OrdinaryBlock)
        return OrdinaryBlock(a.conversation_id, first_sequence, a.start_slot)
    return SingleSource(a.conversation_id, first_sequence)


async def preceding_group(
    connection: AsyncConnection, position: int, before: int, revision: int
) -> GraphNode | None:
    ancestor = (
        select(memory_node.c.id)
        .where(memory_node.c.leaf_position == position, memory_node.c.id <= revision)
        .cte(recursive=True)
    )
    ancestor = ancestor.union_all(
        select(memory_node.c.id)
        .join(memory_node_child, memory_node_child.c.parent_id == memory_node.c.id)
        .join(ancestor, ancestor.c.id == memory_node_child.c.child_id)
        .where(memory_node.c.last_position < before, memory_node.c.id <= revision)
    )
    row = (
        (
            await connection.execute(
                select(*_NODE_FIELDS)
                .where(memory_node.c.id.in_(select(ancestor.c.id)))
                .order_by(memory_node.c.level.desc())
                .limit(1)
            )
        )
        .mappings()
        .one_or_none()
    )
    return None if row is None else graph_entry(row)


async def graph_edges(
    connection: AsyncConnection, *, parents: Sequence[int]
) -> dict[int, tuple[int, ...]]:
    if not parents:
        return {}
    rows = await connection.execute(
        select(memory_node_child.c.parent_id, memory_node_child.c.child_id)
        .where(memory_node_child.c.parent_id.in_(parents))
        .order_by(memory_node_child.c.parent_id, memory_node_child.c.side)
    )
    result: dict[int, list[int]] = {}
    for parent_id, child_id in rows.tuples():
        result.setdefault(parent_id, []).append(child_id)
    return {parent: tuple(children) for parent, children in result.items()}


async def graph_children(
    connection: AsyncConnection, id: int, *, cutoff: int, revision: int
) -> tuple[GraphNode, ...]:
    parent = await graph_node(connection, id, cutoff=cutoff, revision=revision)
    if parent is None or parent.level == 0:
        return ()
    ids = (await graph_edges(connection, parents=(id,))).get(id, ())
    children = await graph_nodes(connection, ids, cutoff=cutoff, revision=revision)
    return tuple(children[child] for child in ids if child in children)


def _frontier(
    start: int, cutoff: int, revision: int, exclude_syntheses: bool
) -> Select[tuple[object, ...]]:
    parent = memory_node.alias("eligible_parent")
    parent_edge = memory_node_child.alias("parent_edge")
    inside = (
        memory_node.c.id <= revision,
        memory_node.c.first_position >= start,
        memory_node.c.last_position < cutoff,
    )
    parent_inside = and_(
        parent.c.id <= revision,
        parent.c.first_position >= start,
        parent.c.last_position < cutoff,
    )
    if exclude_syntheses:
        # Follow actual edges. A synthesis between two siblings is not their evidence.
        tainted = (
            select(memory_node.c.id.label("id"))
            .join(memory_leaf, memory_leaf.c.position == memory_node.c.leaf_position)
            .join(memory_log, memory_log.c.id == memory_leaf.c.note_id)
            .where(*inside, memory_log.c.synthesis.is_not(None))
            .cte(recursive=True)
        )
        tainted = tainted.union(
            select(memory_node_child.c.parent_id)
            .join(tainted, memory_node_child.c.child_id == tainted.c.id)
            .where(memory_node_child.c.parent_id <= revision)
        )
        inside = (*inside, memory_node.c.id.not_in(select(tainted.c.id)))
        parent_inside = and_(parent_inside, parent.c.id.not_in(select(tainted.c.id)))
    return select(memory_node).where(
        *inside,
        ~exists(
            select(parent_edge.c.parent_id)
            .join(parent, parent.c.id == parent_edge.c.parent_id)
            .where(parent_edge.c.child_id == memory_node.c.id, parent_inside)
        ).correlate(memory_node),
    )


async def graph_frontier(
    connection: AsyncConnection,
    *,
    cutoff: int,
    revision: int,
    start: int = 0,
    exclude_syntheses: bool = False,
) -> tuple[GraphNode, ...]:
    rows = await connection.execute(
        _frontier(start, cutoff, revision, exclude_syntheses)
        .with_only_columns(*_NODE_FIELDS)
        .order_by(memory_node.c.first_position, memory_node.c.id)
    )
    return tuple(graph_entry(row) for row in rows.mappings())


async def graph_frontier_ids(
    connection: AsyncConnection, *, cutoff: int, revision: int
) -> tuple[tuple[int, int, int, int], ...]:
    rows = await connection.execute(
        _frontier(0, cutoff, revision, False)
        .with_only_columns(
            memory_node.c.id,
            memory_node.c.level,
            memory_node.c.first_position,
            memory_node.c.last_position,
        )
        .order_by(memory_node.c.first_position, memory_node.c.id)
    )
    return tuple(rows.tuples())


async def compaction_context(
    connection: AsyncConnection, cutoff: int, view_size: ViewSize
) -> str:
    if cutoff == 0:
        return ""
    # At most this many nonempty rows can contribute, even when all nodes are leaves.
    query = (
        _frontier(0, cutoff, await graph_revision(connection), False)
        .with_only_columns(
            memory_node.c.id, memory_node.c.leaf_position, memory_node.c.text
        )
        .order_by(memory_node.c.first_position.desc(), memory_node.c.id.desc())
        .execution_options(yield_per=128)
    )
    lines: list[str] = []
    size = 0
    async with connection.stream(query) as rows:
        async for id, leaf, body in rows.tuples():
            handle = f"parent:{id}" if leaf is None else f"leaf:{leaf}"
            line = f"{handle}|{prompt_json_text(body)}\n"
            size += view_size(line) - view_size("")
            if size > COMPACT_UPPER_BYTES:
                break
            lines.append(line)
    context = "".join(reversed(lines))
    while lines and view_size(context) > COMPACT_UPPER_BYTES:
        lines.pop()
        context = "".join(reversed(lines))
    return context
