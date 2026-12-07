from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import cast

from llm_tools import prompt_json_text
from sqlalchemy import and_, exists, func, select
from sqlalchemy.engine import RowMapping
from sqlalchemy.ext.asyncio import AsyncConnection
from sqlalchemy.sql import Select

from .policy import COMPACT_UPPER_BYTES
from .schema import memory_leaf, memory_log, memory_node, memory_node_child

type ViewSize = Callable[[str], int]

_NODE_FIELDS = (
    memory_node.c.id,
    memory_node.c.level,
    memory_node.c.first_position,
    memory_node.c.last_position,
    memory_node.c.leaf_position,
    memory_node.c.text,
)


@dataclass(frozen=True, slots=True)
class GraphNode:
    id: int
    level: int
    first_position: int
    last_position: int
    leaf_position: int | None
    text: str

    @property
    def count(self) -> int:
        return 1 << self.level

    @property
    def handle(self) -> str:
        if self.leaf_position is not None:
            return f"leaf:{self.leaf_position}"
        return f"parent:{self.id}"


def graph_entry(row: RowMapping) -> GraphNode:
    return GraphNode(
        cast(int, row["id"]),
        cast(int, row["level"]),
        cast(int, row["first_position"]),
        cast(int, row["last_position"]),
        cast(int | None, row["leaf_position"]),
        cast(str, row["text"]),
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
