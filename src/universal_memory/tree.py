from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from functools import cmp_to_key
from itertools import pairwise
from typing import cast

from llm_tools import prompt_json_text
from sqlalchemy import insert, null, select, tuple_, update
from sqlalchemy.engine import RowMapping
from sqlalchemy.ext.asyncio import AsyncConnection

from .archive import lock_state
from .policy import (
    ARCHIVE_GENERATION,
    COMPACT_LOWER_BYTES,
    COMPACT_UPPER_BYTES,
    COMPACTION_BATCH_SIZE,
    COMPACTION_READY_WINDOW,
    MAIN_LOWER_BYTES,
    MAIN_UPPER_BYTES,
    NODE_HARD_BYTES,
    bounded_text,
    canonical_json,
)
from .schema import (
    memory_leaf,
    memory_log,
    memory_node,
    memory_state,
    source_conversation,
    source_record,
)
from .types import (
    ArchiveGeneration,
    CompactionBatch,
    CompactionTask,
    Node,
)

type Key = tuple[int, int]
type ViewSize = Callable[[str], int]


def key(start: int, count: int) -> Key:
    return count.bit_length() - 1, start // count


def node(key: Key, text: str) -> Node:
    level, index = key
    return Node(start=index * 2**level, count=2**level, text=text)


def render(
    nodes: Sequence[Node], through: int, *, generation: ArchiveGeneration
) -> str:
    lines = "\n".join(
        f"{item.start}+{item.count}|{prompt_json_text(item.text)}" for item in nodes
    )
    return f"historical evidence\n{lines}\ncoverage [0,{through})" + (
        f", generation={generation}" if generation != 1 else ""
    )


def rendered_size(nodes: Sequence[Node], through: int, view_size: ViewSize) -> int:
    return view_size(render(nodes, through, generation=ARCHIVE_GENERATION))


async def texts(connection: AsyncConnection, keys: Sequence[Key]) -> dict[Key, str]:
    if not keys:
        return {}
    rows = (
        (
            await connection.execute(
                select(memory_node).where(
                    tuple_(memory_node.c.level, memory_node.c.node_index).in_(keys)
                )
            )
        )
        .mappings()
        .all()
    )
    return {
        (cast(int, row["level"]), cast(int, row["node_index"])): cast(str, row["text"])
        for row in rows
    }


async def load_frontier(
    connection: AsyncConnection, parts: Sequence[Sequence[int]]
) -> list[Node]:
    keys = [(level, index) for level, index in parts]
    built = await texts(connection, keys)
    return [node(item, built[item]) for item in keys]


async def clip_nodes(
    connection: AsyncConnection, nodes: Sequence[Node], end: int
) -> list[Node]:
    result: list[Node] = []
    for item in nodes:
        right = item.start + item.count
        if item.start >= end:
            break
        if right <= end:
            result.append(item)
        else:
            child_count = item.count // 2
            child_keys = (
                key(item.start, child_count),
                key(item.start + child_count, child_count),
            )
            children = await texts(connection, child_keys)
            result.extend(
                await clip_nodes(
                    connection,
                    [node(child, children[child]) for child in child_keys],
                    end,
                )
            )
    return result


def _priority(left: tuple[int, int], right: tuple[int, int]) -> int:
    # Inclusive last-position age; exact cross-products avoid floating-point ties.
    difference = left[0] * right[1] - right[0] * left[1]
    return -1 if difference > 0 else 1 if difference < 0 else 0


async def coarsen(
    connection: AsyncConnection,
    nodes: list[Node],
    through: int,
    lower: int,
    upper: int,
    shrinking: bool,
    *,
    view_size: ViewSize,
) -> bool:
    size = rendered_size(nodes, through, view_size)
    shrinking = shrinking or size > upper
    while shrinking and size > lower:
        if not await merge_next(connection, nodes, through):
            return True
        size = rendered_size(nodes, through, view_size)
    return False


async def merge_next(
    connection: AsyncConnection, nodes: list[Node], through: int
) -> bool:
    pairs: list[tuple[int, Key, tuple[int, int]]] = []
    for index, (left, right) in enumerate(pairwise(nodes)):
        if left.count == right.count and left.start % (2 * left.count) == 0:
            pairs.append(
                (
                    index,
                    key(left.start, left.count * 2),
                    (through - left.start - 2 * left.count + 1, left.count),
                )
            )
    available = await texts(connection, [item[1] for item in pairs])
    chosen = min(
        (item for item in pairs if item[1] in available),
        default=None,
        key=cmp_to_key(lambda a, b: _priority(a[2], b[2]) or a[0] - b[0]),
    )
    if chosen is None:
        return False
    index, parent, _ = chosen
    nodes[index : index + 2] = [node(parent, available[parent])]
    return True


async def advance_views(
    connection: AsyncConnection, state: RowMapping, view_size: ViewSize
) -> None:
    through = cast(int, state["view_through"])
    main = await load_frontier(connection, state["main_parts"])
    compact = await load_frontier(connection, state["compact_parts"])
    main_shrinking = cast(bool, state["main_shrinking"])
    compact_shrinking = cast(bool, state["compact_shrinking"])
    total = cast(int, state["leaf_count"])
    while through < total:
        end = min(total, through + COMPACTION_READY_WINDOW)
        built = await texts(
            connection, [(0, position) for position in range(through, end)]
        )
        while (value := built.get((0, through))) is not None:
            leaf = Node(start=through, count=1, text=value)
            main.append(leaf)
            compact.append(leaf)
            through += 1
            main_shrinking = await coarsen(
                connection,
                main,
                through,
                MAIN_LOWER_BYTES,
                MAIN_UPPER_BYTES,
                main_shrinking,
                view_size=view_size,
            )
            compact_shrinking = await coarsen(
                connection,
                compact,
                through,
                COMPACT_LOWER_BYTES,
                COMPACT_UPPER_BYTES,
                compact_shrinking,
                view_size=view_size,
            )
        if through != end:
            break
    # Parent completion resumes unfinished shrink even with no new leaf.
    main_shrinking = await coarsen(
        connection,
        main,
        through,
        MAIN_LOWER_BYTES,
        MAIN_UPPER_BYTES,
        main_shrinking,
        view_size=view_size,
    )
    compact_shrinking = await coarsen(
        connection,
        compact,
        through,
        COMPACT_LOWER_BYTES,
        COMPACT_UPPER_BYTES,
        compact_shrinking,
        view_size=view_size,
    )
    await connection.execute(
        update(memory_state)
        .where(memory_state.c.id == 1)
        .values(
            view_through=through,
            main_parts=[list(key(item.start, item.count)) for item in main],
            compact_parts=[list(key(item.start, item.count)) for item in compact],
            main_shrinking=main_shrinking,
            compact_shrinking=compact_shrinking,
        )
    )


async def _sources(connection: AsyncConnection, keys: Sequence[Key]) -> dict[Key, str]:
    result: dict[Key, str] = {}
    leaves = [index for level, index in keys if level == 0]
    if leaves:
        rows = (
            (
                await connection.execute(
                    select(
                        memory_leaf.c.position,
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
                    .where(memory_leaf.c.position.in_(leaves))
                )
            )
            .mappings()
            .all()
        )
        result.update(
            ((0, cast(int, row["position"])), _render_leaf_source(row)) for row in rows
        )
    parents = {
        (level, index): ((level - 1, 2 * index), (level - 1, 2 * index + 1))
        for level, index in keys
        if level
    }
    children = await texts(
        connection, [child for pair in parents.values() for child in pair]
    )
    for parent, pair in parents.items():
        result[parent] = "\n".join(
            f"{item.start}+{item.count}|{item.text}"
            for item in (node(child, children[child]) for child in pair)
        )
    return result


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


class Ready:
    """Reconstruct committed nodes once, then scan a bounded window of leaves."""

    def __init__(self) -> None:
        self.built: set[Key] | None = None
        self.queued: set[Key] = set()
        self.leaf_cursor = 0

    def _parent(self, item: Key) -> None:
        assert self.built is not None
        level, index = item
        parent = (level + 1, index // 2)
        if (level, index ^ 1) in self.built and parent not in self.built:
            self.queued.add(parent)

    def _fill(self, total: int) -> None:
        assert self.built is not None
        leaves = sum(level == 0 for level, _ in self.queued)
        while leaves < COMPACTION_READY_WINDOW and self.leaf_cursor < total:
            leaf = (0, self.leaf_cursor)
            if leaf not in self.built:
                self.queued.add(leaf)
                leaves += 1
            self.leaf_cursor += 1

    async def next(
        self, connection: AsyncConnection, view_size: ViewSize
    ) -> CompactionBatch | None:
        state = (await connection.execute(select(memory_state))).mappings().one()
        total = cast(int, state["leaf_count"])
        error = state["compaction_error"]
        retry_after = error.get("retry_after") if error is not None else None
        if retry_after is not None and datetime.now(UTC) < datetime.fromisoformat(
            retry_after
        ):
            return None
        if self.built is None:
            self.built = set(
                (
                    await connection.execute(
                        select(memory_node.c.level, memory_node.c.node_index)
                    )
                ).tuples()
            )
            for item in self.built:
                self._parent(item)
        self._fill(total)
        selected: set[Key] = set()
        tasks: list[CompactionTask] = []
        copies: list[Node] = []
        while eligible := self.queued - selected:
            window = sorted(
                eligible, key=lambda item: (item[1] * 2 ** item[0], -item[0])
            )[:COMPACTION_BATCH_SIZE]
            existing = await texts(connection, window)
            if existing:
                self.queued.difference_update(existing)
                self.built.update(existing)
                for item in existing:
                    self._parent(item)
                self._fill(total)
                continue
            originals = await _sources(connection, window)
            for item in window:
                original = originals[item]
                if len(original.encode()) <= NODE_HARD_BYTES:
                    if len(copies) == COMPACTION_READY_WINDOW:
                        break
                    copies.append(node(item, original))
                else:
                    if len(tasks) == COMPACTION_BATCH_SIZE:
                        break
                    level, index = item
                    count = 2**level
                    tasks.append(
                        CompactionTask(
                            start=index * count, count=count, source=original
                        )
                    )
                selected.add(item)
            else:
                continue
            break
        if not selected:
            return None
        context_through = min(
            state["view_through"], min((task.start for task in tasks), default=0)
        )
        compact = await load_frontier(connection, state["compact_parts"])
        prefix = await clip_nodes(connection, compact, context_through)
        fitting: list[Node] = []
        actual = 0
        for item in prefix:
            if (
                rendered_size([*fitting, item], item.start + item.count, view_size)
                > COMPACT_UPPER_BYTES
            ):
                break
            fitting.append(item)
            actual = item.start + item.count
        return CompactionBatch(
            tasks=tuple(tasks),
            copies=tuple(copies),
            context=render(fitting, actual, generation=ARCHIVE_GENERATION),
        )


async def complete_compaction(
    connection: AsyncConnection,
    batch: CompactionBatch,
    results: Sequence[Node],
    view_size: ViewSize,
) -> None:
    state = await lock_state(connection)
    accepted = {key(copy.start, copy.count): copy.text for copy in batch.copies}
    for result in results:
        accepted[key(result.start, result.count)] = bounded_text(
            result.text.strip(), NODE_HARD_BYTES
        )
    await connection.execute(
        insert(memory_node),
        [
            {"level": level, "node_index": index, "text": text}
            for (level, index), text in accepted.items()
        ],
    )
    error = state["compaction_error"]
    if error is not None and key(error["start"], error["count"]) in accepted:
        await connection.execute(
            update(memory_state)
            .where(memory_state.c.id == 1)
            .values(compaction_error=null())
        )
    await advance_views(connection, state, view_size)


async def park_compaction(connection: AsyncConnection, task: CompactionTask) -> None:
    state = await lock_state(connection)
    existing = state["compaction_error"]
    attempts = (existing.get("attempts") or 1) + 1 if existing is not None else 1
    retry_after = datetime.now(UTC) + timedelta(
        minutes=min(5 * 2 ** (attempts - 1), 60)
    )
    await connection.execute(
        update(memory_state)
        .where(memory_state.c.id == 1)
        .values(
            compaction_error={
                "start": task.start,
                "count": task.count,
                "attempts": attempts,
                "retry_after": retry_after.isoformat(),
            }
        )
    )
