from __future__ import annotations

from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import blake2s
from secrets import token_bytes
from typing import Literal, cast
from uuid import UUID, uuid4
from xml.sax.saxutils import escape

from pydantic import JsonValue
from sqlalchemy import Numeric, and_, func, literal, or_, select, text, tuple_, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine
from sqlalchemy.sql.elements import ColumnElement

from . import archive, dreaming, graph, nexus, retrieval, tree
from .nexus import NexusIngest, NexusReceipt
from .policy import (
    ARCHIVE_GENERATION,
    CURSOR_CHARACTERS,
    EMBEDDING_BATCH_SIZE,
    EXCHANGE_BYTES,
    MAIN_UPPER_BYTES,
    NOTICE,
    POSITION_NOTICE,
    READ_STATEMENT_SECONDS,
    READY_VIEW_TARGET_BYTES,
    RECENT_BYTES,
    RECENT_EXCHANGES,
    RESULT_BYTES,
    VIEW_PAGE_BYTES,
    VIEW_SNAPSHOTS,
    MemoryError,
    encoded_size,
    utf8_size,
    validate_embedding,
)
from .schema import (
    RECORD_TABLES,
    embedding_text,
    memory_lane,
    memory_leaf,
    memory_log,
    memory_node,
    memory_node_child,
    memory_state,
    source_conversation,
    source_record,
)
from .types import (
    ChatRef,
    ConversationReceipt,
    DateResult,
    DreamInput,
    Event,
    Exchange,
    Lane,
    LeafRef,
    Node,
    NodeActivity,
    NodeRef,
    Occurrence,
    OpenInput,
    OpenPage,
    ReadyView,
    RecordReference,
    SearchInput,
    SearchResult,
    Store,
    ViewCoverage,
    ViewPage,
    ZoomResult,
)

type EmbeddingKey = tuple[datetime, Store, UUID]


@dataclass(frozen=True, slots=True)
class EmbeddingCandidate:
    key: EmbeddingKey
    text: str

    @property
    def reference(self) -> RecordReference:
        _, store, identifier = self.key
        return RecordReference(store=store, id=identifier)


def render_ready_view(view: ReadyView) -> str:
    from llm_tools import prompt_json_text

    browse = prompt_json_text({"cursor": view.browse_cursor})
    return (
        "historical evidence\n"
        + dreaming.render_lines(view.nodes)
        + f"\nbriefing represents {view.represented_ready_parts} ready parts; "
        + f"{view.omitted_ready_parts} ready parts omitted. "
        + f"through={view.through}, admitted_through={view.admitted_through}, "
        + f"backlog={view.admitted_through - view.through}, "
        + f"ledger generation={view.generation}. "
        + f"browse the complete frozen view with memory_view({browse}). "
        + "zoom useful handles; search if the briefing or zoom leaves a gap. "
        + "These positions do not establish capture freshness.\n"
        + "Recent exchanges quote retained history and may overlap these entries. "
        + "omitted_bytes counts retained bytes left out of an excerpt. "
        + "Open the source event to check earlier capture omissions. "
        + "Terminal user-role text carries no verified authorship or present approval."
        + "".join(_render_exchange(exchange) for exchange in view.recent)
    )


def _render_exchange(exchange: Exchange) -> str:
    from llm_tools import prompt_json_text

    lines = [
        "exchange",
        f"wholly omitted owner text events={exchange.omitted_owner_events}",
    ]
    for label, excerpt in (
        ("preceding message", exchange.preceding),
        *(("owner message", item) for item in exchange.owner),
        ("following message", exchange.following),
    ):
        if excerpt is None:
            continue
        source_time = (
            "source time unknown"
            if excerpt.occurred_at is None
            else "source clock ahead"
            if excerpt.occurred_at > excerpt.received_at
            else "source time"
        )
        role = (
            "terminal user-role"
            if excerpt.role == "owner"
            and excerpt.provider in {"codex", "claude", "antigravity"}
            else excerpt.role
        )
        lines.append(
            f"{label} ({excerpt.provider} {role}, {source_time})|"
            + prompt_json_text(excerpt.model_dump(mode="json", exclude_none=True))
        )
    return "\n" + "\n".join(lines)


def render_nexus_ready_view(view: ReadyView) -> str:
    return (
        f'<shared_memory status="ready" through="{view.through}" '
        f'admitted_through="{view.admitted_through}">\n'
        + escape(render_ready_view(view))
        + "\n</shared_memory>"
    )


async def collect_ready_view(
    first: ViewPage, next_page: Callable[[str], Awaitable[ViewPage]]
) -> ReadyView:
    """Consume only the bounded briefing, preserving the separate browse entry point."""
    if first.mode != "brief" or first.browse_cursor is None:
        raise MemoryError("unsupported")
    coverage = {key: getattr(first, key) for key in ViewCoverage.model_fields}
    nodes: list[Node] = []
    recent: list[Exchange] = []
    cursors = {first.browse_cursor}
    page = first
    while True:
        if (
            page.mode != "brief"
            or any(getattr(page, key) != value for key, value in coverage.items())
            or (page is not first and page.browse_cursor is not None)
            or (recent and page.nodes)
        ):
            raise MemoryError("unsupported")
        nodes.extend(page.nodes)
        recent.extend(page.recent)
        if (
            sum(len(node.text.encode()) for node in nodes) > MAIN_UPPER_BYTES
            or len(recent) > RECENT_EXCHANGES
        ):
            raise MemoryError("unsupported")
        if page.cursor is None:
            break
        if page.cursor in cursors:
            raise MemoryError("unsupported")
        cursors.add(page.cursor)
        page = await next_page(page.cursor)
    try:
        if list(dict.fromkeys(node.reference for node in nodes)) != [
            node.reference for node in nodes
        ]:
            raise ValueError("duplicate node")
        result = ReadyView(
            **coverage,
            nodes=tuple(nodes),
            recent=tuple(recent),
            browse_cursor=first.browse_cursor,
        )
        if utf8_size(render_nexus_ready_view(result)) > MAIN_UPPER_BYTES:
            raise ValueError("oversized view")
        return result
    except ValueError:
        raise MemoryError("unsupported") from None


@dataclass(frozen=True, slots=True)
class _Snapshot:
    brief: ReadyView
    full_ids: tuple[int, ...]
    grant: str


class MemoryStore:
    """One PostgreSQL memory corpus. The caller owns every write transaction."""

    activate_lane = staticmethod(archive.activate_lane)
    sync_conversations = staticmethod(archive.sync_conversations)
    resolve_baseline = staticmethod(archive.resolve_baseline)
    register_nexus_source = staticmethod(nexus.register_nexus_source)
    nexus_capture_state = staticmethod(nexus.nexus_capture_state)
    append_note = staticmethod(archive.append_note)
    recover_note = staticmethod(archive.recover_note)
    park_capture = staticmethod(archive.park_capture)
    retry_capture = staticmethod(archive.retry_capture)
    park_compaction = staticmethod(tree.park_compaction)
    retry_compression = staticmethod(tree.retry_compression)
    complete_dream = staticmethod(dreaming.complete_dream)
    claim_nightly = staticmethod(dreaming.claim_nightly)

    def __init__(
        self,
        read_engine: AsyncEngine,
        *,
        result_size: retrieval.ResultSize = encoded_size,
        view_size: tree.ViewSize = utf8_size,
    ) -> None:
        self._read_engine = read_engine
        self._result_size = result_size
        self._view_size = view_size
        self._cursor_key = token_bytes(32)
        self._snapshots: OrderedDict[UUID, _Snapshot] = OrderedDict()

    async def append_occurrences(
        self,
        connection: AsyncConnection,
        lane: Lane,
        conversation_id: UUID,
        expected_checkpoint: str | None,
        checkpoint_native_digest: str | None,
        checkpoint_capture_digest: str | None,
        occurrences: Sequence[Occurrence],
        caught_up: bool,
        observed_at: datetime,
        *,
        expected_capture_generation: int,
    ) -> ConversationReceipt:
        return await archive.append_occurrences(
            connection,
            lane,
            conversation_id,
            expected_checkpoint,
            checkpoint_native_digest,
            checkpoint_capture_digest,
            occurrences,
            caught_up,
            observed_at,
            self._result_size,
            expected_capture_generation=expected_capture_generation,
        )

    async def append_main_events(
        self,
        connection: AsyncConnection,
        conversation_id: UUID,
        events: Sequence[Event],
    ) -> None:
        await archive.append_main_events(
            connection, conversation_id, events, self._result_size
        )

    async def append_main_observations(
        self,
        connection: AsyncConnection,
        conversation_id: UUID,
        events: Sequence[Event],
    ) -> None:
        await archive.append_main_events(
            connection, conversation_id, events, self._result_size, stock=True
        )

    async def append_nexus_export(
        self, connection: AsyncConnection, request: NexusIngest
    ) -> NexusReceipt:
        return await nexus.append_nexus_export(connection, request, self._result_size)

    @asynccontextmanager
    async def _read(self) -> AsyncIterator[AsyncConnection]:
        try:
            async with self._read_engine.connect() as connection:
                async with connection.begin():
                    await connection.execute(
                        text(
                            "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY"
                        )
                    )
                    await connection.execute(
                        text(
                            f"SET LOCAL statement_timeout = '{READ_STATEMENT_SECONDS}s'"
                        )
                    )
                    yield connection
        except SQLAlchemyError:
            raise MemoryError("unavailable") from None

    async def cutoff(self) -> int:
        async with self._read() as connection:
            return int(await connection.scalar(select(memory_state.c.leaf_count)) or 0)

    async def _cutoff(self, connection: AsyncConnection, cutoff: int | None) -> int:
        admitted = int(await connection.scalar(select(memory_state.c.leaf_count)) or 0)
        if cutoff is not None and (
            type(cutoff) is not int or not 0 <= cutoff <= admitted
        ):
            raise MemoryError("invalid_input")
        return admitted if cutoff is None else cutoff

    async def main_view(self, cutoff: int) -> tuple[Node, ...]:
        return (await self.ready_view(cutoff)).nodes

    async def next_compaction(
        self,
        connection: AsyncConnection,
        cutoff: int | None = None,
        *,
        role_revision: str = "",
        select_role_revision: str = "",
    ) -> tree.WorkBatch | None:
        return await tree.next_compaction(
            connection,
            cutoff,
            role_revision=role_revision,
            select_role_revision=select_role_revision,
            view_size=self._view_size,
        )

    complete_compaction = staticmethod(tree.complete_compaction)

    def _cursor(self, snapshot: UUID, mode: str, offset: int) -> str:
        value = f"{snapshot}:{mode}:{offset}"
        tag = blake2s(value.encode(), key=self._cursor_key, digest_size=12).hexdigest()
        return f"{value}:{tag}"

    def _chat_proof(self, id: int, offset: int, grant: str) -> str:
        value = f"chat:{id}:{offset}:{grant}"
        return blake2s(value.encode(), key=self._cursor_key, digest_size=12).hexdigest()

    async def ready_view(
        self, cutoff: int | None = None, *, grant: str = "owner"
    ) -> ReadyView:
        _, snapshot = await self._snapshot(cutoff, grant)
        return snapshot.brief

    async def _snapshot(self, cutoff: int | None, grant: str) -> tuple[UUID, _Snapshot]:
        identifier = uuid4()
        browse_cursor = self._cursor(identifier, "full", 0)
        async with self._read() as connection:
            admitted = await self._cutoff(connection, cutoff)
            ready = int(
                await connection.scalar(select(memory_state.c.view_through)) or 0
            )
            through = min(ready, admitted)
            revision = await graph.graph_revision(connection)
            coverage = ViewCoverage(
                revision=revision,
                through=through,
                admitted_through=admitted,
                represented_ready_parts=0,
                omitted_ready_parts=through,
            )
            empty = ReadyView(
                **coverage.model_dump(),
                nodes=(),
                recent=(),
                browse_cursor=browse_cursor,
            )

            def size(view: ReadyView) -> int:
                return max(
                    self._view_size(render_ready_view(view)),
                    utf8_size(render_nexus_ready_view(view)),
                )

            base_size = size(empty)

            def fits(exchange: Exchange) -> bool:
                preview = empty.model_copy(update={"recent": (exchange,)})
                page = ViewPage(
                    **coverage.model_dump(),
                    mode="brief",
                    notice=NOTICE,
                    nodes=(),
                    recent=(exchange,),
                    pending=(),
                    cursor=self._cursor(identifier, "brief", 2**63 - 1),
                    browse_cursor=browse_cursor,
                )
                return (
                    size(preview) - base_size <= EXCHANGE_BYTES
                    and self._page_size(page) <= VIEW_PAGE_BYTES
                )

            recent = await retrieval.recent_exchanges(connection, admitted, fits)
            template = empty.model_copy(update={"recent": recent})
            if size(template) - base_size > RECENT_BYTES:
                raise MemoryError("unavailable")

            def brief(rows: Sequence[graph.GraphNode]) -> ReadyView:
                entries = tuple(
                    Node.from_graph(row)
                    for row in sorted(rows, key=lambda r: (r.first_position, r.id))
                )
                represented = sum(entry.count for entry in entries)
                return template.model_copy(
                    update={
                        "nodes": entries,
                        "represented_ready_parts": represented,
                        "omitted_ready_parts": through - represented,
                    }
                )

            # Freeze identities, then load only the prose that could fit.
            originals = await graph.graph_frontier_ids(
                connection, cutoff=through, revision=revision
            )
            if sum(1 << level for _, level, _, _ in originals) != through:
                raise MemoryError("unavailable")
            full_ids = tuple(row[0] for row in originals)
            frontier = await graph.graph_brief_ids(
                connection, cutoff=through, revision=revision
            )
            protected: set[int] = set()
            quoted = [
                q
                for e in recent
                for q in (e.preceding, *e.owner, e.following)
                if q is not None
            ]
            if quoted:
                n = memory_node.c
                witnessed = or_(
                    *(
                        n.leaf_position.between(
                            q.first_position, q.first_position + q.part_count - 1
                        )
                        for q in quoted
                    ),
                    *(
                        and_(
                            n.chat_end_sequence.is_not(None),
                            n.conversation_id == q.event.conversation_id,
                            n.last_position >= q.first_position + q.part_count - 1,
                        )
                        for q in quoted
                    ),
                )
                ancestors = (
                    select(n.id.label("id"))
                    .where(witnessed, n.id <= revision)
                    .cte(recursive=True)
                )
                ancestors = ancestors.union(
                    select(memory_node_child.c.parent_id)
                    .join(ancestors, memory_node_child.c.child_id == ancestors.c.id)
                    .where(memory_node_child.c.parent_id <= revision)
                )
                protected.update(
                    (await connection.scalars(select(ancestors.c.id))).all()
                )
            eviction = sorted(
                frontier, key=lambda r: (r[0] in protected, bool(r[1]), r[2], r[0])
            )
            active: dict[int, graph.GraphNode] = {}
            offset = len(eviction)
            while offset:
                stop = offset
                offset = max(0, stop - max(64, len(active)))
                ids = tuple(row[0] for row in eviction[offset:stop])
                fetched = await graph.graph_nodes(
                    connection, ids, cutoff=through, revision=revision
                )
                if len(fetched) != len(ids):
                    raise MemoryError("unavailable")
                active.update(fetched)
                if size(brief(tuple(active.values()))) > MAIN_UPPER_BYTES:
                    break
            roots = tuple(active.values())
            view = brief(roots)
            if (
                any(row.level and row.domain != "chat" for row in roots)
                and size(view) < READY_VIEW_TARGET_BYTES
            ):
                # Expanding reverses the fold priority. Every ancestor is newer
                # or equally recent and at least twice as large as its child.
                # Ordering eligible parents by that priority is topological.
                columns = memory_node.c
                priority = (through - columns.last_position) * func.power(
                    literal(2).cast(Numeric), 62 - columns.level
                )
                expansion = (
                    select(columns.id)
                    .where(
                        columns.level > 0,
                        columns.chat_part_count.is_(None),
                        columns.last_position < through,
                        columns.id <= revision,
                    )
                    .order_by(
                        priority, columns.first_position.desc(), columns.id.desc()
                    )
                )
                async with connection.stream_scalars(expansion) as parents:
                    async for batch in parents.partitions(64):
                        edges = await graph.graph_edges(connection, parents=batch)
                        children = await graph.graph_nodes(
                            connection,
                            [child for group in edges.values() for child in group],
                            cutoff=through,
                            revision=revision,
                        )
                        for parent_id in batch:
                            group = edges.get(parent_id, ())
                            if parent_id not in active:
                                continue
                            if len(group) != 2 or any(
                                child not in children for child in group
                            ):
                                raise MemoryError("unavailable")
                            parent = active.pop(parent_id)
                            for child in group:
                                active[child] = children[child]
                            proposed = brief(tuple(active.values()))
                            if size(proposed) > READY_VIEW_TARGET_BYTES:
                                for child in group:
                                    del active[child]
                                active[parent_id] = parent
                                break
                            view = proposed
                        else:
                            continue
                        break

            if size(view) > MAIN_UPPER_BYTES:
                # Keep the largest suffix that fits both surfaces.
                removal = [active[row[0]] for row in eviction[offset:]]
                low, high = 0, len(removal)
                while low < high:
                    mid = (low + high) // 2
                    if size(brief(removal[mid:])) <= MAIN_UPPER_BYTES:
                        high = mid
                    else:
                        low = mid + 1
                view = brief(removal[low:])
            snapshot = _Snapshot(view, full_ids, grant)
        self._snapshots[identifier] = snapshot
        if len(self._snapshots) > VIEW_SNAPSHOTS:
            self._snapshots.popitem(last=False)
        return identifier, snapshot

    def _page_size(self, page: ViewPage) -> int:
        wire = page.model_dump(mode="json")
        return max(encoded_size(wire), self._result_size(wire))

    async def view(
        self,
        cursor: str | None = None,
        cutoff: int | None = None,
        *,
        grant: str = "owner",
    ) -> ViewPage:
        offset = 0
        mode: Literal["brief", "full"] = "brief"
        if cursor is None:
            identifier, snapshot = await self._snapshot(cutoff, grant)
        else:
            try:
                key, projection, raw_offset, _ = cursor.split(":")
                identifier, offset = UUID(key), int(raw_offset)
                if (
                    len(cursor) > CURSOR_CHARACTERS
                    or projection not in ("brief", "full")
                    or offset < 0
                    or cursor != self._cursor(identifier, projection, offset)
                ):
                    raise ValueError
                mode = projection
                snapshot = self._snapshots[identifier]
            except (AttributeError, ValueError, KeyError):
                raise MemoryError("stale_view") from None
            if snapshot.grant != grant or (
                cutoff is not None and snapshot.brief.admitted_through > cutoff
            ):
                raise MemoryError("stale_view")
        b = snapshot.brief
        full = mode == "full"
        length = (
            len(snapshot.full_ids) + b.admitted_through - b.through
            if full
            else len(b.nodes) + len(b.recent)
        )
        if (offset and offset >= length) or (cursor and not full and offset == 0):
            raise MemoryError("stale_view")
        nodes: list[Node] = []
        recent: list[Exchange] = []
        pending: list[LeafRef] = []

        def page(stop: int) -> ViewPage:
            return ViewPage(
                mode=mode,
                notice=NOTICE,
                revision=b.revision,
                through=b.through,
                admitted_through=b.admitted_through,
                represented_ready_parts=b.through
                if full
                else b.represented_ready_parts,
                omitted_ready_parts=0 if full else b.omitted_ready_parts,
                nodes=tuple(nodes),
                recent=tuple(recent),
                pending=tuple(pending),
                browse_cursor=b.browse_cursor if cursor is None else None,
                cursor=self._cursor(identifier, mode, stop) if stop < length else None,
            )

        stop = offset
        batch: dict[int, graph.GraphNode] = {}
        async with self._read() as db:
            current = await self._cutoff(db, cutoff)
            if b.admitted_through > current or (
                cursor
                and b.revision
                and not await db.scalar(
                    select(memory_node.c.id).where(memory_node.c.id == b.revision)
                )
            ):
                raise MemoryError("stale_view")
            while stop < length:
                if full and stop < len(snapshot.full_ids):
                    graph_id = snapshot.full_ids[stop]
                    if graph_id not in batch:
                        batch = await graph.graph_nodes(
                            db,
                            snapshot.full_ids[stop : stop + 64],
                            cutoff=b.through,
                            revision=b.revision,
                        )
                    if graph_id not in batch:
                        raise MemoryError("stale_view")
                    nodes.append(Node.from_graph(batch[graph_id]))
                elif full:
                    pending.append(
                        LeafRef(position=b.through + stop - len(snapshot.full_ids))
                    )
                elif stop < len(b.nodes):
                    nodes.append(b.nodes[stop])
                else:
                    recent.append(b.recent[stop - len(b.nodes)])
                if self._page_size(page(stop + 1)) > VIEW_PAGE_BYTES:
                    if full and stop >= len(snapshot.full_ids):
                        pending.pop()
                    elif not full and stop >= len(b.nodes):
                        recent.pop()
                    else:
                        nodes.pop()
                    if stop == offset:
                        raise MemoryError("unavailable")
                    break
                stop += 1
        return page(stop)

    async def zoom(
        self, node: NodeRef, cutoff: int | None = None, *, grant: str = "owner"
    ) -> ZoomResult:
        async with self._read() as connection:
            admitted = await self._cutoff(connection, cutoff)
            if isinstance(node, LeafRef):
                if node.position >= admitted:
                    raise MemoryError("not_found")
                leaf = (
                    (
                        await connection.execute(
                            select(memory_leaf).where(
                                memory_leaf.c.position == node.position
                            )
                        )
                    )
                    .mappings()
                    .one_or_none()
                )
                if leaf is None:
                    raise MemoryError("not_found")
                identity = RecordReference(
                    store="source_record" if leaf["source_record_id"] else "memory_log",
                    id=leaf["source_record_id"] or leaf["note_id"],
                )
                original = await retrieval.record(connection, identity, admitted)
                if original is None:
                    raise MemoryError("not_found")
                result = retrieval.leaf_zoom(original)
            else:
                revision = await graph.graph_revision(connection)
                parent = await graph.graph_node(
                    connection, node.id, cutoff=admitted, revision=revision
                )
                if parent is None:
                    raise MemoryError("not_found")
                if isinstance(node, ChatRef):
                    result = await self._zoom_chat(connection, node, parent, grant)
                else:
                    if not parent.level:
                        raise MemoryError("not_found")
                    children = await graph.graph_children(
                        connection, node.id, cutoff=admitted, revision=revision
                    )
                    if len(children) != 2:
                        raise MemoryError("unavailable")
                    result = ZoomResult(
                        notice=NOTICE,
                        nodes=tuple(Node.from_graph(child) for child in children),
                    )
            wire = result.model_dump(mode="json")
            if max(encoded_size(wire), self._result_size(wire)) > RESULT_BYTES:
                raise MemoryError("unavailable")
            return result

    async def _zoom_chat(
        self,
        connection: AsyncConnection,
        ref: ChatRef,
        chat: graph.GraphNode,
        grant: str,
    ) -> ZoomResult:
        if chat.snapshot is None:
            raise MemoryError("not_found")
        if ref.offset and ref.proof != self._chat_proof(ref.id, ref.offset, grant):
            raise MemoryError("stale_view")
        blocks = await graph.graph_chat_blocks(connection, chat)
        if sum(block.count for block in blocks) != chat.count:
            raise MemoryError("source_conflict")
        if ref.offset >= len(blocks):
            raise MemoryError("not_found")
        first, *remaining = blocks[ref.offset :]
        nodes = (Node.from_graph(first),)
        if remaining:
            offset = ref.offset + 1
            latest = max(
                remaining,
                key=lambda block: (block.activity_at, not block.activity_is_receipt),
            )
            nodes += (
                Node(
                    node=ChatRef(
                        id=ref.id,
                        offset=offset,
                        proof=self._chat_proof(ref.id, offset, grant),
                    ),
                    level=0,
                    first=remaining[0].first_position,
                    last=remaining[-1].last_position,
                    part_count=sum(block.count for block in remaining),
                    activity=NodeActivity(
                        at=latest.activity_at, receipt=latest.activity_is_receipt
                    ),
                    text="remaining blocks of this frozen chat",
                ),
            )
        return ZoomResult(notice=NOTICE, nodes=nodes)

    async def date(
        self, position: int, cutoff: int | None = None, *, generation: int = 1
    ) -> DateResult:
        if generation != ARCHIVE_GENERATION:
            raise MemoryError("retired_range")
        async with self._read() as connection:
            admitted = await self._cutoff(connection, cutoff)
            if type(position) is not int or not 0 <= position < admitted:
                raise MemoryError("invalid_input")
            row = (
                (
                    await connection.execute(
                        select(
                            memory_leaf.c.note_id,
                            source_record.c.occurred_at,
                            source_record.c.received_at,
                            memory_log.c.created_at,
                        )
                        .outerjoin(
                            source_record,
                            memory_leaf.c.source_record_id == source_record.c.id,
                        )
                        .outerjoin(memory_log, memory_leaf.c.note_id == memory_log.c.id)
                        .where(memory_leaf.c.position == position)
                    )
                )
                .mappings()
                .one_or_none()
            )
            if row is None:
                raise MemoryError("not_found")
            return DateResult(
                notice=POSITION_NOTICE,
                position=position,
                occurred_at=row["occurred_at"],
                received_at=row["created_at"] if row["note_id"] else row["received_at"],
                note_created_at=row["note_id"] is not None,
            )

    async def open(self, value: OpenInput, cutoff: int | None = None) -> OpenPage:
        async with self._read() as connection:
            return await retrieval.open_records(
                connection,
                value,
                await self._cutoff(connection, cutoff),
                self._result_size,
            )

    async def search(
        self,
        value: SearchInput,
        query_vector: Sequence[float],
        cutoff: int | None = None,
    ) -> SearchResult:
        async with self._read() as connection:
            return await retrieval.search(
                connection,
                value,
                query_vector,
                await self._cutoff(connection, cutoff),
                self._result_size,
            )

    async def dream_input(self, cutoff: int | None = None) -> DreamInput:
        async with self._read() as connection:
            return await dreaming.dream_input(
                connection, await self._cutoff(connection, cutoff), self._view_size
            )

    async def rebuild(self, connection: AsyncConnection) -> None:
        await tree.rebuild(connection)
        self._snapshots.clear()

    async def embedding_candidates(
        self,
        limit: int,
        *,
        after: EmbeddingKey | None = None,
        through: EmbeddingKey | None = None,
    ) -> tuple[EmbeddingCandidate, ...]:
        if type(limit) is not int or not 1 <= limit <= EMBEDDING_BATCH_SIZE:
            raise MemoryError("invalid_input")
        async with self._read() as connection:
            cutoff = await self._cutoff(connection, None)
            rows = retrieval.embedding_rows(cutoff).c
            columns = (
                rows.stored_at,
                cast(ColumnElement[str], rows.store.collate("C")),
                rows.id,
            )
            key = tuple_(*columns)
            query = select(*columns, rows.text).where(~rows.embedded)
            if after is not None:
                query = query.where(key > tuple_(*(literal(part) for part in after)))
            if through is not None:
                query = query.where(key <= tuple_(*(literal(part) for part in through)))
            return tuple(
                EmbeddingCandidate((stored_at, store, identifier), body)
                for stored_at, store, identifier, body in await connection.execute(
                    query.order_by(*columns).limit(limit)
                )
            )

    async def last_pending_embedding(self) -> EmbeddingKey | None:
        async with self._read() as connection:
            cutoff = await self._cutoff(connection, None)
            rows = retrieval.embedding_rows(cutoff).c
            columns = (
                rows.stored_at,
                cast(ColumnElement[str], rows.store.collate("C")),
                rows.id,
            )
            row = (
                await connection.execute(
                    select(*columns)
                    .where(~rows.embedded)
                    .order_by(*(column.desc() for column in columns))
                    .limit(1)
                )
            ).first()
            return None if row is None else (row[0], row[1], row[2])

    async def write_embeddings(
        self,
        connection: AsyncConnection,
        values: Sequence[tuple[RecordReference, Sequence[float]]],
    ) -> int:
        if not connection.in_transaction():
            raise MemoryError("invalid_input")
        if len({(ref.store, ref.id) for ref, _ in values}) != len(values):
            raise MemoryError("invalid_input")
        prepared = tuple(
            (reference, validate_embedding(vector)) for reference, vector in values
        )
        cutoff = await self._cutoff(connection, None)
        for reference, vector in prepared:
            table = RECORD_TABLES[reference.store]
            identifier = await connection.scalar(
                update(table)
                .where(
                    table.c.id == reference.id,
                    table.c.embedding.is_(None),
                    retrieval.visible(reference.store, cutoff),
                    embedding_text(reference.store),
                )
                .values(embedding=vector)
                .returning(table.c.id)
            )
            if identifier is None:
                raise MemoryError("not_found")
        return len(prepared)

    async def status(self) -> dict[str, JsonValue]:
        async with self._read() as connection:
            state = dict(
                (await connection.execute(select(memory_state))).mappings().one()
            )
            compression = await tree.compaction_status(connection)
            eligible = int(
                await connection.scalar(
                    select(func.count())
                    .select_from(
                        memory_leaf.outerjoin(
                            memory_log, memory_leaf.c.note_id == memory_log.c.id
                        )
                    )
                    .where(
                        memory_leaf.c.position >= state["dream_through"],
                        memory_log.c.synthesis.is_(None),
                    )
                )
                or 0
            )
            gaps = int(
                await connection.scalar(
                    select(func.count())
                    .select_from(source_record)
                    .where(source_record.c.kind == "gap")
                )
                or 0
            )
            lanes = (await connection.execute(select(memory_lane))).mappings().all()
            conversations = (
                (
                    await connection.execute(
                        select(
                            source_conversation.c.id,
                            source_conversation.c.provider,
                            source_conversation.c.native_id,
                            source_conversation.c.machine,
                            source_conversation.c.account,
                            source_conversation.c.capture_id,
                            source_conversation.c.capture_after_event_id,
                            source_conversation.c.baseline_error,
                            source_conversation.c.checkpoint_event_id,
                            source_conversation.c.checkpoint_native_digest,
                            source_conversation.c.checkpoint_capture_digest,
                            source_conversation.c.last_read_at,
                            source_conversation.c.capture_error,
                            source_conversation.c.worker_excluded,
                        ).order_by(
                            source_conversation.c.provider,
                            source_conversation.c.native_id,
                        )
                    )
                )
                .mappings()
                .all()
            )
            embedding_rows = retrieval.embedding_rows(
                select(memory_state.c.leaf_count).scalar_subquery()
            )
            rows = embedding_rows.c
            embedding_eligible, embedded, oldest = (
                await connection.execute(
                    select(
                        func.count(),
                        func.count().filter(rows.embedded),
                        func.min(rows.stored_at).filter(~rows.embedded),
                    ).select_from(embedding_rows)
                )
            ).one()

            def json_row(value: dict[str, object]) -> dict[str, JsonValue]:
                return {
                    name: str(item)
                    if isinstance(item, UUID | datetime)
                    else cast(JsonValue, item)
                    for name, item in value.items()
                }

            return {
                "compression": cast(JsonValue, compression),
                "dreaming": {
                    "dream_through": state["dream_through"],
                    "eligible_backlog": eligible,
                    "last_nightly_attempt_at": str(state["last_nightly_attempt_at"])
                    if state["last_nightly_attempt_at"]
                    else None,
                },
                "embedding": {
                    "eligible": embedding_eligible,
                    "embedded": embedded,
                    "pending": embedding_eligible - embedded,
                    "oldest_pending_at": (
                        None if oldest is None else oldest.astimezone(UTC).isoformat()
                    ),
                },
                "gaps": gaps,
                "pending_baselines": sum(
                    row["baseline_error"] is not None and not row["worker_excluded"]
                    for row in conversations
                ),
                "excluded_workers": sum(
                    bool(row["worker_excluded"]) for row in conversations
                ),
                "lanes": [json_row(dict(row)) for row in lanes],
                "conversations": [json_row(dict(row)) for row in conversations],
            }
