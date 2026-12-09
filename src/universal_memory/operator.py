"""Archive inspection and stopped repairs over a caller-owned PostgreSQL transaction."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal, LiteralString, TypedDict, cast, get_args
from uuid import UUID

from psycopg.rows import dict_row

from .policy import (
    EMBEDDABLE_SPEAKERS,
    NATIVE_CAPTURE_PROVIDERS,
    RETAINED_TEXT_WHITESPACE,
    MemoryError,
    Provider,
    bounded_text,
)

if TYPE_CHECKING:
    from psycopg import Connection
    from pydantic import JsonValue


def unplanned_chat_snapshots(
    cutoff: Literal[":cutoff", "scope.ready"],
) -> LiteralString:
    return f"""
        WITH ends AS (
            SELECT DISTINCT ON (n.conversation_id)
                n.conversation_id, n.leaf_position AS position
            FROM memory_node n
            JOIN memory_leaf l ON l.position = n.leaf_position
            JOIN source_record r ON r.id = l.source_record_id
            WHERE n.start_slot IS NOT NULL AND n.leaf_position < {cutoff}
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


class CompactionStatus(TypedDict):
    through: int
    admitted_through: int
    work: dict[str, dict[str, int]]
    failed_jobs: list[dict[str, int | str | None]]
    cutover_embeddings: dict[str, int]
    next_compaction_at: str | None


type CompactionInventoryRow = tuple[
    int,
    int,
    list[tuple[str, str, int]],
    list[dict[str, int | str | None]],
    int,
    int,
    datetime | None,
    bool,
]


def compaction_inventory_sql(
    cutoff: Literal[":cutoff", "%(cutoff)s"],
    whitespace: Literal[":whitespace", "%(whitespace)s"],
) -> LiteralString:
    return f"""
        WITH requested AS (SELECT CAST({cutoff} AS bigint) AS cutoff),
        scope AS (
            SELECT coalesce(requested.cutoff, leaf_count) AS cutoff,
                least(view_through, coalesce(requested.cutoff, leaf_count)) AS ready,
                leaf_scheduled_through, requested.cutoff IS NULL AS live
            FROM memory_state CROSS JOIN requested
        ),
        jobs AS (
            SELECT w.id, w.kind, w.node_id, w.state, w.attempts, w.error, w.due,
                coalesce(w.leaf_position, w.snapshot_position) AS leaf_position,
                w.packet IS NULL
                    OR (w.packet ->> 'source_through')::bigint <= scope.cutoff
                    AS in_packet_scope
            FROM memory_compaction_work w
            LEFT JOIN memory_node n ON n.id = w.node_id
            CROSS JOIN scope
            WHERE w.leaf_position < scope.cutoff
                OR w.snapshot_position < scope.cutoff OR n.last_position < scope.cutoff
        ),
        grouped AS (SELECT kind, state, count(*) FROM jobs GROUP BY kind, state),
        failed AS (
            SELECT id, kind, leaf_position, node_id, attempts, error
            FROM jobs WHERE state = 'failed' ORDER BY id LIMIT 32
        ),
        missing AS (
            SELECT count(*) AS total,
                count(*) FILTER (WHERE w.state = 'failed') AS parked
            FROM memory_node n
            LEFT JOIN memory_compaction_work w
                ON w.node_id = n.id AND w.kind = 'embedding'
            CROSS JOIN scope
            WHERE n.last_position < scope.cutoff AND n.start_slot IS NULL
                AND btrim(n.match_text, {whitespace}) <> ''
                AND (w.state IS DISTINCT FROM 'done' OR n.embedding IS NULL)
                AND NOT EXISTS (
                    SELECT FROM memory_node_child e
                    JOIN memory_node p ON p.id = e.parent_id
                    WHERE e.child_id = n.id AND p.last_position < scope.cutoff
                )
        ),
        wake AS (SELECT min(due) AS due FROM jobs WHERE state = 'pending'
            AND kind <> 'embedding' AND in_packet_scope)
        SELECT ready, cutoff,
            coalesce((SELECT jsonb_agg(jsonb_build_array(kind, state, count))
                FROM grouped), '[]'),
            coalesce((SELECT jsonb_agg(to_jsonb(failed) ORDER BY failed.id)
                FROM failed), '[]'),
            total, parked, due,
            cutoff > leaf_scheduled_through OR (due IS NULL AND (live OR ready = cutoff)
                AND EXISTS ({unplanned_chat_snapshots("scope.ready")}))
        FROM scope CROSS JOIN missing CROSS JOIN wake
    """


def compaction_inventory(row: CompactionInventoryRow) -> CompactionStatus:
    through, cutoff, groups, failed, missing, parked, due, due_now = row
    work = {
        kind: {"pending": 0, "failed": 0, "done": 0}
        for kind in ("leaf", "snapshot", "embedding", "pair")
    }
    for kind, state, count in groups:
        work[kind][state] = count
    if due_now:
        due = datetime.now(UTC)
    return {
        "through": through,
        "admitted_through": cutoff,
        "work": work,
        "failed_jobs": failed,
        "cutover_embeddings": {"retryable_missing": missing - parked, "parked": parked},
        "next_compaction_at": due.isoformat() if due is not None else None,
    }


def _json_row(row: dict[str, object]) -> dict[str, JsonValue]:
    return {
        name: str(value)
        if isinstance(value, UUID | datetime)
        else cast("JsonValue", value)
        for name, value in row.items()
    }


def archive_status(connection: Connection[tuple[object, ...]]) -> dict[str, JsonValue]:
    inventory = connection.execute(
        compaction_inventory_sql("%(cutoff)s", "%(whitespace)s"),
        {"cutoff": None, "whitespace": RETAINED_TEXT_WHITESPACE},
    ).fetchone()
    counts = connection.execute(
        """
        WITH visible_embeddings AS (
            SELECT r.received_at AS received, r.embedding IS NOT NULL AS embedded
            FROM source_record r JOIN memory_leaf l ON l.source_record_id = r.id
            CROSS JOIN memory_state s
            WHERE l.position < s.leaf_count AND r.kind = 'text'
                AND r.role = ANY(%(roles)s)
                AND btrim(r.text, %(space)s) <> ''
            UNION ALL
            SELECT n.created_at, n.embedding IS NOT NULL FROM memory_log n
            CROSS JOIN memory_state s
            WHERE btrim(n.text, %(space)s) <> ''
                AND ((n.agent_submission IS NULL AND n.synthesis IS NULL) OR EXISTS (
                    SELECT FROM memory_leaf l
                    WHERE l.note_id = n.id AND l.position < s.leaf_count
                ))
            UNION ALL
            SELECT created_at, embedding IS NOT NULL FROM memory_summary
            WHERE btrim(text, %(space)s) <> ''
        ), embeddings AS (
            SELECT count(*) AS eligible, count(*) FILTER (WHERE embedded) AS embedded,
                min(received) FILTER (WHERE NOT embedded) AS oldest
            FROM visible_embeddings
        )
        SELECT dream_through, last_nightly_attempt_at,
            (SELECT count(*) FROM memory_leaf l
                LEFT JOIN memory_log n ON n.id = l.note_id
                WHERE l.position >= s.dream_through AND n.synthesis IS NULL),
            (SELECT count(*) FROM source_record WHERE kind = 'gap'),
            eligible, embedded, oldest
        FROM memory_state s CROSS JOIN embeddings
        """,
        {"roles": list(EMBEDDABLE_SPEAKERS), "space": RETAINED_TEXT_WHITESPACE},
    ).fetchone()
    if inventory is None or counts is None:
        raise MemoryError("unavailable")
    through, last, backlog, gaps, eligible, embedded, oldest = cast(
        tuple[int, datetime | None, int, int, int, int, datetime | None], counts
    )
    with connection.cursor(row_factory=dict_row) as cursor:
        lanes = cursor.execute("SELECT * FROM memory_lane").fetchall()
        conversations = cursor.execute("""
            SELECT id, provider, native_id, machine, account, capture_id,
                capture_after_event_id,
                baseline_error, checkpoint_event_id, checkpoint_native_digest,
                checkpoint_capture_digest, last_read_at, capture_error, worker_excluded
            FROM source_conversation ORDER BY provider, native_id
            """).fetchall()
    return {
        "compression": cast(
            "JsonValue", compaction_inventory(cast(CompactionInventoryRow, inventory))
        ),
        "dreaming": {
            "dream_through": through,
            "eligible_backlog": backlog,
            "last_nightly_attempt_at": str(last) if last is not None else None,
        },
        "embedding": {
            "eligible": eligible,
            "embedded": embedded,
            "pending": eligible - embedded,
            "oldest_pending_at": oldest.astimezone(UTC).isoformat() if oldest else None,
        },
        "gaps": gaps,
        "pending_baselines": sum(
            row["baseline_error"] is not None and not row["worker_excluded"]
            for row in conversations
        ),
        "excluded_workers": sum(bool(row["worker_excluded"]) for row in conversations),
        "lanes": [_json_row(row) for row in lanes],
        "conversations": [_json_row(row) for row in conversations],
    }


def resolve_capture(
    connection: Connection[tuple[object, ...]], conversation: str
) -> tuple[UUID, str]:
    try:
        identifier = UUID(conversation)
    except ValueError:
        provider, separator, native_id = conversation.partition(":")
        if not separator or provider not in get_args(Provider.__value__):
            raise MemoryError("invalid_input") from None
        bounded_text(native_id, 256)
        rows = connection.execute(
            """
            SELECT id, provider FROM source_conversation
            WHERE provider = %s AND native_id = %s LIMIT 2
            """,
            (provider, native_id),
        ).fetchall()
    else:
        rows = connection.execute(
            "SELECT id, provider FROM source_conversation WHERE id = %s", (identifier,)
        ).fetchall()
    if not rows:
        raise MemoryError("not_found")
    if len(rows) > 1:
        raise MemoryError("ambiguous_source_use_uuid")
    return cast(tuple[UUID, str], rows[0])


def retry_capture(connection: Connection[tuple[object, ...]], identifier: UUID) -> None:
    connection.execute("SELECT id FROM memory_state WHERE id = 1 FOR UPDATE")
    row = connection.execute(
        """
        SELECT worker_excluded, baseline_error, capture_error
        FROM source_conversation WHERE id = %s FOR UPDATE
        """,
        (identifier,),
    ).fetchone()
    if row is None:
        raise MemoryError("not_found")
    excluded, baseline_error, capture_error = row
    if excluded:
        raise MemoryError("forbidden")
    if baseline_error is not None:
        raise MemoryError("unavailable")
    if capture_error is not None:
        connection.execute(
            """
            UPDATE source_conversation SET capture_error = NULL,
                capture_generation = capture_generation + (provider = ANY(%s))::int
            WHERE id = %s
            """,
            (list(NATIVE_CAPTURE_PROVIDERS), identifier),
        )


def retry_compression(connection: Connection[tuple[object, ...]], work_id: int) -> bool:
    row = connection.execute(
        "SELECT state FROM memory_compaction_work WHERE id = %s FOR UPDATE", (work_id,)
    ).fetchone()
    if row is None:
        raise MemoryError("not_found")
    if row[0] != "failed":
        return False
    connection.execute(
        """
        UPDATE memory_compaction_work w
        SET state = 'pending', attempts = 0, error = NULL, claim = NULL, due = %s,
            packet = CASE WHEN kind = 'pair' AND packet ->> 'phase' = 'merge'
                AND EXISTS (
                    SELECT FROM jsonb_array_elements_text(packet -> 'children')
                        AS child(id)
                    JOIN memory_node_child e ON e.child_id = child.id::bigint
                ) THEN NULL ELSE packet END
        WHERE w.id = %s
        """,
        (datetime.now(UTC), work_id),
    )
    return True
