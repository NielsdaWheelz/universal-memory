"""Archive inspection and stopped repairs over a caller-owned PostgreSQL transaction."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast, get_args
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
from .work_inventory import (
    CompactionInventoryRow,
    compaction_inventory,
    compaction_inventory_sql,
)

if TYPE_CHECKING:
    from psycopg import Connection
    from pydantic import JsonValue


def _string_dates(
    rows: list[dict[str, object]], *fields: str
) -> list[dict[str, JsonValue]]:
    for row in rows:
        for field in fields:
            if (value := row[field]) is not None:
                row[field] = str(value)
    return cast("list[dict[str, JsonValue]]", rows)


def archive_status(connection: Connection[tuple[object, ...]]) -> dict[str, JsonValue]:
    inventory = connection.execute(
        compaction_inventory_sql("%(cutoff)s", "%(whitespace)s"),
        {"cutoff": None, "whitespace": RETAINED_TEXT_WHITESPACE},
    ).fetchone()
    counts = connection.execute(
        """
        WITH scope AS (
            SELECT leaf_count, dream_through, last_nightly_attempt_at
            FROM memory_state WHERE id = 1
        ), visible_embeddings AS (
            SELECT r.received_at AS received, r.embedding IS NOT NULL AS embedded
            FROM source_record r JOIN memory_leaf l ON l.source_record_id = r.id
            CROSS JOIN scope s
            WHERE l.position < s.leaf_count AND r.kind = 'text'
                AND r.role = ANY(%(roles)s)
                AND btrim(r.text, %(space)s) <> ''
            UNION ALL
            SELECT n.created_at, n.embedding IS NOT NULL FROM memory_log n
            CROSS JOIN scope s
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
        FROM scope s CROSS JOIN embeddings
        """,
        {"roles": list(EMBEDDABLE_SPEAKERS), "space": RETAINED_TEXT_WHITESPACE},
    ).fetchone()
    if inventory is None or counts is None:
        raise MemoryError("unavailable")
    through, last, backlog, gaps, eligible, embedded, oldest = cast(
        tuple[int, datetime | None, int, int, int, int, datetime | None], counts
    )
    with connection.cursor(row_factory=dict_row) as cursor:
        lanes = cursor.execute("""
            SELECT machine, account, provider, activated_at, last_inventory_at
            FROM memory_lane
            """).fetchall()
        conversations = cursor.execute("""
            SELECT id::text AS id, provider, native_id, machine, account,
                capture_id::text AS capture_id,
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
        "lanes": _string_dates(lanes, "activated_at", "last_inventory_at"),
        "conversations": _string_dates(conversations, "last_read_at"),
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
