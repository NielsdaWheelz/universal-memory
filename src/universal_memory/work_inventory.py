"""The PostgreSQL archive work inventory shared by readers and the compactor."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal, LiteralString, TypedDict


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
            FROM memory_state CROSS JOIN requested WHERE memory_state.id = 1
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
