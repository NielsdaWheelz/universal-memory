from __future__ import annotations

from typing import cast, get_args

from pgvector.sqlalchemy import VECTOR  # pyright: ignore[reportMissingTypeStubs]
from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Identity,
    Index,
    Integer,
    MetaData,
    Table,
    Text,
    UniqueConstraint,
    and_,
    func,
    literal_column,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.ext.asyncio import AsyncConnection
from sqlalchemy.sql.elements import ColumnElement
from sqlalchemy.types import TypeEngine

from .policy import (
    EMBEDDABLE_SPEAKERS,
    EMBEDDING_DIMENSIONS,
    EVENT_BYTES,
    NODE_HARD_BYTES,
    PART_BYTES,
    RETAINED_TEXT_WHITESPACE,
)
from .types import Account, BaselineError, Machine, Store

metadata = MetaData(
    naming_convention={
        "ck": "ck_%(table_name)s_%(constraint_name)s",
        "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
        "ix": "ix_%(table_name)s_%(column_0_name)s",
        "pk": "pk_%(table_name)s",
        "uq": "uq_%(table_name)s_%(column_0_name)s",
    }
)
vector = cast(TypeEngine[object], VECTOR(EMBEDDING_DIMENSIONS))

# Bind preserved stores without taking ownership of their lifecycle.
memory_log = Table(
    "memory_log",
    metadata,
    Column("id", UUID(as_uuid=True), primary_key=True),
    Column("text", Text, nullable=False),
    Column(
        "created_at",
        DateTime(timezone=True),
        nullable=False,
        server_default=text("CURRENT_TIMESTAMP"),
    ),
    Column("embedding", vector),
    Column("agent_submission", JSONB),
    Column("synthesis", JSONB),
    CheckConstraint(
        "NOT (agent_submission IS NOT NULL AND synthesis IS NOT NULL)",
        name="provenance_variant",
    ),
)
memory_summary = Table(
    "memory_summary",
    metadata,
    Column("id", UUID(as_uuid=True), primary_key=True),
    Column("text", Text, nullable=False),
    Column("source_memory_ids", ARRAY(UUID(as_uuid=True)), nullable=False),
    Column(
        "created_at",
        DateTime(timezone=True),
        nullable=False,
        server_default=text("CURRENT_TIMESTAMP"),
    ),
    Column("embedding", vector),
)
memory_lane = Table(
    "memory_lane",
    metadata,
    Column("machine", Text, primary_key=True),
    Column("account", Text, primary_key=True),
    Column("provider", Text, nullable=False),
    Column("activated_at", DateTime(timezone=True), nullable=False),
    Column("last_inventory_at", DateTime(timezone=True)),
    CheckConstraint(
        "provider IN ('codex', 'claude', 'antigravity', 'jarvis')", name="provider"
    ),
    CheckConstraint(
        "(provider = 'antigravity') = (account = 'antigravity-personal') "
        "AND (provider <> 'antigravity' OR machine = 'macbook')",
        name="antigravity_identity",
    ),
    CheckConstraint(
        literal_column("machine").in_(get_args(Machine.__value__)), name="machine"
    ),
    CheckConstraint(
        literal_column("account").in_(get_args(Account.__value__)),
        name="account",
    ),
)
source_conversation = Table(
    "source_conversation",
    metadata,
    Column("id", UUID(as_uuid=True), primary_key=True),
    Column("provider", Text, nullable=False),
    Column("native_id", Text, nullable=False),
    Column("machine", Text),
    Column("account", Text),
    Column("capture_id", UUID(as_uuid=True)),
    Column("relation", Text),
    Column("parent_native_id", Text),
    Column("working_directory", Text),
    Column("captured_from", DateTime(timezone=True), nullable=False),
    Column("capture_after_event_id", Text),
    Column("baseline_error", Text),
    Column("checkpoint_event_id", Text),
    Column("checkpoint_native_digest", Text),
    Column("checkpoint_capture_digest", Text),
    Column("capture_generation", BigInteger, nullable=False, server_default=text("0")),
    Column("worker_excluded", Boolean, nullable=False, server_default=text("false")),
    Column("last_read_at", DateTime(timezone=True)),
    Column("capture_error", Text),
    ForeignKeyConstraint(
        ["machine", "account"], ["memory_lane.machine", "memory_lane.account"]
    ),
    UniqueConstraint("provider", "native_id"),
    CheckConstraint(
        "provider IN ('codex', 'claude', 'antigravity', 'jarvis', 'nexus')",
        name="provider",
    ),
    CheckConstraint(
        "(provider = 'antigravity') = (account = 'antigravity-personal') "
        "AND (provider <> 'antigravity' OR machine = 'macbook')",
        name="antigravity_identity",
    ),
    CheckConstraint(
        "(provider = 'nexus' AND capture_id IS NOT NULL AND machine IS NULL "
        "AND account IS NULL AND relation IS NULL AND parent_native_id IS NULL "
        "AND working_directory IS NULL) OR (provider <> 'nexus' "
        "AND capture_id IS NULL AND machine IS NOT NULL AND account IS NOT NULL)",
        name="source_variant",
    ),
    CheckConstraint(
        "relation IS NULL OR relation IN ('child', 'fork')", name="relation"
    ),
    CheckConstraint(
        "(checkpoint_event_id IS NULL) = (checkpoint_native_digest IS NULL)",
        name="checkpoint_pair",
    ),
    CheckConstraint(
        "checkpoint_capture_digest IS NULL OR "
        "(provider IN ('codex','claude','antigravity') "
        "AND checkpoint_event_id IS NOT NULL "
        "AND checkpoint_capture_digest ~ '^[0-9a-f]{64}$')",
        name="capture_digest",
    ),
    CheckConstraint(
        "capture_generation >= 0 AND (capture_generation = 0 OR "
        "(provider IN ('codex','claude','antigravity') AND baseline_error IS NULL))",
        name="capture_generation",
    ),
    CheckConstraint(
        "NOT worker_excluded OR provider IN ('codex','claude','antigravity')",
        name="worker_excluded",
    ),
    CheckConstraint(
        literal_column("baseline_error").is_(None)
        | literal_column("baseline_error").in_(get_args(BaselineError.__value__)),
        name="baseline_error",
    ),
    CheckConstraint(
        "baseline_error IS NULL OR (provider IN ('codex','claude','antigravity') "
        "AND capture_after_event_id IS NULL AND checkpoint_event_id IS NULL "
        "AND checkpoint_native_digest IS NULL AND last_read_at IS NULL "
        "AND capture_error IS NULL)",
        name="pending_baseline",
    ),
    CheckConstraint(
        "capture_error IS NULL OR capture_error IN "
        "('native_missing','unsupported','event_too_large','history_changed',"
        "'activation_boundary_lost','source_conflict')",
        name="capture_error",
    ),
    CheckConstraint("octet_length(native_id) BETWEEN 1 AND 256", name="native_id"),
)
source_record = Table(
    "source_record",
    metadata,
    Column("id", UUID(as_uuid=True), primary_key=True),
    Column(
        "conversation_id",
        UUID(as_uuid=True),
        ForeignKey("source_conversation.id"),
        nullable=False,
    ),
    Column("sequence", BigInteger, nullable=False),
    Column("native_event_id", Text, nullable=False),
    Column("part", Integer, nullable=False),
    Column("part_count", Integer, nullable=False),
    Column("native_digest", Text, nullable=False),
    Column("turn_id", Text),
    Column("native_parent_id", Text),
    Column("role", Text, nullable=False),
    Column("kind", Text, nullable=False),
    Column("attributes", JSONB, nullable=False),
    Column("text", Text, nullable=False),
    Column("occurred_at", DateTime(timezone=True)),
    Column(
        "received_at",
        DateTime(timezone=True),
        nullable=False,
        server_default=text("CURRENT_TIMESTAMP"),
    ),
    Column("embedding", vector),
    UniqueConstraint("conversation_id", "sequence", name="uq_source_record_sequence"),
    UniqueConstraint(
        "conversation_id",
        "native_event_id",
        "part",
        name="uq_source_record_native_part",
    ),
    CheckConstraint("sequence >= 0 AND part >= 0 AND part < part_count", name="part"),
    CheckConstraint(
        "role IN ('owner','assistant','peer','tool','host','unknown')", name="role"
    ),
    CheckConstraint(
        "kind IN ('text','tool_call','tool_result','attachment','context',"
        "'memory_reference','gap','revision')",
        name="kind",
    ),
    CheckConstraint(f"octet_length(text) <= {PART_BYTES}", name="part_bytes"),
    CheckConstraint(
        "embedding IS NULL OR (kind = 'text' AND role IN ('owner','assistant','peer'))",
        name="embedding_eligible",
    ),
    CheckConstraint(
        "jsonb_typeof(attributes) = 'object' AND "
        f"octet_length(attributes::text) <= {EVENT_BYTES}",
        name="attributes",
    ),
)
memory_leaf = Table(
    "memory_leaf",
    metadata,
    Column("position", BigInteger, primary_key=True),
    Column(
        "source_record_id",
        UUID(as_uuid=True),
        ForeignKey("source_record.id"),
        unique=True,
    ),
    Column("note_id", UUID(as_uuid=True), ForeignKey("memory_log.id"), unique=True),
    CheckConstraint("position >= 0", name="position"),
    CheckConstraint(
        "(source_record_id IS NULL) <> (note_id IS NULL)", name="one_original"
    ),
)
memory_node = Table(
    "memory_node",
    metadata,
    Column("id", BigInteger, Identity(), primary_key=True),
    Column("level", Integer, nullable=False),
    Column(
        "leaf_position", BigInteger, ForeignKey("memory_leaf.position"), unique=True
    ),
    Column("first_position", BigInteger, nullable=False),
    Column("last_position", BigInteger, nullable=False),
    Column("conversation_id", UUID(as_uuid=True), ForeignKey("source_conversation.id")),
    Column("first_sequence", BigInteger),
    Column("start_slot", BigInteger),
    Column("chat_part_count", BigInteger),
    Column("chat_end_sequence", BigInteger),
    Column("chat_revision", BigInteger),
    Column("activity_at", DateTime(timezone=True), nullable=False),
    Column("activity_is_receipt", Boolean, nullable=False),
    Column("text", Text, nullable=False),
    Column("match_text", Text, nullable=False),
    Column("embedding", vector),
    Column("embedding_model", Text),
    CheckConstraint(
        "level BETWEEN 0 AND 62 AND first_position >= 0 "
        "AND first_position <= last_position "
        "AND ((level = 0 AND leaf_position IS NOT NULL "
        "AND leaf_position = first_position AND leaf_position = last_position) "
        "OR (leaf_position IS NULL AND (level > 0 OR chat_end_sequence IS NOT NULL)))",
        name="shape",
    ),
    CheckConstraint(
        "(conversation_id IS NULL AND first_sequence IS NULL AND start_slot IS NULL) "
        "OR "
        "(conversation_id IS NOT NULL AND first_sequence IS NOT NULL "
        "AND first_sequence >= 0 AND (start_slot IS NULL OR "
        "(start_slot >= 0 AND start_slot % (1::bigint << level) = 0)))",
        name="origin",
    ),
    CheckConstraint(
        """(chat_part_count IS NULL
            AND chat_end_sequence IS NULL AND chat_revision IS NULL) OR
        (chat_part_count IS NOT NULL AND chat_part_count > 0 AND start_slot IS NULL
            AND ((level = 0 AND conversation_id IS NOT NULL
                    AND chat_end_sequence IS NOT NULL
                    AND chat_end_sequence >= first_sequence
                    AND chat_revision IS NOT NULL AND chat_revision > 0)
                OR (level > 0 AND conversation_id IS NULL
                    AND chat_end_sequence IS NULL AND chat_revision IS NULL)))""",
        name="chat_domain",
    ),
    CheckConstraint(
        f"length(btrim(text)) > 0 AND octet_length(text) <= {NODE_HARD_BYTES} "
        f"AND octet_length(match_text) <= {NODE_HARD_BYTES}",
        name="text",
    ),
    CheckConstraint(
        "(embedding IS NULL) = (embedding_model IS NULL)",
        name="embedding_model",
    ),
)
memory_node_child = Table(
    "memory_node_child",
    metadata,
    Column("child_id", BigInteger, ForeignKey("memory_node.id"), primary_key=True),
    Column("parent_id", BigInteger, ForeignKey("memory_node.id"), nullable=False),
    Column("side", Integer, nullable=False),
    Column(
        "chat_id", UUID(as_uuid=True), ForeignKey("source_conversation.id"), unique=True
    ),
    UniqueConstraint("parent_id", "side"),
    CheckConstraint("side IN (0, 1) AND child_id < parent_id", name="order"),
)
memory_compaction_work = Table(
    "memory_compaction_work",
    metadata,
    Column("id", BigInteger, Identity(), primary_key=True),
    Column("kind", Text, nullable=False),
    Column(
        "leaf_position", BigInteger, ForeignKey("memory_leaf.position"), unique=True
    ),
    Column("node_id", BigInteger, ForeignKey("memory_node.id")),
    Column(
        "snapshot_position", BigInteger, ForeignKey("memory_leaf.position"), unique=True
    ),
    Column("start_slot", BigInteger),
    Column("state", Text, nullable=False, server_default=text("'pending'")),
    Column("attempts", Integer, nullable=False, server_default=text("0")),
    Column("error", Text),
    Column(
        "due",
        DateTime(timezone=True),
        nullable=False,
        server_default=text("CURRENT_TIMESTAMP"),
    ),
    Column("claim", UUID(as_uuid=True)),
    Column("packet", JSONB(none_as_null=True)),
    Column("result_node_id", BigInteger, ForeignKey("memory_node.id")),
    UniqueConstraint("kind", "node_id"),
    CheckConstraint(
        "((kind = 'leaf') = (leaf_position IS NOT NULL)) AND "
        "((kind = 'snapshot') = (snapshot_position IS NOT NULL)) AND "
        "((kind IN ('embedding', 'pair')) = (node_id IS NOT NULL)) AND "
        "kind IN ('leaf', 'snapshot', 'embedding', 'pair')",
        name="target",
    ),
    CheckConstraint(
        "state IN ('pending', 'done', 'failed') AND attempts >= 0", name="state"
    ),
    CheckConstraint(
        "start_slot IS NULL OR (kind = 'leaf' AND start_slot >= 0)", name="start_slot"
    ),
)
memory_state = Table(
    "memory_state",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("leaf_count", BigInteger, nullable=False, server_default=text("0")),
    Column("view_through", BigInteger, nullable=False, server_default=text("0")),
    Column(
        "leaf_scheduled_through", BigInteger, nullable=False, server_default=text("0")
    ),
    Column("rebuild_declaration_sha256", Text),
    Column("rebuild_policy_sha256", Text),
    Column("dream_through", BigInteger, nullable=False, server_default=text("0")),
    Column("last_nightly_attempt_at", DateTime(timezone=True)),
    CheckConstraint("id = 1", name="singleton"),
    CheckConstraint(
        "0 <= view_through AND view_through <= leaf_scheduled_through AND "
        "leaf_scheduled_through <= leaf_count AND "
        "0 <= dream_through AND dream_through <= leaf_count",
        name="progress",
    ),
    CheckConstraint(
        "rebuild_declaration_sha256 ~ '^[0-9a-f]{64}$'", name="rebuild_declaration"
    ),
    CheckConstraint("rebuild_policy_sha256 ~ '^[0-9a-f]{64}$'", name="rebuild_policy"),
    CheckConstraint(
        "(rebuild_declaration_sha256 IS NULL) = (rebuild_policy_sha256 IS NULL)",
        name="rebuild_identity",
    ),
)
memory_retired_source_record = Table(
    "memory_retired_source_record",
    metadata,
    Column("id", UUID(as_uuid=True), primary_key=True),
    Column(
        "conversation_id",
        UUID(as_uuid=True),
        ForeignKey("source_conversation.id"),
        nullable=False,
    ),
    Column("native_event_id", Text, nullable=False),
    Column("part", Integer, nullable=False),
    CheckConstraint("part >= 0", name="part"),
    UniqueConstraint("conversation_id", "native_event_id", "part"),
)
MEMORY_TABLES = (
    memory_lane,
    source_conversation,
    source_record,
    memory_leaf,
    memory_node,
    memory_node_child,
    memory_compaction_work,
    memory_state,
    memory_retired_source_record,
)
RECORD_TABLES: dict[Store, Table] = {
    "source_record": source_record,
    "memory_log": memory_log,
    "memory_summary": memory_summary,
}
conversational_text = and_(
    source_record.c.kind == "text",
    source_record.c.role.in_(EMBEDDABLE_SPEAKERS),
)


def nonblank_text(column: ColumnElement[str]) -> ColumnElement[bool]:
    return func.btrim(column, RETAINED_TEXT_WHITESPACE) != ""


def embedding_text(store: Store) -> ColumnElement[bool]:
    nonblank = nonblank_text(RECORD_TABLES[store].c.text)
    return and_(conversational_text, nonblank) if store == "source_record" else nonblank


for table in (memory_log, memory_summary, source_record):
    for language in ("english", "simple"):
        Index(
            f"ix_{table.name}_search_{language}",
            func.to_tsvector(literal_column(f"'{language}'::regconfig"), table.c.text),
            postgresql_using="gin",
            _table=table,
        )
Index(
    "ix_source_record_embedding_inventory",
    source_record.c.id,
    source_record.c.received_at,
    source_record.c.embedding.is_not(None),
    postgresql_where=embedding_text("source_record"),
)
Index("ix_memory_leaf_source", memory_leaf.c.source_record_id)
Index("ix_memory_node_level_id", memory_node.c.level, memory_node.c.id)
Index(
    "uq_memory_node_chat_snapshot",
    memory_node.c.conversation_id,
    memory_node.c.chat_end_sequence,
    unique=True,
    postgresql_where=memory_node.c.chat_end_sequence.is_not(None),
)
Index(
    "uq_memory_node_ordinary_block",
    memory_node.c.conversation_id,
    memory_node.c.level,
    memory_node.c.start_slot,
    unique=True,
    postgresql_where=memory_node.c.start_slot.is_not(None),
)
Index(
    "ix_memory_compaction_work_due",
    memory_compaction_work.c.kind,
    memory_compaction_work.c.due,
    memory_compaction_work.c.id,
    postgresql_where=memory_compaction_work.c.state == "pending",
)


SOURCE_GUARD = """
        CREATE OR REPLACE FUNCTION memory_guard_original() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
          IF TG_OP IN ('DELETE','TRUNCATE') THEN
            RAISE EXCEPTION 'memory originals are append-only';
          END IF;
          IF TG_OP = 'INSERT' THEN
            IF TG_TABLE_NAME = 'memory_log' THEN
              IF (NEW.agent_submission IS NULL) = (NEW.synthesis IS NULL) THEN
                RAISE EXCEPTION 'new notes require exactly one provenance variant';
              END IF;
            END IF;
            RETURN NEW;
          END IF;
          IF TG_TABLE_NAME = 'memory_lane' THEN
            IF (to_jsonb(NEW) - 'last_inventory_at') IS DISTINCT FROM
               (to_jsonb(OLD) - 'last_inventory_at') THEN
              RAISE EXCEPTION 'memory lane identity is immutable';
            END IF;
          ELSIF TG_TABLE_NAME = 'source_conversation' THEN
            IF OLD.worker_excluded THEN
              IF NEW IS DISTINCT FROM OLD THEN
                RAISE EXCEPTION 'excluded worker progress is immutable';
              END IF;
            ELSIF NEW.worker_excluded THEN
              IF (to_jsonb(NEW) - 'worker_excluded') IS DISTINCT FROM
                 (to_jsonb(OLD) - 'worker_excluded') THEN
                RAISE EXCEPTION 'worker exclusion must freeze existing progress';
              END IF;
            ELSIF OLD.baseline_error IS NOT NULL THEN
              IF NEW.baseline_error IS NOT NULL THEN
                IF (to_jsonb(NEW) - 'baseline_error') IS DISTINCT FROM
                   (to_jsonb(OLD) - 'baseline_error') THEN
                  RAISE EXCEPTION 'pending baseline permits only an error update';
                END IF;
              ELSIF (to_jsonb(NEW) - ARRAY['baseline_error','capture_after_event_id',
                       'captured_from']) IS DISTINCT FROM
                    (to_jsonb(OLD) - ARRAY['baseline_error','capture_after_event_id',
                       'captured_from']) THEN
                RAISE EXCEPTION 'baseline resolution cannot change source progress';
              END IF;
            ELSIF (to_jsonb(NEW) - ARRAY['checkpoint_event_id',
                 'checkpoint_native_digest','checkpoint_capture_digest',
                 'last_read_at','capture_error','capture_generation'])
                 IS DISTINCT FROM
               (to_jsonb(OLD) - ARRAY['checkpoint_event_id','checkpoint_native_digest',
                 'checkpoint_capture_digest','last_read_at','capture_error',
                 'capture_generation']) THEN
              RAISE EXCEPTION 'source conversation identity is immutable';
            ELSIF OLD.provider IN ('codex','claude','antigravity')
                  AND NEW IS DISTINCT FROM OLD
                  AND NEW.capture_generation <> OLD.capture_generation + 1 THEN
              RAISE EXCEPTION 'native capture progress must advance its generation';
            END IF;
          ELSIF TG_TABLE_NAME IN ('source_record','memory_log') THEN
            IF (to_jsonb(NEW) - 'embedding') IS DISTINCT FROM
               (to_jsonb(OLD) - 'embedding') THEN
              RAISE EXCEPTION 'memory original is immutable';
            END IF;
          ELSE
            RAISE EXCEPTION 'memory leaf links are immutable';
          END IF;
          RETURN NEW;
        END $$
    """


def guard_statements() -> tuple[str, ...]:
    statements = [SOURCE_GUARD]
    for name in (
        "memory_lane",
        "source_conversation",
        "source_record",
        "memory_leaf",
        "memory_log",
    ):
        statements.extend(
            (
                f"CREATE TRIGGER {name}_universal_guard "
                "BEFORE INSERT OR UPDATE OR DELETE "
                f"ON {name} FOR EACH ROW EXECUTE FUNCTION memory_guard_original()",
                f"CREATE TRIGGER {name}_universal_no_truncate "
                f"BEFORE TRUNCATE ON {name} "
                "FOR EACH STATEMENT EXECUTE FUNCTION memory_guard_original()",
                f"REVOKE DELETE, TRUNCATE ON {name} FROM PUBLIC",
            )
        )
    return tuple(statements)


async def install_guards(connection: AsyncConnection) -> None:
    # Historical migrations use guard_statements() before the retirement table exists.
    for statement in (
        *guard_statements(),
        """
        CREATE OR REPLACE FUNCTION public.memory_reject_retired_source() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
          IF EXISTS(SELECT FROM public.memory_retired_source_record t
                    WHERE t.id=NEW.id OR (t.conversation_id,t.native_event_id)
                    =(NEW.conversation_id,NEW.native_event_id)) THEN
            RAISE EXCEPTION 'retired source identity'
                USING ERRCODE='23505', CONSTRAINT='retired_source_identity';
          END IF;
          RETURN NEW;
        END $$""",
        """CREATE TRIGGER source_record_reject_retired BEFORE INSERT ON
           public.source_record FOR EACH ROW
           EXECUTE FUNCTION public.memory_reject_retired_source()""",
    ):
        await connection.execute(text(statement))
