from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Annotated, Literal, Self, cast
from uuid import UUID

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    JsonValue,
    SerializerFunctionWrapHandler,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_serializer,
    model_validator,
)

from .policy import (
    BATCH_EVENTS,
    CURSOR_CHARACTERS,
    DREAM_NOTES,
    DREAM_REFERENCES,
    EVENT_BYTES,
    OPEN_IDENTITIES,
    POSITION_NOTICE,
    RECENT_EXCHANGES,
    SEARCH_QUERY_BYTES,
    SEARCH_QUERY_CHARACTERS,
    MemoryError,
    bounded_text,
    clip_tool_text,
    encoded_size,
    redact_secrets,
    validate_association,
)

if TYPE_CHECKING:
    from .graph import GraphNode


type NativeProvider = Literal["codex", "claude", "antigravity", "jarvis"]
type Provider = Literal["codex", "claude", "antigravity", "jarvis", "nexus"]
type Store = Literal["source_record", "memory_log", "memory_summary"]
type Role = Literal["owner", "assistant", "peer", "tool", "host", "unknown"]
type Kind = Literal[
    "text",
    "tool_call",
    "tool_result",
    "attachment",
    "context",
    "memory_reference",
    "gap",
    "revision",
]
type SearchKind = Literal[
    "text",
    "tool_call",
    "tool_result",
    "attachment",
    "context",
    "memory_reference",
    "gap",
    "revision",
    "note",
    "summary",
]


class Closed(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, hide_input_in_errors=True
    )


type Machine = Literal["macbook", "arch", "devbox", "desktop"]
type Account = Literal[
    "codex-personal",
    "codex-work",
    "codex-work2",
    "claude-personal",
    "claude-work",
    "claude-work2",
    "antigravity-personal",
    "jarvis",
]

type BaselineError = Literal[
    "unavailable",
    "unsupported",
    "event_too_large",
    "history_changed",
    "activation_boundary_lost",
    "source_conflict",
]


def supports_account(machine: Machine, account: Account) -> bool:
    if account == "antigravity-personal":
        return machine == "macbook"
    return account != "jarvis" or machine == "devbox"


class Lane(Closed):
    machine: Machine
    account: Account
    provider: NativeProvider

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if not supports_account(self.machine, self.account) or (
            self.account.split("-", 1)[0] != self.provider
        ):
            raise ValueError("lane provider mismatch")
        return self


class Conversation(Closed):
    native_id: str
    head_event_id: str | None = None
    baseline_error: BaselineError | None = None
    relation: Literal["child", "fork"] | None = None
    parent_native_id: str | None = None
    working_directory: str | None = None
    worker_excluded: bool = False

    @model_validator(mode="after")
    def bounded(self) -> Self:
        if self.baseline_error is not None and self.head_event_id is not None:
            raise ValueError("an unreadable baseline cannot supply a head")
        if self.worker_excluded and (
            self.head_event_id is not None
            or self.baseline_error is not None
            or self.working_directory is not None
        ):
            raise ValueError("worker inventory carries identity and lineage only")
        bounded_text(self.native_id, 256)
        for item in (self.head_event_id, self.parent_native_id):
            if item is not None:
                bounded_text(item, 256)
        if self.working_directory is not None:
            bounded_text(self.working_directory, 4096)
        if self.relation is not None and self.parent_native_id is None:
            raise ValueError("relation needs parent")
        return self


class Origin(Closed):
    native_conversation_id: str
    native_event_id: str
    native_digest: str

    @model_validator(mode="after")
    def bounded(self) -> Self:
        for value in (
            self.native_conversation_id,
            self.native_event_id,
            self.native_digest,
        ):
            bounded_text(value, 256)
        return self


class RecordReference(Closed):
    kind: Literal["record"] = "record"
    store: Store
    id: UUID


class EventIdentity(Closed):
    conversation_id: UUID
    native_event_id: str = Field(min_length=1, max_length=256)

    @model_validator(mode="after")
    def bounded_identity(self) -> Self:
        bounded_text(self.native_event_id, 256)
        return self


# Keep the enum inline in tool schemas: their compiler rejects a default beside $ref.
ArchiveGeneration = Literal[1, 2]


def _archived_range_generation(notice: object) -> ArchiveGeneration:
    return 2 if notice == POSITION_NOTICE else 1


class RangeReference(Closed):
    kind: Literal["range"] = "range"
    generation: ArchiveGeneration = Field(default=1, exclude_if=lambda n: n == 1)
    start: int = Field(ge=0)
    count: int = Field(gt=0)

    @model_validator(mode="after")
    def aligned(self) -> Self:
        if self.count & (self.count - 1) or self.start % self.count:
            raise ValueError("unaligned binary range")
        if self.count > 2**62 or self.start + self.count > 2**63 - 1:
            raise ValueError("range exceeds signed position bound")
        return self


class LeafRef(Closed):
    kind: Literal["leaf"] = "leaf"
    position: int = Field(ge=0)


class ParentRef(Closed):
    kind: Literal["parent"] = "parent"
    id: int = Field(gt=0)


class ChatRef(Closed):
    kind: Literal["chat"] = "chat"
    id: int = Field(gt=0, le=2**53 - 1)
    offset: int = Field(default=0, ge=0, le=62)
    proof: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{24}$", exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def continuation(self) -> Self:
        if (self.offset == 0) != (self.proof is None):
            raise ValueError("a chat continuation requires its proof")
        return self


type NodeRef = Annotated[LeafRef | ParentRef | ChatRef, Field(discriminator="kind")]
type Reference = Annotated[
    RecordReference | RangeReference | LeafRef | ParentRef | ChatRef,
    Field(discriminator="kind"),
]


def _canonical_uuid(value: object) -> object:
    if isinstance(value, str) and str(UUID(value)) != value:
        raise ValueError("uuid must be canonical")
    return value


def _signed_sequence(value: str) -> str:
    if int(value) > 2**63 - 1:
        raise ValueError("sequence exceeds signed storage bound")
    return value


def _utc_time(value: str) -> str:
    if datetime.fromisoformat(value).utcoffset() != timedelta(0):
        raise ValueError("nexus time must be utc")
    return value


type NexusUUID = Annotated[UUID, BeforeValidator(_canonical_uuid)]
type NexusSequence = Annotated[
    str, Field(pattern=r"^[1-9][0-9]*$"), AfterValidator(_signed_sequence)
]
type NexusProgress = Annotated[
    str, Field(pattern=r"^(0|[1-9][0-9]*)$"), AfterValidator(_signed_sequence)
]
type NexusTime = Annotated[
    str,
    Field(
        pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(\.[0-9]+)?(Z|\+00:00)$",
        json_schema_extra={"format": "date-time"},
    ),
    AfterValidator(_utc_time),
]
type NexusStatus = Literal["complete", "error", "cancelled"]
type NexusDigest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class NexusToolAttributes(Closed):
    generation_seq: NexusSequence
    position: int = Field(gt=0)
    status: NexusStatus
    created_at: NexusTime
    reverted_at: NexusTime | None


class NexusAttributes(Closed):
    capture_id: NexusUUID
    export_seq: NexusSequence
    run_id: NexusUUID
    retry_of_run_id: NexusUUID | None
    message_id: NexusUUID | None
    message_seq: NexusSequence | None
    message_created_at: NexusTime | None
    turn_status: NexusStatus
    completed_at: NexusTime
    error_code: str | None
    publication_warning_code: str | None
    envelope_sha256: NexusDigest
    event_count: int = Field(ge=2)
    tool: NexusToolAttributes | None

    @model_validator(mode="after")
    def valid_source(self) -> Self:
        message = (self.message_id, self.message_seq, self.message_created_at)
        if self.tool is None and any(value is None for value in message):
            raise ValueError("nexus message attribution is incomplete")
        if self.tool is not None and any(value is not None for value in message):
            raise ValueError("nexus message/tool attribution mismatch")
        for value in (self.error_code, self.publication_warning_code):
            if value is not None:
                bounded_text(value, 256)
        return self


class TextAttributes(Closed):
    secret_omissions: int = Field(ge=0)
    inherited_origin: Origin | None = None
    nexus: NexusAttributes | None = None


class Delivery(Closed):
    kind: Literal["question", "answer", "answer_note", "report"]
    carrier_event_id: str
    call_id: str | None = None
    delivery_id: str | None = None
    question_id: str | None = None
    sender_id: str | None = None
    ordinal: int = Field(ge=0)

    @model_validator(mode="after")
    def bounded(self) -> Self:
        for value in (
            self.carrier_event_id,
            self.call_id,
            self.delivery_id,
            self.question_id,
            self.sender_id,
        ):
            if value is not None:
                bounded_text(value, 256)
        if self.kind == "report" and self.sender_id is None:
            raise ValueError("report requires an evidenced sender")
        return self


class SpeechAttributes(TextAttributes):
    delivery: Delivery | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class CallAttributes(TextAttributes):
    native_call_id: str
    tool_name: str
    omitted_characters: int | None = Field(
        default=None, ge=0, exclude_if=lambda value: value is None
    )


class SourceOutput(Closed):
    state: Literal["reported", "absent", "truncated"]
    omitted_characters: int | None = Field(ge=0)


class ResultAttributes(TextAttributes):
    native_call_id: str
    outcome: Literal["ok", "error", "unknown"]
    child_native_id: str | None = None
    omitted_characters: int = Field(ge=0)
    source_output: SourceOutput | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    exit_code: int | None = Field(default=None, exclude_if=lambda value: value is None)


class AttachmentAttributes(TextAttributes):
    reference: str
    media_type: str
    text_availability: Literal["full", "partial", "none"]


class ContextAttributes(TextAttributes):
    context_kind: Literal["instructions", "environment", "compaction", "other"]
    native_name: str | None = None
    native_source_reference: str | None = None
    body_retention: Literal["reference_only"]


class MemoryAttributes(Closed):
    tool_name: str
    references: tuple[Reference, ...] = Field(max_length=100)
    omitted_reference_count: int = Field(ge=0)
    submission_id: UUID | None = None
    inherited_origin: Origin | None = None
    nexus: NexusAttributes | None = None


class GapAttributes(Closed):
    reason: Literal["unreadable", "unsupported"]
    inherited_origin: Origin | None = None


class RevisionAttributes(Closed):
    reason: Literal["branch"]
    inherited_origin: Origin | None = None


_ATTRIBUTES: dict[str, type[Closed]] = {
    "text": SpeechAttributes,
    "tool_call": CallAttributes,
    "tool_result": ResultAttributes,
    "attachment": AttachmentAttributes,
    "context": ContextAttributes,
    "memory_reference": MemoryAttributes,
    "gap": GapAttributes,
    "revision": RevisionAttributes,
}


class Event(Closed):
    native_event_id: str
    native_digest: str
    turn_id: str | None = None
    native_parent_id: str | None = None
    role: Role
    kind: Kind
    attributes: dict[str, JsonValue]
    text: str
    occurred_at: datetime | None = None

    @model_validator(mode="after")
    def valid_event(self) -> Self:
        pending = list(
            cast(dict[str, JsonValue], self.model_dump(mode="json")).values()
        )
        while pending:
            item = pending.pop()
            if isinstance(item, str) and "\x00" in item:
                raise MemoryError("unsupported")
            if isinstance(item, dict):
                pending.extend(item.keys())
                pending.extend(item.values())
            elif isinstance(item, list):
                pending.extend(item)
        for item in (self.native_event_id, self.native_digest):
            bounded_text(item, 256)
        for item in (self.turn_id, self.native_parent_id):
            if item is not None:
                bounded_text(item, 256)
        attributes = _ATTRIBUTES[self.kind].model_validate_json(
            json.dumps(self.attributes)
        )
        if isinstance(attributes, SpeechAttributes) and attributes.delivery is not None:
            speakers = {
                "question": {"assistant", "peer"},
                "answer": {"owner"},
                "answer_note": {"owner"},
                "report": {"peer"},
            }
            if self.role not in speakers[attributes.delivery.kind]:
                raise ValueError("delivery speaker conflicts with its evidence")
        if self.attributes.get("nexus") is not None and (
            self.kind
            not in {
                "text",
                "tool_call",
                "tool_result",
                "attachment",
                "memory_reference",
            }
            or self.attributes.get("inherited_origin") is not None
        ):
            raise ValueError("invalid nexus event kind or native lineage")
        for item in self.attributes.values():
            if isinstance(item, str):
                bounded_text(item, 4096)
        for name in (
            "native_call_id",
            "tool_name",
            "child_native_id",
            "native_name",
            "media_type",
        ):
            item = self.attributes.get(name)
            if isinstance(item, str):
                bounded_text(item, 256)
        if (
            self.kind in {"context", "memory_reference", "gap", "revision"}
            and self.text
        ):
            raise ValueError("reference/structural event has no body")
        if self.occurred_at is not None and self.occurred_at.utcoffset() is None:
            raise ValueError("native time must be timezone aware")
        if encoded_size(self.model_dump(mode="json")) > EVENT_BYTES:
            raise MemoryError("event_too_large")
        return self


def normalize_event(value: Mapping[str, object], *, stock_call: bool = False) -> Event:
    """Apply central retention policy after the provider bound native identity."""
    data = dict(value)
    original_attributes = value.get("attributes")
    if not isinstance(original_attributes, Mapping):
        raise MemoryError("invalid_input")
    attributes = dict(cast(Mapping[str, object], original_attributes))
    text = value.get("text")
    kind = value.get("kind")
    if not isinstance(text, str):
        raise MemoryError("invalid_input")
    if "\x00" in text:
        raise MemoryError("unsupported")
    retained, omissions = redact_secrets(text)
    for name, item in attributes.items():
        if isinstance(item, str):
            attributes[name], count = redact_secrets(item)
            omissions += count
    delivery = attributes.get("delivery")
    if isinstance(delivery, dict):
        retained_delivery = dict(cast(dict[str, object], delivery))
        for name, item in retained_delivery.items():
            if isinstance(item, str):
                retained_delivery[name], count = redact_secrets(item)
                omissions += count
        attributes["delivery"] = retained_delivery
    if kind in {"text", "tool_call", "tool_result", "attachment", "context"}:
        previous = attributes.get("secret_omissions", 0)
        if type(previous) is not int or previous < 0:
            raise MemoryError("invalid_input")
        attributes["secret_omissions"] = previous + omissions
    trim_arguments = kind == "tool_call" and stock_call
    if kind == "tool_result" or trim_arguments:
        retained, omitted = clip_tool_text(retained, arguments=trim_arguments)
        previous = attributes.get("omitted_characters", 0)
        if type(previous) is not int or previous < 0:
            raise MemoryError("invalid_input")
        attributes["omitted_characters"] = previous + omitted
    if kind in {"context", "memory_reference", "gap", "revision"}:
        retained = ""
    data["text"] = retained
    data["attributes"] = attributes
    try:
        return Event.model_validate(data)
    except ValidationError as error:
        for issue in error.errors(include_input=False):
            cause = issue.get("ctx", {}).get("error")
            if isinstance(cause, MemoryError) and cause.code in {
                "event_too_large",
                "unsupported",
            }:
                raise cause from None
        raise


type CaptureDigest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class Occurrence(Closed):
    native_event_id: str
    native_digest: str
    capture_digest: CaptureDigest
    records: tuple[Event, ...] = Field(max_length=BATCH_EVENTS)

    @model_validator(mode="after")
    def evidence(self) -> Self:
        bounded_text(self.native_event_id, 256)
        bounded_text(self.native_digest, 256)
        for record in self.records:
            if record.role == "tool" or record.kind not in {
                "text",
                "attachment",
                "context",
                "gap",
                "revision",
            }:
                raise ValueError("native capture excludes ordinary tool records")
            if record.attributes.get("nexus") is not None:
                raise ValueError("native capture excludes nexus records")
            delivery = record.attributes.get("delivery")
            if delivery is None:
                if (record.native_event_id, record.native_digest) != (
                    self.native_event_id,
                    self.native_digest,
                ):
                    raise ValueError("ordinary records must keep their source identity")
                continue
            assert isinstance(delivery, dict)
            if (
                delivery["carrier_event_id"] != self.native_event_id
                or record.attributes.get("inherited_origin") is not None
                or not record.native_event_id.startswith("delivery:")
                or len(record.native_event_id) != 73
                or any(
                    char not in "0123456789abcdef"
                    for char in record.native_event_id[9:]
                )
            ):
                raise ValueError("derived speech requires its current delivery carrier")
        return self


def memory_reference_attributes(tool_name: str, value: object) -> dict[str, JsonValue]:
    """Extract identities only; malformed save inputs never acquire a text body."""
    bounded_text(tool_name, 256)
    found: dict[Reference, None] = {}
    pending: list[tuple[object, ArchiveGeneration]] = [(value, 1)]
    submission: UUID | None = None
    while pending:
        item, generation = pending.pop()
        if isinstance(item, Closed):
            item = item.model_dump(mode="json")
        if isinstance(item, dict):
            fields = cast(dict[str, object], item)
            store, identifier = fields.get("store"), fields.get("id")
            if (
                isinstance(store, str)
                and store
                in {
                    "source_record",
                    "memory_log",
                    "memory_summary",
                }
                and isinstance(identifier, str)
            ):
                try:
                    found[
                        RecordReference(store=cast(Store, store), id=UUID(identifier))
                    ] = None
                except ValueError:
                    pass
            start, count = fields.get("start"), fields.get("count")
            if type(start) is int and type(count) is int:
                try:
                    found[
                        RangeReference.model_validate(
                            {
                                "start": start,
                                "count": count,
                                "generation": fields.get(
                                    "generation",
                                    generation
                                    if isinstance(fields.get("text"), str)
                                    else 1,
                                ),
                            }
                        )
                    ] = None
                except ValueError:
                    pass
            # A saved line explicitly carries its navigation handle.
            handle = fields.get("node")
            if isinstance(handle, dict):
                try:
                    found[TypeAdapter(NodeRef).validate_python(handle)] = None
                except ValueError:
                    pass
            if (
                tool_name in {"memory.view", "memory_view"}
                and fields.get("mode") == "full"
            ):
                suffix = fields.get("pending")
                if isinstance(suffix, list):
                    for entry in cast(list[object], suffix):
                        try:
                            found[LeafRef.model_validate(entry)] = None
                        except ValueError:
                            pass
            key = fields.get("submission_id")
            if tool_name in {"memory_save_note", "memory.save_note"} and isinstance(
                key, str
            ):
                try:
                    submission = UUID(key)
                except ValueError:
                    pass
            # A window's previews are evidence. Its anchor and frontiers are navigation.
            window = fields.get("window")
            is_open = tool_name in {"memory_open", "memory.open"}
            if is_open and isinstance(window, dict):
                pending.append((cast(dict[str, object], window).get("records"), 1))
            pending.extend(
                (
                    child,
                    _archived_range_generation(fields.get("notice"))
                    if key == "nodes"
                    else 1,
                )
                for key, child in fields.items()
                if key != "window" or not is_open
            )
        elif isinstance(item, list | tuple):
            pending.extend(
                (child, generation) for child in cast(Sequence[object], item)
            )
    references = list(found)
    result: dict[str, JsonValue] = {
        "tool_name": tool_name,
        "references": [item.model_dump(mode="json") for item in references[:100]],
        "omitted_reference_count": max(0, len(references) - 100),
    }
    if submission is not None:
        result["submission_id"] = str(submission)
    return result


class Submission(Lane):
    kind: Literal["native"]
    submission_id: UUID
    native_conversation_id: str | None = Field(default=None, max_length=256)

    @model_validator(mode="after")
    def valid_association(self) -> Self:
        validate_association(self.native_conversation_id)
        return self


class NexusSubmission(Closed):
    kind: Literal["nexus"]
    client: Literal["nexus-owner"]
    owner_user_id: UUID
    submission_id: UUID
    native_conversation_id: str | None = Field(default=None, max_length=256)

    @model_validator(mode="after")
    def valid_association(self) -> Self:
        validate_association(self.native_conversation_id)
        return self


type NoteProducer = Annotated[Submission | NexusSubmission, Field(discriminator="kind")]


class NoteReceipt(Closed):
    store: Literal["memory_log"] = "memory_log"
    id: UUID
    created_at: datetime
    native_conversation_id: str | None


class LaneReceipt(Closed):
    lane: Lane
    activated_at: datetime
    last_inventory_at: datetime | None


class ConversationReceipt(Closed):
    id: UUID
    provider: Provider
    native_id: str
    machine: str | None
    account: str | None
    capture_after_event_id: str | None
    baseline_error: BaselineError | None
    checkpoint_event_id: str | None
    checkpoint_native_digest: str | None
    checkpoint_capture_digest: CaptureDigest | None = None
    capture_generation: int = Field(ge=0)
    worker_excluded: bool = False
    last_read_at: datetime | None
    capture_error: str | None
    foreign: bool = False


class NodeActivity(Closed):
    at: AwareDatetime
    receipt: bool


class Node(Closed):
    node: NodeRef
    level: int = Field(ge=0, le=62)
    first: int = Field(ge=0)
    last: int = Field(ge=0)
    part_count: int = Field(gt=0)
    activity: NodeActivity | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    text: str

    @classmethod
    def from_graph(cls, row: GraphNode) -> Self:
        handle: NodeRef
        if row.leaf_position is not None:
            handle = LeafRef(position=row.leaf_position)
        elif row.snapshot is not None:
            handle = ChatRef(id=row.id)
        else:
            handle = ParentRef(id=row.id)
        return cls(
            node=handle,
            level=row.level,
            first=row.first_position,
            last=row.last_position,
            part_count=row.count,
            activity=(
                NodeActivity(at=row.activity_at, receipt=row.activity_is_receipt)
                if row.chat_part_count is not None
                else None
            ),
            text=row.text,
        )

    @property
    def reference(self) -> NodeRef:
        return self.node

    @property
    def count(self) -> int:
        return self.part_count

    @model_validator(mode="after")
    def bounds(self) -> Self:
        if self.last - self.first + 1 < self.count:
            raise ValueError("node bounds cannot contain its leaves")
        if self.activity is None and self.count != 1 << self.level:
            raise ValueError("original node width disagrees with its part count")
        if self.activity is not None and self.count < 1 << self.level:
            raise ValueError("a chat unit must cover at least one part")
        if isinstance(self.node, LeafRef):
            if (
                self.level
                or self.first != self.node.position
                or self.last != self.first
                or self.activity is not None
            ):
                raise ValueError("leaf position differs from its bounds")
        elif isinstance(self.node, ChatRef):
            if self.level or self.activity is None:
                raise ValueError("a chat is one dated pairing unit")
        elif self.level == 0:
            raise ValueError("a parent has two children")
        return self


NavigationNode = Node


def _as_utc(value: datetime) -> datetime:
    return value.astimezone(UTC)


type SourceTimestamp = Annotated[AwareDatetime, AfterValidator(_as_utc)]


class Fragment(Closed):
    ref: RecordReference
    part: int = Field(ge=0)
    byte_offset: int = Field(ge=0)
    text: str = Field(min_length=1)

    @model_validator(mode="after")
    def retained_part(self) -> Self:
        if self.ref.store != "source_record":
            raise ValueError("an excerpt cites source records")
        return self


class Excerpt(Closed):
    event: EventIdentity
    first_position: int = Field(ge=0)
    part_count: int = Field(gt=0)
    role: Literal["owner", "assistant", "peer"]
    provider: Provider
    machine: Machine | None
    account: Account | None
    occurred_at: SourceTimestamp | None
    received_at: SourceTimestamp
    fragments: tuple[Fragment, ...] = Field(min_length=1)
    omitted_bytes: int = Field(ge=0)

    @model_validator(mode="after")
    def ordered_fragments(self) -> Self:
        previous: Fragment | None = None
        for fragment in self.fragments:
            if fragment.part >= self.part_count or (
                previous is not None
                and (
                    fragment.part < previous.part
                    or (
                        fragment.part == previous.part
                        and (
                            fragment.ref != previous.ref
                            or fragment.byte_offset
                            <= previous.byte_offset + len(previous.text.encode())
                        )
                    )
                )
            ):
                raise ValueError("excerpt fragments must be ordered and disjoint")
            previous = fragment
        return self


class Exchange(Closed):
    owner: tuple[Excerpt, ...] = Field(min_length=1)
    omitted_owner_events: int = Field(ge=0)
    preceding: Excerpt | None
    following: Excerpt | None

    @model_validator(mode="after")
    def conversation_order(self) -> Self:
        if any(excerpt.role != "owner" for excerpt in self.owner) or any(
            excerpt is not None and excerpt.role == "owner"
            for excerpt in (self.preceding, self.following)
        ):
            raise ValueError("an exchange separates owner and neighboring messages")
        end = 0
        for excerpt in (self.preceding, *self.owner, self.following):
            if excerpt is None:
                continue
            if (
                excerpt.first_position < end
                or excerpt.event.conversation_id != self.owner[0].event.conversation_id
            ):
                raise ValueError("an exchange stays in conversation order")
            end = excerpt.first_position + excerpt.part_count
        return self


class ViewCoverage(Closed):
    revision: int = Field(ge=0)
    through: int = Field(ge=0)
    admitted_through: int = Field(ge=0)
    represented_ready_parts: int = Field(ge=0)
    omitted_ready_parts: int = Field(ge=0)

    @model_validator(mode="after")
    def coverage(self) -> Self:
        if not (
            self.represented_ready_parts + self.omitted_ready_parts
            == self.through
            <= self.admitted_through
        ):
            raise ValueError("inconsistent ready coverage")
        return self


class ReadyView(ViewCoverage):
    # Generation continues to identify the append-only ledger for memory_date.
    generation: Literal[2] = 2
    nodes: tuple[Node, ...]
    recent: tuple[Exchange, ...] = Field(max_length=RECENT_EXCHANGES)
    browse_cursor: str = Field(max_length=CURSOR_CHARACTERS)

    @model_validator(mode="after")
    def complete_brief(self) -> Self:
        if self.represented_ready_parts != sum(node.count for node in self.nodes):
            raise ValueError("briefing node count disagrees with its coverage")
        return self


class Sample(Closed):
    store: Store
    id: UUID
    nodes: tuple[Node, ...]
    partial_coverage: bool


type DreamReference = Annotated[
    RecordReference | LeafRef | ParentRef, Field(discriminator="kind")
]


class DreamInput(Closed):
    generation: ArchiveGeneration = Field(default=1, exclude_if=lambda n: n == 1)
    seed_start: int
    seed_end: int
    cutoff: int
    nodes: tuple[Node, ...]
    sample: tuple[Sample, ...]
    references: tuple[DreamReference, ...]


class DreamNote(Closed):
    text: str
    references: tuple[DreamReference, ...] = Field(
        min_length=1, max_length=DREAM_REFERENCES
    )


class DreamResult(Closed):
    notes: tuple[DreamNote, ...] = Field(max_length=DREAM_NOTES)


class ViewPage(ViewCoverage):
    generation: Literal[2] = 2
    mode: Literal["brief", "full"]
    notice: str
    nodes: tuple[Node, ...]
    recent: tuple[Exchange, ...] = Field(max_length=RECENT_EXCHANGES)
    pending: tuple[LeafRef, ...]
    cursor: str | None = Field(max_length=CURSOR_CHARACTERS)
    browse_cursor: str | None = Field(max_length=CURSOR_CHARACTERS)

    @model_validator(mode="after")
    def continuation(self) -> Self:
        if self.cursor and not (self.nodes or self.recent or self.pending):
            raise ValueError("empty continuation")
        if self.mode == "full" and (
            self.recent or self.omitted_ready_parts or self.browse_cursor
        ):
            raise ValueError("invalid full view")
        if self.mode == "brief" and self.pending:
            raise ValueError("briefing cannot enumerate the pending suffix")
        if any(row.last >= self.through for row in self.nodes) or any(
            not self.through <= ref.position < self.admitted_through
            for ref in self.pending
        ):
            raise ValueError("entry outside frozen bounds")
        for exchange in self.recent:
            for quote in (exchange.preceding, *exchange.owner, exchange.following):
                if (
                    quote
                    and quote.first_position + quote.part_count > self.admitted_through
                ):
                    raise ValueError("recent excerpt outside frozen bounds")
        return self


class PairSearchInput(Closed):
    query: str = Field(min_length=1, max_length=SEARCH_QUERY_CHARACTERS)
    limit: int = Field(default=10, ge=1, le=20)

    @model_validator(mode="after")
    def valid_query(self) -> Self:
        bounded_text(self.query, SEARCH_QUERY_BYTES)
        return self


class SearchInput(PairSearchInput):
    stores: tuple[Store, ...] = Field(
        default=("source_record", "memory_log", "memory_summary"),
        min_length=1,
        max_length=3,
    )
    kinds: tuple[SearchKind, ...] | None = Field(default=None, max_length=10)

    @model_validator(mode="after")
    def unique_filters(self) -> Self:
        if len(set(self.stores)) != len(self.stores) or (
            self.kinds is not None and len(set(self.kinds)) != len(self.kinds)
        ):
            raise ValueError("invalid search input")
        return self


class ViewInput(Closed):
    cursor: str | None = Field(default=None, max_length=CURSOR_CHARACTERS)


class ZoomInput(Closed):
    node: NodeRef


class DateInput(Closed):
    generation: Literal[1, 2] = 1
    position: int = Field(ge=0)

    @model_validator(mode="after")
    def signed_position(self) -> Self:
        if self.position > 2**63 - 1:
            raise ValueError("position exceeds signed storage bound")
        return self


class OpenInput(Closed):
    identities: tuple[RecordReference, ...] = Field(
        default=(), max_length=OPEN_IDENTITIES
    )
    event: EventIdentity | None = None
    around: RecordReference | None = None
    cursor: str | None = Field(default=None, max_length=CURSOR_CHARACTERS)

    @model_validator(mode="after")
    def one_selector(self) -> Self:
        if (
            sum(
                (bool(self.identities), self.event is not None, self.around is not None)
            )
            != 1
        ):
            raise ValueError("open needs identities, an event, or an anchor")
        if self.around is not None and (
            self.around.store != "source_record" or self.cursor is not None
        ):
            raise ValueError("a window needs a source record and no cursor")
        if len(set(self.identities)) != len(self.identities):
            raise ValueError("duplicate identities")
        return self


class Synthesis(Closed):
    generation: ArchiveGeneration = Field(default=1, exclude_if=lambda n: n == 1)
    seed_start: int = Field(ge=0)
    seed_end: int = Field(ge=0)
    references: tuple[Reference, ...] = Field(min_length=1, max_length=DREAM_REFERENCES)


class Provenance(Closed):
    provider: Provider | None = None
    machine: str | None = None
    account: str | None = None
    conversation_id: UUID | None = None
    native_conversation_id: str | None = None
    occurred_at: datetime | None = None
    received_at: datetime | None = None
    created_at: datetime | None = None
    agent_submission: NoteProducer | None = None
    synthesis: Synthesis | None = None
    legacy: bool = False

    @field_validator("occurred_at", "received_at", "created_at")
    @classmethod
    def utc_timestamp(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.utcoffset() is None:
            raise ValueError("provenance time must be timezone aware")
        return _as_utc(value)


class RecordBase(Closed):
    store: Store
    id: UUID
    role: Literal["owner", "assistant", "peer", "tool", "host", "unknown", "agent"]
    text: str
    provenance: Provenance
    native_event_id: str | None = None
    native_digest: str | None = None
    turn_id: str | None = None
    native_parent_id: str | None = None
    part: int | None = None
    part_count: int | None = None
    source_memory_ids: tuple[UUID, ...] = ()
    clipped: bool = False

    @model_serializer(mode="wrap")
    def complete_read_result(
        self, serialize: SerializerFunctionWrapHandler
    ) -> dict[str, JsonValue]:
        # Stored event attributes and historical citations retain their sparse
        # encoding. A public record implements the closed tool result schema.
        wire = serialize(self)
        attributes = wire["attributes"]
        match wire["kind"]:
            case "text":
                attributes.setdefault("delivery", None)
            case "tool_call":
                attributes.setdefault("omitted_characters", None)
            case "tool_result":
                attributes.setdefault("source_output", None)
                attributes.setdefault("exit_code", None)
            case "memory_reference":
                for ref in attributes["references"]:
                    if ref["kind"] == "range":
                        ref.setdefault("generation", 1)
            case _:
                pass
        synthesis = wire["provenance"]["synthesis"]
        if synthesis is not None:
            synthesis.setdefault("generation", 1)
            for ref in synthesis["references"]:
                if ref["kind"] == "range":
                    ref.setdefault("generation", 1)
        return wire

    @property
    def reference(self) -> RecordReference:
        return RecordReference(store=self.store, id=self.id)

    @property
    def event_reference(self) -> EventIdentity | None:
        conversation_id = self.provenance.conversation_id
        if (
            self.store != "source_record"
            or conversation_id is None
            or self.native_event_id is None
        ):
            return None
        return EventIdentity(
            conversation_id=conversation_id, native_event_id=self.native_event_id
        )


class TextRecord(RecordBase):
    kind: Literal["text"]
    attributes: SpeechAttributes


class CallRecord(RecordBase):
    kind: Literal["tool_call"]
    attributes: CallAttributes


class ResultRecord(RecordBase):
    kind: Literal["tool_result"]
    attributes: ResultAttributes


class AttachmentRecord(RecordBase):
    kind: Literal["attachment"]
    attributes: AttachmentAttributes


class ContextRecord(RecordBase):
    kind: Literal["context"]
    attributes: ContextAttributes


class MemoryRecord(RecordBase):
    kind: Literal["memory_reference"]
    attributes: MemoryAttributes


class GapRecord(RecordBase):
    kind: Literal["gap"]
    attributes: GapAttributes


class RevisionRecord(RecordBase):
    kind: Literal["revision"]
    attributes: RevisionAttributes


class NoteRecord(RecordBase):
    kind: Literal["note"]
    attributes: None = None


class SummaryRecord(RecordBase):
    kind: Literal["summary"]
    attributes: None = None


type Record = Annotated[
    TextRecord
    | CallRecord
    | ResultRecord
    | AttachmentRecord
    | ContextRecord
    | MemoryRecord
    | GapRecord
    | RevisionRecord
    | NoteRecord
    | SummaryRecord,
    Field(discriminator="kind"),
]
_RECORD: TypeAdapter[Record] = TypeAdapter(Record)


class PreviewFields(RecordBase):
    ref: RecordReference
    full_event: EventIdentity | None

    @model_validator(mode="after")
    def preview_references(self) -> Self:
        if (
            self.ref != self.reference
            or self.full_event != self.event_reference
            or (self.store == "source_record") != (self.full_event is not None)
        ):
            raise ValueError("preview references must identify the selected record")
        return self


class TextPreview(TextRecord, PreviewFields): ...


class CallPreview(CallRecord, PreviewFields): ...


class ResultPreview(ResultRecord, PreviewFields): ...


class AttachmentPreview(AttachmentRecord, PreviewFields): ...


class ContextPreview(ContextRecord, PreviewFields): ...


class MemoryPreview(MemoryRecord, PreviewFields): ...


class GapPreview(GapRecord, PreviewFields): ...


class RevisionPreview(RevisionRecord, PreviewFields): ...


class NotePreview(NoteRecord, PreviewFields): ...


class SummaryPreview(SummaryRecord, PreviewFields): ...


type Preview = Annotated[
    TextPreview
    | CallPreview
    | ResultPreview
    | AttachmentPreview
    | ContextPreview
    | MemoryPreview
    | GapPreview
    | RevisionPreview
    | NotePreview
    | SummaryPreview,
    Field(discriminator="kind"),
]


def build_record(**values: object) -> Record:
    attributes = values.get("attributes")
    if attributes is not None:
        values["attributes"] = _ATTRIBUTES[
            cast(str, values["kind"])
        ].model_validate_json(json.dumps(attributes))
    return _RECORD.validate_python(values)


class Missing(Closed):
    kind: Literal["missing"] = "missing"
    store: Store
    id: UUID
    error: Literal["not_found", "retired"] = "not_found"


type OpenRecord = Annotated[Record | Missing, Field(discriminator="kind")]


type WindowStop = Literal[
    "limit", "archive_edge", "scan_limit", "inherited", "revision", "unreadable"
]


class OpenWindowSide(Closed):
    stop: WindowStop
    skipped: int = Field(ge=0)
    unsupported_gaps: int = Field(ge=0)
    frontier: RecordReference | None

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if self.unsupported_gaps > self.skipped:
            raise ValueError("unsupported gaps are a subset of skipped events")
        if (self.frontier is not None) != (self.stop == "scan_limit") or (
            self.frontier is not None and self.frontier.store != "source_record"
        ):
            raise ValueError("scan_limit needs a source record frontier")
        return self


class OpenWindow(Closed):
    anchor: RecordReference
    before: OpenWindowSide
    after: OpenWindowSide
    records: tuple[Preview, ...] = Field(min_length=1, max_length=5)

    @model_validator(mode="after")
    def window_records(self) -> Self:
        events: set[EventIdentity] = set()
        anchor: int | None = None
        for index, row in enumerate(self.records):
            if row.full_event is None:
                raise ValueError("a window contains source event records")
            events.add(row.full_event)
            if row.ref == self.anchor:
                anchor = index
        if (
            len(events) != len(self.records)
            or len({event.conversation_id for event in events}) != 1
        ):
            raise ValueError("window events must be distinct and in one conversation")
        if anchor is None or anchor > 2 or len(self.records) - anchor - 1 > 2:
            raise ValueError(
                "a window needs its anchor and at most two events per side"
            )
        return self


class OpenPage(Closed):
    notice: str
    records: tuple[OpenRecord, ...]
    cursor: str | None
    remaining: int
    window: OpenWindow | None

    @model_validator(mode="after")
    def window_is_complete(self) -> Self:
        if self.window is not None and (
            self.records or self.cursor is not None or self.remaining != 0
        ):
            raise ValueError("a window carries its own records without pagination")
        return self


class SearchResult(Closed):
    notice: str
    records: tuple[Preview, ...]
    lexical_candidates: int
    semantic_candidates: int
    candidates: int
    returned: int
    omitted_limit: int
    omitted_bytes: int
    missing_embeddings: int


class PairSearchCandidate(Closed):
    id: str = Field(min_length=1, max_length=19, pattern=r"^[1-9][0-9]*$")
    text: str
    clipped: bool
    activity_at: AwareDatetime
    activity_is_receipt: bool


class PairSearchResult(Closed):
    nodes: tuple[PairSearchCandidate, ...]
    lexical_candidates: int
    semantic_candidates: int
    retryable_missing_embeddings: int = Field(ge=0)
    parked_embeddings: int = Field(ge=0)


class ZoomResult(Closed):
    notice: str
    nodes: tuple[NavigationNode, ...] = ()
    record: Record | None = None
    full_event: EventIdentity | None = None


class DateResult(Closed):
    notice: str
    position: int
    occurred_at: datetime | None
    received_at: datetime
    note_created_at: bool
