"""Nexus capture identity shared by its service and the stopped operator."""

from datetime import UTC, datetime
from typing import Protocol, Self, cast
from uuid import UUID

from pydantic import model_validator

from .capture_identity import Closed, NexusDigest, NexusProgress, NexusTime, NexusUUID

REGISTRATION_ROW = """
SELECT capture_id, native_id, capture_after_event_id, captured_from,
       checkpoint_event_id, checkpoint_native_digest
FROM source_conversation
WHERE provider = 'nexus' AND native_id = %(owner)s
"""


class NexusRegistration(Closed):
    capture_id: NexusUUID
    owner_user_id: NexusUUID
    capture_after_message_seq: NexusProgress
    activated_at: NexusTime
    through_export_seq: NexusProgress
    through_export_sha256: NexusDigest | None

    @model_validator(mode="after")
    def progress_pair(self) -> Self:
        if (self.through_export_seq == "0") != (self.through_export_sha256 is None):
            raise ValueError("incomplete nexus progress")
        return self


class _RegistrationRow(Protocol):
    def __getitem__(self, key: str, /) -> object: ...


def registration_from_row(row: _RegistrationRow) -> NexusRegistration:
    checkpoint = cast(str | None, row["checkpoint_event_id"])
    return NexusRegistration(
        capture_id=cast(UUID, row["capture_id"]),
        owner_user_id=UUID(cast(str, row["native_id"])),
        capture_after_message_seq=cast(str, row["capture_after_event_id"]).removeprefix(
            "message-seq:"
        ),
        activated_at=cast(datetime, row["captured_from"]).astimezone(UTC).isoformat(),
        through_export_seq=checkpoint.removeprefix("export:") if checkpoint else "0",
        through_export_sha256=cast(str | None, row["checkpoint_native_digest"]),
    )
