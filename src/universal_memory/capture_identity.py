"""Closed capture identity and registration values independent of memory views."""

from datetime import datetime, timedelta
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    model_validator,
)

type NativeProvider = Literal["codex", "claude", "antigravity", "jarvis"]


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
