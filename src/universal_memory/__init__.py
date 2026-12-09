from importlib import import_module
from typing import TYPE_CHECKING

from .policy import MemoryError

if TYPE_CHECKING:
    from .archive import note_id
    from .dreaming import render_dream_view
    from .store import (
        MemoryStore,
        collect_ready_view,
        render_nexus_ready_view,
        render_ready_view,
    )
    from .types import (
        BaselineError,
        Conversation,
        ConversationReceipt,
        DateInput,
        DateResult,
        DreamInput,
        DreamNote,
        DreamResult,
        Event,
        EventIdentity,
        Lane,
        LaneReceipt,
        LeafRef,
        NexusSubmission,
        Node,
        NodeRef,
        NoteProducer,
        NoteReceipt,
        OpenInput,
        OpenPage,
        ParentRef,
        RangeReference,
        ReadyView,
        Record,
        RecordReference,
        Reference,
        SearchInput,
        SearchResult,
        Submission,
        ViewInput,
        ViewPage,
        ZoomInput,
        ZoomResult,
        memory_reference_attributes,
        normalize_event,
    )

__all__ = [
    "BaselineError",
    "Conversation",
    "ConversationReceipt",
    "DateInput",
    "DateResult",
    "DreamInput",
    "DreamNote",
    "DreamResult",
    "Event",
    "EventIdentity",
    "Lane",
    "LaneReceipt",
    "LeafRef",
    "MemoryError",
    "MemoryStore",
    "NexusSubmission",
    "Node",
    "NodeRef",
    "NoteProducer",
    "NoteReceipt",
    "OpenInput",
    "OpenPage",
    "ParentRef",
    "RangeReference",
    "ReadyView",
    "Record",
    "RecordReference",
    "Reference",
    "SearchInput",
    "SearchResult",
    "Submission",
    "ViewInput",
    "ViewPage",
    "ZoomInput",
    "ZoomResult",
    "collect_ready_view",
    "memory_reference_attributes",
    "normalize_event",
    "note_id",
    "render_dream_view",
    "render_nexus_ready_view",
    "render_ready_view",
]


def __getattr__(name: str) -> object:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if name in {
        "MemoryStore",
        "collect_ready_view",
        "render_ready_view",
        "render_nexus_ready_view",
    }:
        source = ".store"
    elif name == "note_id":
        source = ".archive"
    elif name == "render_dream_view":
        source = ".dreaming"
    else:
        source = ".types"
    return getattr(import_module(source, __name__), name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
