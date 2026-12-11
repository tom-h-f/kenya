"""Drain a collector stream without letting one failed request end the run.

twscrape 0.21 raises when a request fails (`AbortReqError`, `ApiError`,
`XClIdParseError`, `ParseError`) where 0.20 ended the iteration early. The old
behaviour let a failure pass as "X has nothing here": on 2026-12-11 every
reply fetch from a suspended account came back empty and its conversation was
marked collected. Callers now get the rows that did arrive plus whether the
stream finished, and only a finished stream may be recorded as done.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from typing import TypeVar

log = logging.getLogger("kenya_monitor")

T = TypeVar("T")


async def drain(stream: AsyncIterator[T], what: str) -> tuple[list[T], bool]:
    """(items received, True when the stream ended normally)."""
    got: list[T] = []
    try:
        async for item in stream:
            got.append(item)
    except Exception as exc:
        log.warning("%s: request failed after %d item(s): %s: %s",
                    what, len(got), type(exc).__name__, str(exc)[:300])
        return got, False
    return got, True
