"""Time zones that read no zone database, which a platform may not ship."""

from __future__ import annotations

import io
import zoneinfo


def zone(rule: bytes) -> zoneinfo.ZoneInfo:
    """Build the zone of a POSIX rule."""
    header = b"TZif2" + bytes(15) + bytes([0] * 19 + [1] + [0] * 3 + [4])
    block = header + bytes(6) + b"ZON\0"
    return zoneinfo.ZoneInfo.from_file(io.BytesIO(block * 2 + b"\n" + rule + b"\n"))


NEW_YORK = zone(b"EST5EDT,J67,J305")
