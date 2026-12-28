"""Check a value against the set a schema denotes, and compare two such sets.

A schema is a typing annotation, or a combinator from this package where an
annotation cannot spell the set. `Validator` compiles one once into a Rust
validator tree. A check is a membership test on the object the caller holds,
nothing copied or coerced, or on the values a JSON document parses to; a
relation asks whether one schema's set lies inside another's.
"""

from ._markers import Regex
from ._valgebra import (
    MAX_DEFINITIONS,
    MAX_SCHEMA_DEPTH,
    MAX_SCHEMA_NODES,
    ValidationError,
    Validator,
    __version__,
    anything,
    complement,
    instance_of,
    intersection,
    nothing,
    recursive,
    union,
)

# A checker reads the name as true and the interpreter as written, which is what
# `typing.TYPE_CHECKING` is, without the module it is imported from.
TYPE_CHECKING = False
if TYPE_CHECKING:
    from ._items import ErrorItem
else:

    def __getattr__(name: str) -> type:
        """Load `ErrorItem` when it is first asked for: it needs `typing`."""
        if name == "ErrorItem":
            from ._items import ErrorItem  # noqa: PLC0415 - loaded when asked for

            return globals().setdefault(name, ErrorItem)
        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)


__all__ = [
    "MAX_DEFINITIONS",
    "MAX_SCHEMA_DEPTH",
    "MAX_SCHEMA_NODES",
    "ErrorItem",
    "Regex",
    "ValidationError",
    "Validator",
    "__version__",
    "anything",
    "complement",
    "instance_of",
    "intersection",
    "nothing",
    "recursive",
    "union",
]
