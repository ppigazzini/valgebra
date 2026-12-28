"""The type of a report's items, for a caller that annotates with one.

A module of its own because it needs `typing`, and `import valgebra` brings in
none: the package reads this file when a caller asks for the name.
"""

from typing import Literal, NotRequired, TypedDict


class ErrorItem(TypedDict):
    """One failure of a value, as `ValidationError.errors` holds it.

    `value` is a text of what was refused, and `path` leads to it. Where that is
    a key of the last mapping on the path, or a place inside one, the path ends at
    the key and `part` is `"key"`. An item of any other failure has no `part`.
    """

    code: str
    path: tuple[str | int, ...]
    message: str
    expected: str
    value: str
    part: NotRequired[Literal["key"]]
