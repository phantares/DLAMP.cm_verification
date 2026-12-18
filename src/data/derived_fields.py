"""Registry of derived fields (variables computed from other variables)."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from transforms.reduction import calculate_water_path

from .field import Field


@dataclass(frozen=True)
class DerivedField:
    """
    Definition of a derived variable.

    inputs        : raw variable names to read.
    compute       : (name, input_fields) -> Field.
    process_at    : inputs -> apply ReadOptions to each input before compute.
                    result -> read inputs untouched and apply ReadOptions to the result.
    is_2d         : True if the result is already vertically reduced, so
                    level/vertical selection is not allowed.
    """

    inputs: tuple[str, ...]
    compute: Callable[[str, Sequence[Field]], Field]
    process_at: Literal["inputs", "result"] = "inputs"
    is_2d: bool = False

    def __post_init__(self):
        if self.process_at not in ("inputs", "result"):
            raise ValueError(f"invalid process_at: {self.process_at!r}")


def _water_path(name: str, fields: Sequence[Field]) -> Field:
    first = fields[0]
    total = sum(f.data for f in fields)

    return first.replace(
        name=name,
        data=calculate_water_path(total, first.pressure, first.z_axis),
        pressure=None,
        units="kg/m²",
    )


DERIVED: dict[str, DerivedField] = {
    "iwp": DerivedField(("qi", "qs", "qg"), _water_path, is_2d=True),
    "lwp": DerivedField(("qc", "qr"), _water_path, is_2d=True),
    "twp": DerivedField(("qi", "qs", "qg", "qc", "qr"), _water_path, is_2d=True),
}
