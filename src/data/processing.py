from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np

from .field import Field


@dataclass(frozen=True)
class ReadContext:
    adapter: Any
    source: str
    name: str  # variable name (used to look up its mask)
    when: Any
    extent: Any


class ProcessingStep(Protocol):
    def apply(self, field: Field, ctx: ReadContext) -> Field: ...


@dataclass(frozen=True)
class MinValue:
    """Set values below `value` to 0."""

    value: float

    def apply(self, field: Field, ctx: ReadContext) -> Field:
        return field.replace(data=np.where(field.data < self.value, 0, field.data))


@dataclass(frozen=True)
class Mask:
    """Set points where mask <= cutoff to 0."""

    mode: Literal["auto", "required"] = "auto"
    cutoff: float = 0.5

    def __post_init__(self):
        if self.mode not in ("auto", "required"):
            raise ValueError("mode must be 'auto' or 'required'")

    def apply(self, field: Field, ctx: ReadContext) -> Field:
        mask = ctx.adapter.read_mask(ctx.name, ctx.when, ctx.extent)

        if mask is None:
            if self.mode == "required":
                raise KeyError(f"Mask required for {ctx.source}:{ctx.name}")
            return field

        if mask.shape != field.data.shape:
            raise ValueError(
                f"Mask shape {mask.shape} != data shape {field.data.shape}"
            )

        return field.replace(data=np.where(mask <= self.cutoff, 0, field.data))
