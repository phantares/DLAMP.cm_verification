from collections.abc import Sequence

import numpy as np

from .derived_fields import DERIVED, DerivedField
from .field import Field
from .processing import ProcessingStep, ReadContext
from .selection import Selection


class FieldReader:
    def __init__(self, sources):
        self.sources = dict(sources)

    # ---- public -----------------------------------------------------
    def get(
        self,
        source: str,
        name: str,
        when,
        extent=None,
        processing: Sequence[ProcessingStep] = (),
        selection: Sequence[Selection] = (),
    ) -> Field:
        """
        Read one field.

        processing : steps applied to the data as it is read (in order).
        selection  : selection applied to the data in order.
        """

        if source not in self.sources:
            raise KeyError(f"Unknown source: {source}")

        derived = DERIVED.get(name)
        if derived is not None:
            field = self._read_derived(source, name, derived, when, extent, processing)
        else:
            field = self._read_processed(source, name, when, extent, processing)

        for sel in selection:
            field = sel.apply(field)

        return field

    # ---- reading ----------------------------------------------------
    def _read(self, source, name, when, extent) -> Field:
        return self.sources[source].read(name, when, extent).replace(source=source)

    def _read_processed(self, source, name, when, extent, steps) -> Field:
        field = self._read(source, name, when, extent)
        return self._process(field, steps, source, name, when, extent)

    def _read_derived(
        self, source, name, derived: DerivedField, when, extent, steps
    ) -> Field:
        parts = [self._read(source, v, when, extent) for v in derived.inputs]
        self._check_aligned(parts)

        if derived.process_at == "inputs":
            parts = [
                self._process(p, steps, source, v, when, extent)
                for p, v in zip(parts, derived.inputs)
            ]
            return derived.compute(name, parts)

        if derived.process_at == "result":
            result = derived.compute(name, parts)
            return self._process(result, steps, source, derived.inputs[0], when, extent)

    # ---- processing -------------------------------------------------
    def _process(self, field, steps, source, name, when, extent) -> Field:
        ctx = ReadContext(self.sources[source], source, name, when, extent)

        for step in steps:
            field = step.apply(field, ctx)

        return field

    @staticmethod
    def _check_aligned(fields) -> None:
        first = fields[0]

        for f in fields[1:]:
            if not (
                np.array_equal(f.lat, first.lat) and np.array_equal(f.lon, first.lon)
            ):
                raise ValueError("Misaligned component grids")
