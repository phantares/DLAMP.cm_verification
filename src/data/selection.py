from dataclasses import dataclass
from typing import Protocol

import numpy as np
from transforms.reduction import calculate_column_max

from .field import Field


class Selection(Protocol):
    def apply(self, field: Field) -> Field: ...


# ---- vertical ---------------------------------------------------------
def _require_vertical(field: Field) -> None:
    if not field.has_z:
        raise ValueError("Field has no vertical dimension to select from")


@dataclass(frozen=True)
class AtLevel:
    """Take one pressure level. (z,h,w)->(h,w), (t,z,h,w)->(t,h,w)."""

    hpa: float

    def apply(self, field: Field) -> Field:
        _require_vertical(field)

        if field.pressure.ndim != 1:
            raise ValueError("AtLevel requires a 1-D pressure coordinate")

        hits = np.flatnonzero(np.isclose(field.pressure, self.hpa, rtol=0, atol=1e-5))
        if len(hits) != 1:
            raise KeyError(f"Pressure level {self.hpa} hPa not present")

        return field.replace(
            data=np.take(field.data, hits[0], axis=field.z_axis),
            pressure=field.pressure[hits[0]],
        )


@dataclass(frozen=True)
class ColumnMax:
    """Maximum over the whole column. (z,h,w)->(h,w), (t,z,h,w)->(t,h,w)."""

    def apply(self, field: Field) -> Field:
        _require_vertical(field)

        return field.replace(
            data=calculate_column_max(field.data, field.z_axis), pressure=None
        )


# ---- horizontal -------------------------------------------------------
@dataclass(frozen=True)
class AtPoint:
    """
    Take the grid point nearest to (lat, lon).

    The last two axes of the data must be (h, w), so the result drops them:
    (h,w)->scalar, (z,h,w)->(z,), (t,z,h,w)->(t,z).

    max_distance_deg : raise if the nearest grid point is farther than this
                       (guards against points outside the domain). None = no check.
    """

    lat: float
    lon: float
    max_distance_deg: float | None = 0.5

    def apply(self, field: Field) -> Field:
        i, j, dist = self._nearest(field)

        if self.max_distance_deg is not None and dist > self.max_distance_deg:
            raise ValueError(
                f"Point ({self.lat}, {self.lon}) is {dist:.3f} deg from the nearest grid point (limit {self.max_distance_deg})"
            )

        p = field.pressure
        if p is not None and p.ndim >= 2:  # (Z,H,W) or (T,Z,H,W) -> take the point
            p = p[..., i, j]
        lat = field.lat[i] if field.lat.ndim == 1 else field.lat[i, j]
        lon = field.lon[j] if field.lon.ndim == 1 else field.lon[i, j]

        return field.replace(data=field.data[..., i, j], lat=lat, lon=lon, pressure=p)

    def _nearest(self, field: Field) -> tuple[int, int, float]:
        lat, lon = np.asarray(field.lat), np.asarray(field.lon)

        if lat.ndim == 1 and lon.ndim == 1:
            # regular grid: each axis can be searched independently
            i = int(np.argmin(np.abs(lat - self.lat)))
            j = int(np.argmin(np.abs(lon - self.lon)))
            dist = float(np.hypot(lat[i] - self.lat, lon[j] - self.lon))
            return i, j, dist

        if lat.shape == lon.shape and lat.ndim == 2:
            # curvilinear grid: search over all points (lon difference scaled by cos(lat))
            dlat = lat - self.lat
            dlon = (lon - self.lon) * np.cos(np.deg2rad(self.lat))
            d2 = dlat**2 + dlon**2
            i, j = np.unravel_index(np.argmin(d2), d2.shape)
            return int(i), int(j), float(np.sqrt(d2[i, j]))

        raise ValueError("lat/lon must be both 1-D or both 2-D of the same shape")
