from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np


@dataclass(slots=True)
class Field:
    name: str
    data: np.ndarray
    lon: np.ndarray  # 1D (W,), 2D (H,W), or scalar (point)
    lat: np.ndarray  # 1D (H,), 2D (H,W), or scalar (point)
    pressure: np.ndarray | None = (
        None  # None | scalar (single level) | array (has Z axis)
    )
    time: np.ndarray | None = None
    units: str = ""
    source: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.data = np.asarray(self.data)
        self.lat = np.asarray(self.lat)
        self.lon = np.asarray(self.lon)
        if self.pressure is not None:
            self.pressure = np.asarray(self.pressure)

        # --- time axis ---
        if self.time is not None:
            self.time = np.asarray(self.time)

            if self.time.ndim == 0:  # single time: data has no T axis
                space = self.data.shape
            elif self.time.ndim == 1:
                if self.data.ndim < 1 or self.data.shape[0] != self.time.shape[0]:
                    raise ValueError("time must have shape (T,) matching data.shape[0]")
                space = self.data.shape[1:]
            else:
                raise ValueError("time must be a scalar or 1-D")

        else:
            space = self.data.shape

        # --- horizontal: grid or point ---
        if self.lat.ndim == 0 and self.lon.ndim == 0:
            vdims = space  # point: no H, W axes

        else:
            if len(space) < 2:
                raise ValueError("grid data needs trailing (H, W) axes")
            H, W = space[-2:]
            vdims = space[:-2]

            if self.lat.ndim == 1 and self.lon.ndim == 1:
                if self.lat.shape != (H,) or self.lon.shape != (W,):
                    raise ValueError(
                        f"1D lat/lon must have shapes ({H},) and ({W},), "
                        f"got {self.lat.shape} and {self.lon.shape}"
                    )
            elif self.lat.ndim == 2 and self.lon.ndim == 2:
                if self.lat.shape != (H, W) or self.lon.shape != (H, W):
                    raise ValueError(
                        f"2D lat/lon must both have shape ({H}, {W}), "
                        f"got {self.lat.shape} and {self.lon.shape}"
                    )
            else:
                raise ValueError("lat and lon must both be scalar, 1D or 2D")

        # --- vertical ---
        if len(vdims) > 1:
            raise ValueError(f"unexpected extra axes in data shape {self.data.shape}")

        if self.pressure is not None:
            if self.pressure.ndim == 0:
                if self.has_z:
                    raise ValueError("scalar pressure but data still has a Z axis")

            else:
                if not self.has_z:
                    raise ValueError("array pressure requires a Z axis in data")

                allowed = [vdims, space]  # (Z,) or (Z,H,W)
                if self.has_t:
                    allowed.append(self.data.shape)  # (T,Z,...)

                if self.pressure.shape not in allowed:
                    raise ValueError(f"pressure shape must be one of {allowed}")

    @property
    def has_t(self) -> bool:
        return self.time is not None and self.time.ndim == 1

    @property
    def is_grid(self) -> bool:
        return self.lat.ndim > 0

    @property
    def has_z(self) -> bool:
        return self.data.ndim - int(self.has_t) - (2 if self.is_grid else 0) == 1

    @property
    def z_axis(self) -> int:
        if not self.has_z:
            raise ValueError(f"Field {self.name!r} has no vertical axis")
        return -3 if self.is_grid else -1

    def replace(self, **kwargs):
        return replace(self, **kwargs)
