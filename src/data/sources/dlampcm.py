import warnings
from datetime import UTC, datetime
from pathlib import Path

import h5py
import numpy as np

from ..field import Field


def _utc(t):
    if not isinstance(t, datetime):
        t = datetime.fromisoformat(str(t))

    if t.tzinfo is None:
        raise ValueError("Time must include a timezone (e.g. +00:00)")

    return t.astimezone(UTC)


def _bounds(lat, lon, extent):
    if extent is None:
        return slice(None), slice(None)

    left, right, bottom, top = map(float, extent)
    if left > right or bottom > top:
        raise ValueError("Extent must be [left,right,bottom,top]")
    present = (
        np.isfinite(lat)
        & np.isfinite(lon)
        & (lon >= left)
        & (lon <= right)
        & (lat >= bottom)
        & (lat <= top)
    )

    if not np.any(present):
        raise ValueError("No grid points in extent")

    ii, jj = np.where(present)

    return slice(ii.min(), ii.max() + 1), slice(jj.min(), jj.max() + 1)


class DLAMPCMSource:
    def __init__(self, path, group="prediction"):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(self.path)

        if group not in ("prediction", "target"):
            raise ValueError("group must be prediction or target")
        self.group = group

    def read(self, name, when, extent=None):
        return self._read(name, when, extent)

    def read_mask(self, name, when, extent=None):
        with h5py.File(self.path, "r") as h:
            if f"{name}_mask" not in h[self.h5_group]:
                return None
        return self._read(name, when, extent, mask=True).data

    @property
    def h5_group(self):
        return {"prediction": "predictions", "target": "targets"}[self.group]

    def _indices(self, all_times, when=None):
        if when is None:
            return list(range(len(all_times)))
        single = not isinstance(when, (list, tuple, np.ndarray))
        requested = [when] if single else list(when)

        lookup = {t: i for i, t in enumerate(all_times)}
        idx, missing = [], []
        for w in requested:
            r = _utc(w)
            if r in lookup:
                idx.append(lookup[r])
            else:
                missing.append(r)

        if not idx:
            raise KeyError(
                f"None of the requested times found in file. "
                f"Requested: {[m.isoformat() for m in missing]}"
            )
        if missing:
            warnings.warn(
                f"{len(missing)} requested times not found and skipped: "
                f"{[m.isoformat() for m in missing]}",
                stacklevel=4,
            )

        return idx

    def _read(self, name, when, extent=None, mask=False):
        with h5py.File(self.path, "r") as h:
            all_times = [
                _utc(x.decode("utf-8") if isinstance(x, bytes) else x)
                for x in h["time"][:]
            ]
            idx = self._indices(all_times, when)
            sel_times = [all_times[i] for i in idx]
            lat = h["latitude"][:]
            lon = h["longitude"][:]
            s_y, s_x = _bounds(lat, lon, extent)
            pressure = h["pressure"][:]
            if pressure.ndim == 3:
                pressure = pressure[:, s_y, s_x]

            key = f"{name}_mask" if mask else name
            group = h[self.h5_group]
            if key not in group:
                raise KeyError(f"{key!r} not found in {self.h5_group} of {self.path}")
            ds = group[key]

            order = np.argsort(idx)
            sorted_idx = [idx[i] for i in order]
            if len(set(sorted_idx)) != len(sorted_idx):
                uniq, inv = np.unique(sorted_idx, return_inverse=True)
                arr = ds[list(uniq), :, s_y, s_x][inv]
            else:
                arr = ds[sorted_idx, :, s_y, s_x]
            arr = arr[np.argsort(order)]

        meta = {"path": str(self.path)}
        time_arr = np.array(
            [t.replace(tzinfo=None) for t in sel_times], dtype="datetime64[s]"
        )

        is_multi_time = when is None or isinstance(when, (list, tuple, np.ndarray))
        if not is_multi_time:
            arr = arr[0]
            time_arr = time_arr[0]

        return Field(
            name=key,
            data=arr,
            lon=lon[s_y, s_x],
            lat=lat[s_y, s_x],
            pressure=pressure,
            time=time_arr,
            source=self.group,
            metadata=meta,
        )
