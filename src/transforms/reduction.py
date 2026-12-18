"""Vertical reduction operations (3-D/4-D arrays -> lower dimension)."""

import numpy as np
from constants import GRAVITY


def calculate_water_path(q: np.ndarray, p: np.ndarray, z_axis: int) -> np.ndarray:
    """
    Compute column-integrated water path.

    Parameters
    ----------
    q : np.ndarray
        Mixing ratio [kg/kg]. Shape (z, h, w) or (t, z, h, w).
    p : np.ndarray
        Pressure levels [hPa]. Shape (z,).
    z_axis : int
        Index of the vertical axis in `q`.

    Returns
    -------
    np.ndarray
        Water path [kg/m²]. Shape (h, w) or (t, h, w).

    Notes
    -----
    Trapezoidal integration over pressure (Pa) via hydrostatic relation:
        WP = 1/g ∫ q dp
    The sign is handled automatically for either level ordering.
    """
    q = np.asarray(q, dtype=float)
    p = np.asarray(p, dtype=float)

    if not -q.ndim <= z_axis < q.ndim:
        raise ValueError(f"z_axis {z_axis} out of range for {q.ndim}-D q.")
    nz = q.shape[z_axis]
    if p.ndim != 1 or p.shape[0] != nz:
        raise ValueError(f"p must be 1-D with length {nz}, got shape {p.shape}.")

    p_increasing = p[-1] > p[0]  # top -> surface
    p_pa = (p * 100.0).reshape(-1, 1, 1)
    if q.ndim == 4:
        p_pa = p_pa[np.newaxis]

    wp = np.trapezoid(q, x=p_pa, axis=z_axis)
    if not p_increasing:
        wp = -wp
    return wp / GRAVITY  # [Pa·(kg/kg)] / [m/s²]  =  kg/m²


def calculate_column_max(data: np.ndarray, z_axis: int) -> np.ndarray:
    """Maximum over the vertical axis."""
    data = np.asarray(data)

    if not -data.ndim <= z_axis < data.ndim:
        raise ValueError(f"z_axis {z_axis} out of range for {data.ndim}-D data.")

    return np.max(data, axis=z_axis)
