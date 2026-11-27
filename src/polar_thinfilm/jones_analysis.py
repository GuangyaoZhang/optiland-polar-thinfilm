"""Chipman Jones Pupil Polarization Aberration Analysis (SVD Polar Decomposition + Pauli Expansion)."""

from __future__ import annotations

from typing import Any

import numpy as np
import optiland.backend as be
from optiland.analysis.jones_pupil import JonesPupil

from polar_thinfilm.high_na_lens import CoatingSpec, attach_coating_to_optic, build_high_na_objective


def decompose_jones_matrices(J: np.ndarray) -> dict[str, np.ndarray]:
    """Exact Chipman SVD polar decomposition of an array of 2x2 Jones matrices (..., 2, 2).

    Decomposes J = U @ diag(s1, s2) @ V^H into:
      - Unpolarized intensity transmittance: T = (s1^2 + s2^2) / 2
      - Diattenuation: D = (s1^2 - s2^2) / (s1^2 + s2^2) in [0, 1]
      - Unitary retarder U_R = U @ V^H -> basis- & phase-invariant retardance:
            delta = 2 * arccos(clip(|Tr(U_R)| / 2, 0, 1)) in [0, pi]
      - Pauli expansion coefficients c_k = 0.5 * Tr(J @ sigma_k), k in {0, 1, 2, 3}.
    """
    J_arr = np.asarray(J, dtype=np.complex128)
    orig_shape = J_arr.shape[:-2]
    J_flat = J_arr.reshape(-1, 2, 2)
    N = J_flat.shape[0]

    U, S, Vh = np.linalg.svd(J_flat)
    s1 = S[:, 0]
    s2 = S[:, 1]
    s1_sq = s1 * s1
    s2_sq = s2 * s2

    trans = 0.5 * (s1_sq + s2_sq)
    diatt = (s1_sq - s2_sq) / np.maximum(s1_sq + s2_sq, 1e-15)

    # Unitary retarder component U_R = U @ V^H
    U_R = np.matmul(U, Vh)
    tr_ur = U_R[:, 0, 0] + U_R[:, 1, 1]
    cos_half_delta = np.clip(0.5 * np.abs(tr_ur), 0.0, 1.0)
    ret_rad = 2.0 * np.arccos(cos_half_delta)

    # Chipman Pauli expansion J = c0*I + c1*sigma_z + c2*sigma_x + c3*sigma_y
    c0 = 0.5 * (J_flat[:, 0, 0] + J_flat[:, 1, 1])
    c1 = 0.5 * (J_flat[:, 0, 0] - J_flat[:, 1, 1])
    c2 = 0.5 * (J_flat[:, 0, 1] + J_flat[:, 1, 0])
    c3 = 0.5j * (J_flat[:, 0, 1] - J_flat[:, 1, 0])

    return {
        "transmittance": trans.reshape(orig_shape),
        "diattenuation": diatt.reshape(orig_shape),
        "retardance_rad": ret_rad.reshape(orig_shape),
        "retardance_deg": np.degrees(ret_rad).reshape(orig_shape),
        "c0": c0.reshape(orig_shape),
        "c1": c1.reshape(orig_shape),
        "c2": c2.reshape(orig_shape),
        "c3": c3.reshape(orig_shape),
    }


def _trace_raw_jones_pupil(
    spec: CoatingSpec,
    design_wl_um: float,
    grid_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    be.set_backend("numpy")
    lens = build_high_na_objective(design_wl_um)
    attach_coating_to_optic(lens, spec, design_wl_um)
    with np.errstate(divide="ignore", invalid="ignore"):
        jp = JonesPupil(lens, field=(0.0, 0.0), wavelengths=[design_wl_um], grid_size=grid_size)
    data = jp.data[0]
    px = np.asarray(data["Px"], dtype=np.float64).reshape(grid_size, grid_size)
    py = np.asarray(data["Py"], dtype=np.float64).reshape(grid_size, grid_size)
    J_grid = np.asarray(data["J"], dtype=np.complex128).reshape(grid_size, grid_size, 2, 2)
    mask = (px * px + py * py) <= 1.0 + 1e-12
    return px, py, mask, J_grid


def analyze_jones_pupil(
    spec: CoatingSpec,
    design_wl_um: float = 0.532,
    grid_size: int = 49,
) -> dict[str, Any]:
    """Compute Chipman parallel-transported exit-pupil Jones matrices & polarization aberrations.

    Optiland's raw JonesPupil projects the 3D exit field onto a polar dipole basis (u, v),
    introducing a pure-geometry SO(2) basis rotation Q_geom(Px, Py) even for an ideal uncoated
    system at high NA. Left-multiplying by Q_geom^H = J_ideal^H (Chipman parallel transport)
    removes this geometric projection artifact exactly, isolating pure optical coating
    transmittance T, diattenuation D, retardance delta, and Pauli polarization aberrations.
    """
    px, py, mask, J_raw = _trace_raw_jones_pupil(spec, design_wl_um, grid_size)

    # Parallel-transport reference Q_geom = J_ideal (pure geometric basis rotation, unitary on valid pupil)
    ideal_spec = CoatingSpec(name="_pt_ref", kind="ideal", layers_air_to_glass=[])
    _, _, _, Q_geom = _trace_raw_jones_pupil(ideal_spec, design_wl_um, grid_size)

    J_pt = np.full_like(J_raw, np.nan + 0j)
    Q_valid = Q_geom[mask]
    J_pt_valid = np.matmul(np.conj(np.swapaxes(Q_valid, -1, -2)), J_raw[mask])
    J_pt[mask] = J_pt_valid

    # Evaluate SVD polar decomposition strictly on parallel-transported valid pupil matrices
    dec = decompose_jones_matrices(J_pt_valid)

    T_map = np.full((grid_size, grid_size), np.nan, dtype=np.float64)
    D_map = np.full((grid_size, grid_size), np.nan, dtype=np.float64)
    R_deg_map = np.full((grid_size, grid_size), np.nan, dtype=np.float64)
    T_map[mask] = dec["transmittance"]
    D_map[mask] = dec["diattenuation"]
    R_deg_map[mask] = dec["retardance_deg"]

    # Relative Pauli polarization aberration strength (RMS |c_k| / RMS |c_0|)
    c0_rms = float(np.sqrt(np.mean(np.abs(dec["c0"]) ** 2))) + 1e-15
    pauli_rel_rms = float(
        np.sqrt(np.mean(np.abs(dec["c1"]) ** 2 + np.abs(dec["c2"]) ** 2 + np.abs(dec["c3"]) ** 2)) / c0_rms
    )

    summary = {
        "mean_transmittance": float(np.mean(dec["transmittance"])),
        "min_transmittance": float(np.min(dec["transmittance"])),
        "mean_diattenuation": float(np.mean(dec["diattenuation"])),
        "max_diattenuation": float(np.max(dec["diattenuation"])),
        "rms_diattenuation": float(np.sqrt(np.mean(dec["diattenuation"] ** 2))),
        "mean_retardance_deg": float(np.mean(dec["retardance_deg"])),
        "max_retardance_deg": float(np.max(dec["retardance_deg"])),
        "rms_retardance_deg": float(np.sqrt(np.mean(dec["retardance_deg"] ** 2))),
        "pauli_aberration_rel_rms": pauli_rel_rms,
    }
    return {
        "summary": summary,
        "Px": px,
        "Py": py,
        "mask": mask,
        "J": J_pt,
        "J_raw": J_raw,
        "T_map": T_map,
        "D_map": D_map,
        "retardance_deg_map": R_deg_map,
    }
