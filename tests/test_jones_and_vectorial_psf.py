"""Chipman Jones SVD polar decomposition and high-NA NA=0.75 VectorialFFTPSF physical tests."""

from __future__ import annotations

import math

import numpy as np

from polar_thinfilm.high_na_lens import CoatingSpec, build_high_na_objective
from polar_thinfilm.jones_analysis import analyze_jones_pupil, decompose_jones_matrices
from polar_thinfilm.vectorial_psf import analyze_vectorial_psf, compute_scalar_reference


def test_chipman_svd_polar_decomposition_exact_identities():
    """Verify exact Transmittance, Diattenuation, and basis-invariant Retardance on analytical Jones matrices."""
    # 1. Pure linear retarder rotated by arbitrary angle theta with retardance delta = 60 deg
    delta = math.radians(60.0)
    theta = math.radians(37.0)
    c, s = math.cos(theta), math.sin(theta)
    R_rot = np.array([[c, -s], [s, c]], dtype=np.complex128)
    J_ret = R_rot @ np.diag([np.exp(0.5j * delta), np.exp(-0.5j * delta)]) @ R_rot.T
    dec_r = decompose_jones_matrices(J_ret[None, :, :])
    assert np.isclose(dec_r["transmittance"][0], 1.0, atol=1e-12)
    assert np.isclose(dec_r["diattenuation"][0], 0.0, atol=1e-12)
    assert np.isclose(dec_r["retardance_deg"][0], 60.0, atol=1e-10)

    # 2. Pure diattenuator with amplitude transmittances t1 = 0.9, t2 = 0.6 -> D = (0.81 - 0.36)/(0.81 + 0.36)
    J_diatt = R_rot @ np.diag([0.9, 0.6]) @ R_rot.T
    dec_d = decompose_jones_matrices(J_diatt[None, :, :])
    expected_T = 0.5 * (0.9**2 + 0.6**2)
    expected_D = (0.9**2 - 0.6**2) / (0.9**2 + 0.6**2)
    assert np.isclose(dec_d["transmittance"][0], expected_T, atol=1e-12)
    assert np.isclose(dec_d["diattenuation"][0], expected_D, atol=1e-12)
    assert np.isclose(dec_d["retardance_deg"][0], 0.0, atol=1e-10)


def test_high_na_objective_scalar_limit_and_coating_physics():
    """Verify NA=0.75 objective hits Scalar Strehl > 0.99 and coatings behave physically in Jones & Vectorial PSF."""
    lens = build_high_na_objective(0.532)
    assert abs(float(lens.paraxial.f2()) - 10.0) < 0.02
    assert abs(0.5 / float(lens.paraxial.FNO()) - 0.75) < 0.01

    scalar_ref = compute_scalar_reference(0.532, num_rays=45, grid_size=128)
    assert scalar_ref["scalar_strehl"] > 0.99

    ideal = CoatingSpec(name="ideal", kind="ideal", layers_air_to_glass=[])
    fresnel = CoatingSpec(name="fresnel", kind="fresnel", layers_air_to_glass=[])
    qwot = CoatingSpec(name="qwot", kind="thin_film", layers_air_to_glass=[("MgF2", 1.38, 532.0 / (4 * 1.38))])

    jp_ideal = analyze_jones_pupil(ideal, design_wl_um=0.532, grid_size=25)["summary"]
    jp_fres = analyze_jones_pupil(fresnel, design_wl_um=0.532, grid_size=25)["summary"]
    jp_qwot = analyze_jones_pupil(qwot, design_wl_um=0.532, grid_size=25)["summary"]

    # Ideal coating: lossless, zero diattenuation, zero retardance (within arccos(1-eps) float64 precision)
    assert abs(jp_ideal["mean_transmittance"] - 1.0) < 1e-6
    assert jp_ideal["max_diattenuation"] < 1e-6
    assert jp_ideal["max_retardance_deg"] < 1e-4

    # Bare Fresnel: severe reflection loss across 8 high-index surfaces + high diattenuation + zero dielectric retardance
    assert 0.40 < jp_fres["mean_transmittance"] < 0.65
    assert jp_fres["max_diattenuation"] > 0.30
    assert jp_fres["max_retardance_deg"] < 1e-4

    # 1-layer QWOT MgF2: dramatic throughput boost and lower diattenuation than bare Fresnel
    assert jp_qwot["mean_transmittance"] > jp_fres["mean_transmittance"] + 0.25
    assert jp_qwot["rms_diattenuation"] < jp_fres["rms_diattenuation"]

    # Vectorial PSF absolute effective Strehl must strongly favor QWOT MgF2 over bare Fresnel
    vp_fres = analyze_vectorial_psf(fresnel, design_wl_um=0.532, num_rays=45, grid_size=128, scalar_ref=scalar_ref)
    vp_qwot = analyze_vectorial_psf(qwot, design_wl_um=0.532, num_rays=45, grid_size=128, scalar_ref=scalar_ref)
    assert vp_qwot["rcp"]["effective_strehl_abs"] > vp_fres["rcp"]["effective_strehl_abs"] + 0.25
