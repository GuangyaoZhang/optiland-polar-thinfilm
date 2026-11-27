"""End-to-end smoke test for thin-film co-design, Jones pupil, VectorialFFTPSF, and Monte Carlo tolerancing."""

from __future__ import annotations

import numpy as np

from polar_thinfilm.high_na_lens import extract_objective_aoi_profile
from polar_thinfilm.jones_analysis import analyze_jones_pupil
from polar_thinfilm.thinfilm_optimizer import optimize_multilayer_stack
from polar_thinfilm.tolerance_mc import run_tmm_thickness_mc
from polar_thinfilm.vectorial_psf import analyze_vectorial_psf


def test_smoke_codesign_and_mc_pipeline():
    aoi_prof = extract_objective_aoi_profile(design_wl_um=0.532, num_rays_ring=8)
    assert aoi_prof["overall_air_equiv_max_deg"] > 50.0
    assert np.isclose(sum(aoi_prof["aoi_weights"]), 1.0, atol=1e-8)

    mats = [("MgF2", 1.38), ("TiO2", 2.35), ("SiO2", 1.46), ("TiO2", 2.35)]
    des = optimize_multilayer_stack(
        name="smoke_polar",
        display_label="Smoke 4L Polar",
        layer_materials=mats,
        n_substrate=aoi_prof["n_substrate"],
        wavelengths_nm=[480.0, 532.0, 600.0],
        aois_deg=aoi_prof["aoi_grid_deg"],
        aoi_weights=aoi_prof["aoi_weights"],
        mode="polar_codesign",
        n_restarts=1,
        steps_per_restart=30,
        seed=7,
    )
    assert des.metrics["aoi_weighted_R_pct"] < 5.0
    jp = analyze_jones_pupil(des.spec, design_wl_um=0.532, grid_size=21)
    assert jp["summary"]["mean_transmittance"] > 0.70

    vp = analyze_vectorial_psf(des.spec, design_wl_um=0.532, num_rays=25, grid_size=64, refocus=True)
    assert 0.65 < vp["rcp"]["vectorial_strehl"] <= 1.0
    assert 0.0 <= vp["rcp"]["rcp_to_lcp_vortex_frac"] < 0.25

    mc = run_tmm_thickness_mc(
        des.spec,
        n_substrate=aoi_prof["n_substrate"],
        wavelengths_nm=[480.0, 532.0, 600.0],
        aois_deg=aoi_prof["aoi_grid_deg"],
        aoi_weights=aoi_prof["aoi_weights"],
        sigma_nm=2.0,
        n_trials=10,
        seed=7,
    )
    assert mc["R_pct_p95"] >= mc["R_pct_mean"]
