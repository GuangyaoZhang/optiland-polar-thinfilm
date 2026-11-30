"""Unit tests for per-layer TMM Jacobian sensitivity ranking and QWOT chamber recipe export."""

from __future__ import annotations

import math

import numpy as np
import torch

from polar_thinfilm.high_na_lens import CoatingSpec
from polar_thinfilm.sensitivity import compute_layer_sensitivities, export_coating_recipe_markdown
from polar_thinfilm.thinfilm_optimizer import evaluate_stack_tmm_torch


def test_qwot_recipe_export_exact_quarter_wave():
    d_qwot = 532.0 / (4.0 * 1.38)
    spec = CoatingSpec(name="qwot", kind="thin_film", layers_air_to_glass=[("MgF2", 1.38, d_qwot)])
    rows, md = export_coating_recipe_markdown(spec, design_wl_nm=532.0)
    assert len(rows) == 1
    assert math.isclose(rows[0]["qwot"], 1.0, rel_tol=1e-12)
    assert "| Layer (Air → Sub) |" in md and "MgF2" in md


def test_per_layer_sensitivities_match_central_finite_differences():
    spec = CoatingSpec(
        name="test4l",
        kind="thin_film",
        layers_air_to_glass=[
            ("MgF2", 1.38, 92.0),
            ("TiO2", 2.35, 38.0),
            ("SiO2", 1.46, 54.0),
            ("TiO2", 2.35, 29.0),
        ],
    )
    n_sub = 1.8099
    wls = [460.0, 532.0, 620.0]
    aois = [0.0, 20.0, 40.0, 55.0]
    w_aoi = [0.15, 0.35, 0.30, 0.20]

    sens = compute_layer_sensitivities(spec, n_sub, wls, aois, w_aoi)
    layers = sens["layers"]
    assert len(layers) == 4
    assert np.isclose(sum(l["R_variance_share_pct"] for l in layers), 100.0, atol=1e-6)
    assert np.isclose(sum(l["ret_variance_share_pct"] for l in layers), 100.0, atol=1e-6)

    # Central finite-difference verification on layer 2 (TiO2)
    eps = 1e-4
    indices = [x[1] for x in spec.layers_air_to_glass]
    d_base = [x[2] for x in spec.layers_air_to_glass]
    wl_t = torch.tensor(wls, dtype=torch.float64)
    aoi_t = torch.tensor(aois, dtype=torch.float64)
    w_t = torch.tensor(w_aoi, dtype=torch.float64)

    def eval_r_ret(d_list):
        with torch.no_grad():
            out = evaluate_stack_tmm_torch(indices, torch.tensor(d_list, dtype=torch.float64), n_sub, wl_t, aoi_t)
            r_p = float((out["R_avg"].mean(dim=0) * w_t).sum().item()) * 100.0
            ret_d = float((torch.rad2deg(torch.abs(out["retardance_rad"])).mean(dim=0) * w_t).sum().item())
        return r_p, ret_d

    dp = list(d_base); dp[1] += eps
    dm = list(d_base); dm[1] -= eps
    rp, retp = eval_r_ret(dp)
    rm, retm = eval_r_ret(dm)
    fd_r = (rp - rm) / (2.0 * eps)
    fd_ret = (retp - retm) / (2.0 * eps)

    assert np.isclose(layers[1]["dR_pct_per_nm"], fd_r, rtol=1e-4, atol=1e-6)
    assert np.isclose(layers[1]["dret_deg_per_nm"], fd_ret, rtol=1e-4, atol=1e-6)
