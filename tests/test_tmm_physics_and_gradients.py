"""Physical conservation, Brewster angle, reverse-stack reciprocity, and TMM autograd vs FD tests."""

from __future__ import annotations

import math

import numpy as np
import torch

from polar_thinfilm.thinfilm_optimizer import evaluate_stack_tmm_torch


def test_tmm_energy_conservation_and_brewster_angle():
    """Verify R + T = 1 to machine precision for lossless stacks and exact R_p = 0 at Brewster's angle."""
    n_sub = 1.8083
    wls = torch.tensor([460.0, 532.0, 620.0], dtype=torch.float64)
    aois = torch.linspace(0.0, 60.0, 13, dtype=torch.float64)

    # 4-layer lossless dielectric stack
    out = evaluate_stack_tmm_torch(
        layer_indices=[1.38, 2.35, 1.46, 2.35],
        thicknesses_nm=torch.tensor([95.0, 55.0, 82.0, 48.0], dtype=torch.float64),
        n_substrate=n_sub,
        wavelengths_nm=wls,
        aois_deg=aois,
    )
    assert torch.allclose(out["Rs"] + out["Ts"], torch.ones_like(out["Rs"]), atol=1e-12)
    assert torch.allclose(out["Rp"] + out["Tp"], torch.ones_like(out["Rp"]), atol=1e-12)
    assert torch.all(out["Rs"] >= 0.0) and torch.all(out["Rp"] >= 0.0)
    assert torch.all(out["diattenuation"] >= 0.0) and torch.all(out["diattenuation"] <= 1.0)

    # Bare interface Brewster angle: theta_B = arctan(n_sub / 1.0)
    theta_b_deg = math.degrees(math.atan(n_sub))
    out_bare = evaluate_stack_tmm_torch(
        layer_indices=[],
        thicknesses_nm=torch.tensor([], dtype=torch.float64),
        n_substrate=n_sub,
        wavelengths_nm=torch.tensor([532.0], dtype=torch.float64),
        aois_deg=torch.tensor([theta_b_deg], dtype=torch.float64),
    )
    assert float(out_bare["Rp"].item()) < 1e-14
    assert float(out_bare["Rs"].item()) > 0.25
    assert abs(float(out_bare["retardance_rad"].item())) < 1e-12


def test_tmm_helmholtz_reverse_stack_reciprocity():
    """Verify Air->Glass stack at theta_air matches reversed Glass->Air stack at Snell-matched theta_glass."""
    n_sub = 1.8083
    indices = [1.38, 2.35, 1.46, 2.35]
    d_nm = torch.tensor([92.0, 48.0, 76.0, 54.0], dtype=torch.float64)
    wls = torch.tensor([480.0, 532.0, 610.0], dtype=torch.float64)
    aoi_air_deg = torch.tensor([0.0, 15.0, 35.0, 55.0], dtype=torch.float64)
    aoi_glass_deg = torch.rad2deg(torch.arcsin(torch.sin(torch.deg2rad(aoi_air_deg)) / n_sub))

    fwd = evaluate_stack_tmm_torch(indices, d_nm, n_substrate=n_sub, wavelengths_nm=wls, aois_deg=aoi_air_deg, n_incident=1.0)
    rev = evaluate_stack_tmm_torch(
        list(reversed(indices)),
        torch.flip(d_nm, dims=(0,)),
        n_substrate=1.0,
        wavelengths_nm=wls,
        aois_deg=aoi_glass_deg,
        n_incident=n_sub,
    )

    assert torch.allclose(fwd["Rs"], rev["Rs"], atol=1e-11)
    assert torch.allclose(fwd["Rp"], rev["Rp"], atol=1e-11)
    assert torch.allclose(fwd["diattenuation"], rev["diattenuation"], atol=1e-11)
    assert torch.allclose(torch.abs(fwd["retardance_rad"]), torch.abs(rev["retardance_rad"]), atol=1e-11)


def test_tmm_pytorch_autograd_matches_central_finite_differences():
    """Verify exact complex TMM autograd w.r.t. layer thicknesses for reflectance, diattenuation, and retardance."""
    indices = [1.38, 2.35, 1.46, 2.35, 1.46, 2.35]
    d_nm = torch.tensor([88.0, 42.0, 74.0, 51.0, 63.0, 39.0], dtype=torch.float64, requires_grad=True)
    wls = torch.tensor([480.0, 532.0, 600.0], dtype=torch.float64)
    aois = torch.tensor([0.0, 20.0, 40.0, 55.0], dtype=torch.float64)

    def eval_merit(d: torch.Tensor) -> torch.Tensor:
        out = evaluate_stack_tmm_torch(indices, d, n_substrate=1.8083, wavelengths_nm=wls, aois_deg=aois)
        return out["R_avg"].mean() + 1.5 * (out["diattenuation"] ** 2).mean() + 0.5 * (out["retardance_rad"] ** 2).mean()

    loss = eval_merit(d_nm)
    g_auto = torch.autograd.grad(loss, d_nm)[0].detach().numpy()
    assert np.all(np.isfinite(g_auto)) and np.linalg.norm(g_auto) > 1e-5

    eps = 1e-4
    g_fd = np.zeros_like(g_auto)
    with torch.no_grad():
        for i in range(len(indices)):
            dp = d_nm.detach().clone()
            dm = d_nm.detach().clone()
            dp[i] += eps
            dm[i] -= eps
            g_fd[i] = (float(eval_merit(dp).item()) - float(eval_merit(dm).item())) / (2.0 * eps)

    assert np.allclose(g_auto, g_fd, rtol=1e-5, atol=1e-8), f"autograd={g_auto}, fd={g_fd}"
