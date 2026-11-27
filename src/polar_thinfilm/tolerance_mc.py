"""Monte Carlo Thin-Film Deposition Thickness Tolerance Analysis (TMM + Full As-Built Vectorial PSF)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

from polar_thinfilm.high_na_lens import CoatingSpec
from polar_thinfilm.jones_analysis import analyze_jones_pupil
from polar_thinfilm.thinfilm_optimizer import evaluate_stack_tmm_torch
from polar_thinfilm.vectorial_psf import analyze_vectorial_psf, compute_scalar_reference


def run_tmm_thickness_mc(
    spec: CoatingSpec,
    n_substrate: float,
    wavelengths_nm: Sequence[float],
    aois_deg: Sequence[float],
    aoi_weights: Sequence[float],
    sigma_nm: float,
    n_trials: int = 250,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Monte Carlo layer-thickness perturbations d_i -> d_i + N(0, sigma_nm^2) via Optiland TMM."""
    if spec.kind != "thin_film" or len(spec.layers_air_to_glass) == 0:
        return {}

    rng = np.random.default_rng(seed)
    layer_indices = [x[1] for x in spec.layers_air_to_glass]
    d_nom = np.array([x[2] for x in spec.layers_air_to_glass], dtype=np.float64)
    n_layers = len(d_nom)

    wl_t = torch.tensor(list(wavelengths_nm), dtype=torch.float64)
    aoi_t = torch.tensor(list(aois_deg), dtype=torch.float64)
    w_aoi = torch.tensor(list(aoi_weights), dtype=torch.float64)
    w_aoi = w_aoi / w_aoi.sum()

    r_samples = np.empty(n_trials, dtype=np.float64)
    d_samples = np.empty(n_trials, dtype=np.float64)
    ret_samples = np.empty(n_trials, dtype=np.float64)

    with torch.no_grad():
        for t in range(n_trials):
            d_pert = np.clip(d_nom + rng.normal(0.0, sigma_nm, size=n_layers), 4.0, None)
            out = evaluate_stack_tmm_torch(
                layer_indices,
                torch.from_numpy(d_pert),
                n_substrate,
                wl_t,
                aoi_t,
            )
            r_samples[t] = float((out["R_avg"].mean(dim=0) * w_aoi).sum().item()) * 100.0
            d_samples[t] = float((out["diattenuation"].mean(dim=0) * w_aoi).sum().item())
            ret_samples[t] = float((torch.rad2deg(torch.abs(out["retardance_rad"])).mean(dim=0) * w_aoi).sum().item())

    return {
        "sigma_nm": float(sigma_nm),
        "n_trials": int(n_trials),
        "R_pct_mean": float(np.mean(r_samples)),
        "R_pct_std": float(np.std(r_samples)),
        "R_pct_p95": float(np.percentile(r_samples, 95)),
        "diatt_mean": float(np.mean(d_samples)),
        "diatt_p95": float(np.percentile(d_samples, 95)),
        "ret_deg_mean": float(np.mean(ret_samples)),
        "ret_deg_p95": float(np.percentile(ret_samples, 95)),
        "yield_R_lt_2pct": float(np.mean(r_samples <= 2.0) * 100.0),
        "yield_ret_lt_5deg": float(np.mean(ret_samples <= 5.0) * 100.0),
        "R_pct_samples": r_samples.tolist(),
        "ret_deg_samples": ret_samples.tolist(),
        "diatt_samples": d_samples.tolist(),
    }


def run_asbuilt_vectorial_mc(
    spec: CoatingSpec,
    sigma_nm: float = 3.0,
    n_trials: int = 40,
    design_wl_um: float = 0.532,
    jones_grid: int = 33,
    psf_num_rays: int = 45,
    psf_grid_size: int = 128,
    seed: int = 777,
) -> dict[str, Any]:
    """Attach perturbed multilayer coating batches to the NA=0.75 objective and measure as-built Vectorial PSF."""
    if spec.kind != "thin_film" or len(spec.layers_air_to_glass) == 0:
        return {}

    rng = np.random.default_rng(seed)
    scalar_ref = compute_scalar_reference(design_wl_um, num_rays=psf_num_rays, grid_size=psf_grid_size)

    vstrehl_rcp = np.empty(n_trials, dtype=np.float64)
    eff_strehl_rcp = np.empty(n_trials, dtype=np.float64)
    pupil_ret_rms = np.empty(n_trials, dtype=np.float64)
    pupil_diatt_rms = np.empty(n_trials, dtype=np.float64)
    vortex_leak = np.empty(n_trials, dtype=np.float64)

    for t in range(n_trials):
        pert_layers = [
            (lbl, n_val, float(max(4.0, d_nm + rng.normal(0.0, sigma_nm))))
            for lbl, n_val, d_nm in spec.layers_air_to_glass
        ]
        pert_spec = CoatingSpec(name=f"{spec.name}_mc{t}", kind="thin_film", layers_air_to_glass=pert_layers)
        jp = analyze_jones_pupil(pert_spec, design_wl_um=design_wl_um, grid_size=jones_grid)
        vp = analyze_vectorial_psf(
            pert_spec,
            design_wl_um=design_wl_um,
            num_rays=psf_num_rays,
            grid_size=psf_grid_size,
            scalar_ref=scalar_ref,
        )
        vstrehl_rcp[t] = vp["rcp"]["vectorial_strehl"]
        eff_strehl_rcp[t] = vp["rcp"]["effective_strehl_abs"]
        pupil_ret_rms[t] = jp["summary"]["rms_retardance_deg"]
        pupil_diatt_rms[t] = jp["summary"]["rms_diattenuation"]
        vortex_leak[t] = vp["rcp"]["rcp_to_lcp_vortex_frac"]

    return {
        "sigma_nm": float(sigma_nm),
        "n_trials": int(n_trials),
        "rcp_vstrehl_mean": float(np.mean(vstrehl_rcp)),
        "rcp_vstrehl_p05": float(np.percentile(vstrehl_rcp, 5)),
        "rcp_eff_strehl_mean": float(np.mean(eff_strehl_rcp)),
        "rcp_eff_strehl_p05": float(np.percentile(eff_strehl_rcp, 5)),
        "pupil_ret_rms_mean_deg": float(np.mean(pupil_ret_rms)),
        "pupil_ret_rms_p95_deg": float(np.percentile(pupil_ret_rms, 95)),
        "pupil_diatt_rms_mean": float(np.mean(pupil_diatt_rms)),
        "vortex_leak_mean_pct": float(np.mean(vortex_leak) * 100.0),
        "vortex_leak_p95_pct": float(np.percentile(vortex_leak, 95) * 100.0),
        "yield_eff_strehl_ge_075": float(np.mean(eff_strehl_rcp >= 0.75) * 100.0),
        "rcp_eff_strehl_samples": eff_strehl_rcp.tolist(),
        "rcp_vstrehl_samples": vstrehl_rcp.tolist(),
        "pupil_ret_rms_samples_deg": pupil_ret_rms.tolist(),
    }
