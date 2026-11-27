"""Differentiable Multilayer Thin-Film Optimizer built on Optiland's Abelès TMM (_tmm_coh)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Sequence

import numpy as np
import torch
import optiland.backend as be
from optiland.materials import IdealMaterial
from optiland.thin_film import Layer, ThinFilmStack
from optiland.thin_film.core import _tmm_coh

from polar_thinfilm.high_na_lens import CoatingSpec


@dataclass
class StackDesign:
    """Optimized or analytical multilayer thin-film stack and its optical performance metrics."""

    name: str
    display_label: str
    spec: CoatingSpec
    metrics: dict[str, float]


def evaluate_stack_tmm_torch(
    layer_indices: Sequence[float],
    thicknesses_nm: torch.Tensor,
    n_substrate: float,
    wavelengths_nm: torch.Tensor,
    aois_deg: torch.Tensor,
    n_incident: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Differentiably evaluate s/p complex amplitudes, R, T, diattenuation D, and retardance delta.

    Uses Optiland's native Abelès Transfer Matrix Method (_tmm_coh) under the PyTorch float64
    backend so exact gradients flow through complex matrix products to all layer thicknesses.

    Returns dict with tensors of shape (N_wl, N_aoi):
        Rs, Rp, R_avg, Ts, Tp, T_avg, diattenuation, retardance_rad, t_s, t_p, r_s, r_p
    """
    be.set_backend("torch")
    be.set_precision("float64")
    be.grad_mode.enable()

    air = IdealMaterial(float(n_incident))
    sub = IdealMaterial(float(n_substrate))
    layers = [
        Layer(IdealMaterial(float(n_val)), thicknesses_nm[i] * 1e-3, name=f"L{i}")
        for i, n_val in enumerate(layer_indices)
    ]
    stack = ThinFilmStack(air, sub, layers)

    wl_um = wavelengths_nm.to(dtype=torch.float64).view(-1, 1) * 1e-3
    aoi_rad = torch.deg2rad(aois_deg.to(dtype=torch.float64)).view(1, -1)

    r_s, t_s, R_s, T_s, _ = _tmm_coh(stack, wl_um, aoi_rad, "s")
    r_p, t_p, R_p, T_p, _ = _tmm_coh(stack, wl_um, aoi_rad, "p")

    R_avg = 0.5 * (R_s + R_p)
    T_avg = 0.5 * (T_s + T_p)
    # Transmission diattenuation D = |T_p - T_s| / (T_p + T_s) in [0, 1]
    diatt = torch.abs(T_p - T_s) / torch.clamp(T_p + T_s, min=1e-12)
    # Smooth branch-cut-free s-p transmission phase retardance: arg(t_s * conj(t_p)) in (-pi, pi]
    cross = t_s * torch.conj(t_p)
    retardance_rad = torch.atan2(cross.imag, cross.real)

    return {
        "r_s": r_s,
        "t_s": t_s,
        "r_p": r_p,
        "t_p": t_p,
        "Rs": R_s,
        "Rp": R_p,
        "R_avg": R_avg,
        "Ts": T_s,
        "Tp": T_p,
        "T_avg": T_avg,
        "diattenuation": diatt,
        "retardance_rad": retardance_rad,
    }


def summarize_stack_metrics(
    spec: CoatingSpec,
    n_substrate: float,
    wavelengths_nm: Sequence[float],
    aois_deg: Sequence[float],
    aoi_weights: Sequence[float],
    design_wl_nm: float = 532.0,
) -> dict[str, float]:
    """Compute broadband AOI-weighted & design-wavelength TMM metrics for any CoatingSpec."""
    wl_t = torch.tensor(list(wavelengths_nm), dtype=torch.float64)
    aoi_t = torch.tensor(list(aois_deg), dtype=torch.float64)
    w_aoi = torch.tensor(list(aoi_weights), dtype=torch.float64)
    w_aoi = w_aoi / w_aoi.sum()

    if spec.kind == "ideal":
        return {
            "aoi_weighted_R_pct": 0.0,
            "design_wl_aoi_R_pct": 0.0,
            "normal_532_R_pct": 0.0,
            "aoi_weighted_diattenuation": 0.0,
            "aoi_weighted_retardance_deg": 0.0,
            "design_wl_max_retardance_deg": 0.0,
            "total_thickness_nm": 0.0,
            "n_layers": 0,
        }

    layer_indices = [x[1] for x in spec.layers_air_to_glass]
    d_t = torch.tensor([x[2] for x in spec.layers_air_to_glass], dtype=torch.float64)

    with torch.no_grad():
        out = evaluate_stack_tmm_torch(layer_indices, d_t, n_substrate, wl_t, aoi_t)
        # Weight uniformly over wavelength, by objective AOI density over angle
        R_bb = float((out["R_avg"].mean(dim=0) * w_aoi).sum().item())
        D_bb = float((out["diattenuation"].mean(dim=0) * w_aoi).sum().item())
        ret_deg_bb = float((torch.rad2deg(torch.abs(out["retardance_rad"])).mean(dim=0) * w_aoi).sum().item())

        # Design wavelength (532 nm) slice
        out_532 = evaluate_stack_tmm_torch(
            layer_indices,
            d_t,
            n_substrate,
            torch.tensor([design_wl_nm], dtype=torch.float64),
            aoi_t,
        )
        R_532_aoi = float((out_532["R_avg"][0] * w_aoi).sum().item())
        R_532_norm = float(out_532["R_avg"][0, 0].item())
        max_ret_532 = float(torch.rad2deg(torch.abs(out_532["retardance_rad"][0])).max().item())

    return {
        "aoi_weighted_R_pct": R_bb * 100.0,
        "design_wl_aoi_R_pct": R_532_aoi * 100.0,
        "normal_532_R_pct": R_532_norm * 100.0,
        "aoi_weighted_diattenuation": D_bb,
        "aoi_weighted_retardance_deg": ret_deg_bb,
        "design_wl_max_retardance_deg": max_ret_532,
        "total_thickness_nm": float(sum(x[2] for x in spec.layers_air_to_glass)),
        "n_layers": len(spec.layers_air_to_glass),
    }


def _bounded_thickness(raw_u: torch.Tensor, d_min: float, d_max: float) -> torch.Tensor:
    return d_min + (d_max - d_min) * torch.sigmoid(raw_u)


def optimize_multilayer_stack(
    name: str,
    display_label: str,
    layer_materials: Sequence[tuple[str, float]],
    n_substrate: float,
    wavelengths_nm: Sequence[float],
    aois_deg: Sequence[float],
    aoi_weights: Sequence[float],
    mode: Literal["vcoat_normal", "broadband_ar", "polar_codesign", "polar_robust"],
    design_wl_nm: float = 532.0,
    min_layer_nm: float = 12.0,
    max_layer_nm: float = 220.0,
    n_restarts: int = 6,
    steps_per_restart: int = 260,
    lr: float = 0.12,
    polar_w_r: float = 1.0,
    polar_w_d: float = 1.5,
    polar_w_delta: float = 0.35,
    robust_sigma_nm: float = 3.0,
    robust_mc_samples: int = 10,
    seed: int = 42,
) -> StackDesign:
    """Multi-start differentiable PyTorch TMM optimization of a multilayer dielectric stack."""
    be.set_backend("torch")
    be.set_precision("float64")
    be.grad_mode.enable()

    n_layers = len(layer_materials)
    layer_indices = [m[1] for m in layer_materials]
    layer_names = [m[0] for m in layer_materials]

    if mode == "vcoat_normal":
        wl_opt = torch.tensor([design_wl_nm], dtype=torch.float64)
        w_wl_opt = torch.tensor([1.0], dtype=torch.float64)
        aoi_opt = torch.tensor([0.0], dtype=torch.float64)
        w_aoi_opt = torch.tensor([1.0], dtype=torch.float64)
    else:
        wl_opt = torch.tensor(list(wavelengths_nm), dtype=torch.float64)
        # Uniform broadband weight across [400..720 nm] + 3x primary-laser anchor at design_wl_nm
        w_wl_raw = torch.ones_like(wl_opt)
        w_wl_raw = torch.where(torch.abs(wl_opt - design_wl_nm) <= 15.0, w_wl_raw * 3.0, w_wl_raw)
        w_wl_opt = w_wl_raw / w_wl_raw.sum()
        aoi_opt = torch.tensor(list(aois_deg), dtype=torch.float64)
        w_aoi_opt = torch.tensor(list(aoi_weights), dtype=torch.float64)
        w_aoi_opt = w_aoi_opt / w_aoi_opt.sum()

    def single_eval_loss(d_nm: torch.Tensor) -> torch.Tensor:
        out = evaluate_stack_tmm_torch(layer_indices, d_nm, n_substrate, wl_opt, aoi_opt)
        w2d = w_wl_opt.view(-1, 1) * w_aoi_opt.view(1, -1)
        r_term = (out["R_avg"] * w2d).sum()
        if mode in ("vcoat_normal", "broadband_ar"):
            return r_term
        d_term = ((out["diattenuation"] ** 2) * w2d).sum()
        ret_term = ((out["retardance_rad"] ** 2) * w2d).sum()
        return polar_w_r * r_term + polar_w_d * d_term + polar_w_delta * ret_term

    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed + 101)
    best_loss = float("inf")
    best_d_nm = None

    for restart in range(n_restarts):
        # Diversify initializations across thin AR stacks, multi-cavity BBAR stacks, and random basins
        if restart == 0:
            init_nm = np.array(
                [
                    design_wl_nm / (4.0 * n_val) if i == 0 else (20.0 if n_val > 1.8 else 35.0)
                    for i, n_val in enumerate(layer_indices)
                ],
                dtype=np.float64,
            )
            init_nm = np.clip(init_nm, min_layer_nm + 4.0, max_layer_nm - 5.0)
        elif restart % 2 == 1:
            init_nm = rng.uniform(min_layer_nm + 5.0, min(115.0, max_layer_nm - 10.0), size=n_layers)
        else:
            init_nm = rng.uniform(min_layer_nm + 15.0, min(195.0, max_layer_nm - 8.0), size=n_layers)

        frac = np.clip((init_nm - min_layer_nm) / (max_layer_nm - min_layer_nm), 0.05, 0.95)
        raw_init = np.log(frac / (1.0 - frac))
        u = torch.tensor(raw_init, dtype=torch.float64, requires_grad=True)

        optimizer = torch.optim.Adam([u], lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps_per_restart, eta_min=lr * 0.05)

        for _ in range(steps_per_restart):
            optimizer.zero_grad()
            d_nm = _bounded_thickness(u, min_layer_nm, max_layer_nm)

            if mode == "polar_robust":
                # Reparameterized Monte Carlo over realistic +/- sigma_nm deposition errors
                nom_loss = single_eval_loss(d_nm)
                eps = torch.randn((robust_mc_samples, n_layers), dtype=torch.float64, generator=gen) * robust_sigma_nm
                pert_losses = []
                for k in range(robust_mc_samples):
                    d_pert = torch.clamp(d_nm + eps[k], min=5.0)
                    pert_losses.append(single_eval_loss(d_pert))
                pert_stack = torch.stack(pert_losses)
                # Expected as-built + worst-20% upper tail + nominal balance
                k_tail = max(1, int(math.ceil(0.2 * robust_mc_samples)))
                cvar_tail = torch.topk(pert_stack, k=k_tail).values.mean()
                loss = 0.25 * nom_loss + 0.45 * pert_stack.mean() + 0.30 * cvar_tail
            else:
                loss = single_eval_loss(d_nm)

            loss.backward()
            torch.nn.utils.clip_grad_norm_([u], max_norm=5.0)
            optimizer.step()
            scheduler.step()

        # Deterministic validation score of this restart
        with torch.no_grad():
            d_final = _bounded_thickness(u, min_layer_nm, max_layer_nm)
            if mode == "polar_robust":
                val_gen = torch.Generator().manual_seed(seed + 999)
                eps_val = torch.randn((24, n_layers), dtype=torch.float64, generator=val_gen) * robust_sigma_nm
                vals = [single_eval_loss(torch.clamp(d_final + eps_val[k], min=5.0)) for k in range(24)]
                val_score = float(torch.stack(vals).mean().item())
            else:
                val_score = float(single_eval_loss(d_final).item())

            if val_score < best_loss:
                best_loss = val_score
                best_d_nm = d_final.detach().cpu().numpy().copy()

    assert best_d_nm is not None
    spec = CoatingSpec(
        name=name,
        kind="thin_film",
        layers_air_to_glass=[(layer_names[i], float(layer_indices[i]), float(best_d_nm[i])) for i in range(n_layers)],
    )
    metrics = summarize_stack_metrics(spec, n_substrate, wavelengths_nm, aois_deg, aoi_weights, design_wl_nm)
    return StackDesign(name=name, display_label=display_label, spec=spec, metrics=metrics)


def build_analytical_baselines(
    n_substrate: float,
    wavelengths_nm: Sequence[float],
    aois_deg: Sequence[float],
    aoi_weights: Sequence[float],
    n_mgf2: float = 1.38,
    design_wl_nm: float = 532.0,
) -> dict[str, StackDesign]:
    """Construct analytical baseline coatings: Ideal Richards-Wolf ceiling, Bare Fresnel, and 1L QWOT MgF2."""
    ideal_spec = CoatingSpec(name="ideal_rw_ceiling", kind="ideal", layers_air_to_glass=[])
    fresnel_spec = CoatingSpec(name="bare_fresnel", kind="fresnel", layers_air_to_glass=[])
    d_qwot = design_wl_nm / (4.0 * n_mgf2)
    qwot_spec = CoatingSpec(
        name="qwot_1layer_mgf2",
        kind="thin_film",
        layers_air_to_glass=[("MgF2", n_mgf2, d_qwot)],
    )

    out = {}
    for spec, label in [
        (ideal_spec, "Ideal (No Coating Loss / RW Ceiling)"),
        (fresnel_spec, "Uncoated Bare Fresnel"),
        (qwot_spec, "1-Layer QWOT MgF2"),
    ]:
        metrics = summarize_stack_metrics(spec, n_substrate, wavelengths_nm, aois_deg, aoi_weights, design_wl_nm)
        out[spec.name] = StackDesign(name=spec.name, display_label=label, spec=spec, metrics=metrics)
    return out
