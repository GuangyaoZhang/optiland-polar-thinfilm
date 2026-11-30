"""Per-layer thin-film Jacobian sensitivity analysis and optical-monitoring QWOT recipe exporter."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import torch

from polar_thinfilm.high_na_lens import CoatingSpec
from polar_thinfilm.thinfilm_optimizer import evaluate_stack_tmm_torch


def compute_layer_sensitivities(
    spec: CoatingSpec,
    n_substrate: float,
    wavelengths_nm: Sequence[float],
    aois_deg: Sequence[float],
    aoi_weights: Sequence[float],
) -> dict[str, Any]:
    """Compute exact PyTorch TMM autograd sensitivities dR/dd_k, dD/dd_k, d(delta)/dd_k per layer.

    Quantifies each physical layer's first-order contribution to broadband AOI-weighted
    reflectance (%/nm), diattenuation (1/nm), and retardance (deg/nm), identifying the
    tightest-tolerance layer for optical chamber monitoring.
    """
    if spec.kind != "thin_film" or len(spec.layers_air_to_glass) == 0:
        return {"layers": [], "rss_R_pct_per_nm": 0.0, "rss_ret_deg_per_nm": 0.0}

    layer_names = [x[0] for x in spec.layers_air_to_glass]
    layer_indices = [float(x[1]) for x in spec.layers_air_to_glass]
    d_nm = torch.tensor([float(x[2]) for x in spec.layers_air_to_glass], dtype=torch.float64, requires_grad=True)

    wl_t = torch.tensor(list(wavelengths_nm), dtype=torch.float64)
    aoi_t = torch.tensor(list(aois_deg), dtype=torch.float64)
    w_aoi = torch.tensor(list(aoi_weights), dtype=torch.float64)
    w_aoi = w_aoi / w_aoi.sum()

    out = evaluate_stack_tmm_torch(layer_indices, d_nm, n_substrate, wl_t, aoi_t)
    R_pct = (out["R_avg"].mean(dim=0) * w_aoi).sum() * 100.0
    D_mean = (out["diattenuation"].mean(dim=0) * w_aoi).sum()
    ret_deg = (torch.rad2deg(torch.abs(out["retardance_rad"])).mean(dim=0) * w_aoi).sum()

    (g_R,) = torch.autograd.grad(R_pct, d_nm, retain_graph=True)
    (g_D,) = torch.autograd.grad(D_mean, d_nm, retain_graph=True)
    (g_ret,) = torch.autograd.grad(ret_deg, d_nm, retain_graph=False)

    g_R_np = g_R.detach().cpu().numpy()
    g_D_np = g_D.detach().cpu().numpy()
    g_ret_np = g_ret.detach().cpu().numpy()

    r_sq = g_R_np**2
    ret_sq = g_ret_np**2
    tot_r_sq = float(np.sum(r_sq))
    tot_ret_sq = float(np.sum(ret_sq))

    layers_out = []
    for k in range(len(layer_indices)):
        layers_out.append(
            {
                "layer_index": k + 1,
                "material": layer_names[k],
                "n": layer_indices[k],
                "thickness_nm": float(spec.layers_air_to_glass[k][2]),
                "dR_pct_per_nm": float(g_R_np[k]),
                "dD_per_nm": float(g_D_np[k]),
                "dret_deg_per_nm": float(g_ret_np[k]),
                "R_variance_share_pct": (float(r_sq[k]) / tot_r_sq * 100.0) if tot_r_sq > 1e-18 else 0.0,
                "ret_variance_share_pct": (float(ret_sq[k]) / tot_ret_sq * 100.0) if tot_ret_sq > 1e-18 else 0.0,
            }
        )

    return {
        "layers": layers_out,
        "rss_R_pct_per_nm": math.sqrt(tot_r_sq),
        "rss_ret_deg_per_nm": math.sqrt(tot_ret_sq),
    }


def export_coating_recipe_markdown(
    spec: CoatingSpec,
    design_wl_nm: float = 532.0,
) -> tuple[list[dict[str, Any]], str]:
    """Export an optical-monitoring chamber recipe table with physical thickness & QWOT at design_wl_nm."""
    rows: list[dict[str, Any]] = []
    cum_phys_nm = 0.0
    cum_qwot = 0.0
    for idx, (mat, n_val, d_nm) in enumerate(spec.layers_air_to_glass, start=1):
        qwot = (4.0 * float(n_val) * float(d_nm)) / float(design_wl_nm)
        cum_phys_nm += float(d_nm)
        cum_qwot += qwot
        rows.append(
            {
                "layer": idx,
                "material": mat,
                "n": float(n_val),
                "thickness_nm": float(d_nm),
                "qwot": qwot,
                "cumulative_thickness_nm": cum_phys_nm,
                "cumulative_qwot": cum_qwot,
            }
        )

    lines = [
        f"| Layer (Air → Sub) | Material | Index $n$ | Physical $d$ (nm) | Optical Thickness (QWOT @{design_wl_nm:.0f} nm) |",
        "| :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| L{r['layer']} | {r['material']} | {r['n']:.2f} | {r['thickness_nm']:.2f} | {r['qwot']:.3f} |"
        )
    lines.append(f"| **Total** | — | — | **{cum_phys_nm:.2f}** | **{cum_qwot:.3f}** |")
    return rows, "\n".join(lines)
