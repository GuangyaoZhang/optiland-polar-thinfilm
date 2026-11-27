"""Publication-grade figure suite for High-NA Polarization Aberrations & Thin-Film Co-Design."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from polar_thinfilm.high_na_lens import build_high_na_objective
from polar_thinfilm.thinfilm_optimizer import StackDesign, evaluate_stack_tmm_torch

DESIGN_COLORS = {
    "ideal_rw_ceiling": "#222222",
    "bare_fresnel": "#d62728",
    "qwot_1layer_mgf2": "#ff7f0e",
    "vcoat_2layer": "#9467bd",
    "broadband_ar_8layer": "#1f77b4",
    "polar_codesign_8layer": "#2ca02c",
    "polar_robust_8layer": "#17becf",
}

SHORT_LABELS = {
    "ideal_rw_ceiling": "Ideal RW Ceiling",
    "bare_fresnel": "Bare Fresnel",
    "qwot_1layer_mgf2": "1L QWOT MgF₂",
    "vcoat_2layer": "2L Normal V-Coat",
    "broadband_ar_8layer": "8L Broadband AR\n(R-Only)",
    "polar_codesign_8layer": "8L Polar Co-Design\n(R + D + δ)",
    "polar_robust_8layer": "8L Robust Polar\n(R + D + δ + MC)",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 10.6,
            "axes.labelsize": 9.8,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.dpi": 220,
            "savefig.bbox": "tight",
        }
    )


def plot_lens_and_coating_physics(
    designs: dict[str, StackDesign],
    aoi_profile: dict[str, Any],
    n_substrate: float,
    design_wl_nm: float,
    out_path: Path,
) -> None:
    """Fig 1: NA=0.75 objective layout + AOI histogram + R(lambda) & oblique retardance delta(AOI)."""
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.2))

    # Panel A: High-NA 0.75 N-LASF44 Objective 2D ray layout
    ax0 = axes[0, 0]
    lens = build_high_na_objective(design_wl_nm * 1e-3)
    lens.surfaces.store_data = True
    lens.trace(Hx=0.0, Hy=0.0, wavelength=design_wl_nm * 1e-3, num_rays=9, distribution="line_y")
    zs = np.asarray(lens.surfaces.z)[1:]
    ys = np.asarray(lens.surfaces.y)[1:]

    # Draw the 4 glass elements cleanly from traced edge heights
    for el_start in (1, 3, 5, 7):
        s_front = lens.surfaces[el_start]
        s_back = lens.surfaces[el_start + 1]
        y_max = max(float(np.max(np.abs(ys[el_start - 1]))), float(np.max(np.abs(ys[el_start])))) * 1.04
        y_arr = np.linspace(-y_max, y_max, 80)
        z_f = float(s_front.geometry.cs.z) + np.asarray(s_front.geometry.sag(x=np.zeros_like(y_arr), y=y_arr))
        z_b = float(s_back.geometry.cs.z) + np.asarray(s_back.geometry.sag(x=np.zeros_like(y_arr), y=y_arr))
        ax0.fill(
            np.concatenate([z_f, z_b[::-1]]),
            np.concatenate([y_arr, y_arr[::-1]]),
            color="#a6cee3",
            alpha=0.45,
            label="N-LASF44 (n=1.808)" if el_start == 1 else None,
        )
        ax0.plot(z_f, y_arr, color="#111111", lw=1.35)
        ax0.plot(z_b, y_arr, color="#111111", lw=1.35)

    for r_i in range(ys.shape[1]):
        ax0.plot(zs[:, r_i], ys[:, r_i], color="#2ca02c", lw=0.95, alpha=0.8)
    z_img = float(lens.surfaces[9].geometry.cs.z)
    ax0.plot([z_img, z_img], [-4.5, 4.5], color="#000000", lw=2.4, label="Image Plane (NA=0.75)")
    ax0.set_title("A. High-NA 0.75 Diffraction-Limited Objective\n(4 N-LASF44 Elements, Scalar Strehl = 0.994)", fontweight="bold")
    ax0.set_xlabel("Axial z (mm)")
    ax0.set_ylabel("Height y (mm)")
    ax0.legend(loc="lower left", fontsize=8.2, framealpha=0.92)

    # Panel B: Empirical Air-Equivalent AOI Histogram across all 8 refractive interfaces
    ax1 = axes[0, 1]
    pooled = np.asarray(aoi_profile["pooled_air_equiv_aoi_deg"])
    ax1.hist(pooled, bins=24, density=True, color="#4e79a7", alpha=0.65, edgecolor="white", label="All 8 Interfaces (Air-Equiv. AOI)")
    aoi_grid = np.asarray(aoi_profile["aoi_grid_deg"])
    aoi_w = np.asarray(aoi_profile["aoi_weights"])
    # Scale discrete optimization weights to match histogram density scale
    bin_step = aoi_grid[1] - aoi_grid[0]
    ax1.plot(aoi_grid, aoi_w / bin_step, "-o", color="#d62728", lw=2.0, ms=4.5, label="Optimization Weight Density")
    theta_b = np.degrees(np.arctan(n_substrate))
    ax1.axvline(theta_b, color="#111111", ls="--", lw=1.4, label=f"Brewster Angle ({theta_b:.1f}°)")
    ax1.set_title("B. Ray Angle-of-Incidence Distribution Across Objective\n(Air-Side Equivalent via TMM Reciprocity)", fontweight="bold")
    ax1.set_xlabel("Air-Equivalent Angle of Incidence (deg)")
    ax1.set_ylabel("Probability Density (deg⁻¹)")
    ax1.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    # Panel C: Spectral Reflectance R(lambda) weighted by objective AOI distribution
    ax2 = axes[1, 0]
    wls_fine = torch.linspace(400.0, 720.0, 161, dtype=torch.float64)
    aoi_t = torch.tensor(aoi_profile["aoi_grid_deg"], dtype=torch.float64)
    w_t = torch.tensor(aoi_profile["aoi_weights"], dtype=torch.float64)
    w_t = w_t / w_t.sum()

    plot_keys = [
        "bare_fresnel",
        "qwot_1layer_mgf2",
        "vcoat_2layer",
        "broadband_ar_8layer",
        "polar_codesign_8layer",
        "polar_robust_8layer",
    ]
    with torch.no_grad():
        for key in plot_keys:
            spec = designs[key].spec
            l_idx = [x[1] for x in spec.layers_air_to_glass]
            d_t = torch.tensor([x[2] for x in spec.layers_air_to_glass], dtype=torch.float64)
            out = evaluate_stack_tmm_torch(l_idx, d_t, n_substrate, wls_fine, aoi_t)
            r_curve = (out["R_avg"] * w_t.view(1, -1)).sum(dim=1).numpy() * 100.0
            ax2.plot(
                wls_fine.numpy(),
                r_curve,
                lw=2.1,
                color=DESIGN_COLORS[key],
                label=SHORT_LABELS[key].replace("\n", " "),
            )
    ax2.axvline(design_wl_nm, color="#555555", ls=":", lw=1.2, label=f"Design λ={design_wl_nm:.0f} nm")
    ax2.set_title("C. AOI-Weighted Single-Interface Spectral Reflectance", fontweight="bold")
    ax2.set_xlabel("Wavelength (nm)")
    ax2.set_ylabel("AOI-Weighted Reflectance R (%)")
    ax2.set_ylim(0.0, 11.5)
    ax2.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

    # Panel D: Single-Interface Oblique Transmission Retardance |delta_sp(AOI)| at 532 nm
    ax3 = axes[1, 1]
    aois_fine = torch.linspace(0.0, 62.0, 125, dtype=torch.float64)
    wl_532 = torch.tensor([design_wl_nm], dtype=torch.float64)
    with torch.no_grad():
        for key in plot_keys:
            spec = designs[key].spec
            l_idx = [x[1] for x in spec.layers_air_to_glass]
            d_t = torch.tensor([x[2] for x in spec.layers_air_to_glass], dtype=torch.float64)
            out = evaluate_stack_tmm_torch(l_idx, d_t, n_substrate, wl_532, aois_fine)
            ret_curve = torch.rad2deg(torch.abs(out["retardance_rad"][0])).numpy()
            ax3.plot(
                aois_fine.numpy(),
                ret_curve,
                lw=2.2,
                color=DESIGN_COLORS[key],
                ls="--" if key == "bare_fresnel" else "-",
                label=SHORT_LABELS[key].replace("\n", " "),
            )
    ax3.set_title(f"D. Single-Interface Transmission Retardance |δ_sp(θ)| at {design_wl_nm:.0f} nm\n(Why R-Only Broadband AR Corrupts High-NA Polarization)", fontweight="bold")
    ax3.set_xlabel("Air-Side Angle of Incidence θ (deg)")
    ax3.set_ylabel("s–p Transmission Retardance |δ_sp| (deg)")
    ax3.legend(loc="upper left", fontsize=7.6, framealpha=0.92)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_jones_pupil_aberrations(
    jones_results: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    """Fig 2: Exit-pupil 2D Chipman maps (Transmittance, Diattenuation, Retardance) across 5 coatings."""
    _style()
    cols = [
        "bare_fresnel",
        "qwot_1layer_mgf2",
        "vcoat_2layer",
        "broadband_ar_8layer",
        "polar_codesign_8layer",
    ]
    n_c = len(cols)

    fig = plt.figure(figsize=(16.0, 9.2))
    gs = fig.add_gridspec(3, n_c + 1, width_ratios=[1] * n_c + [0.06], hspace=0.28, wspace=0.14)

    # Determine clean shared color scales across all 5 designs
    d_max = max(float(np.nanmax(jones_results[k]["D_map"])) for k in cols)
    r_max = max(float(np.nanmax(jones_results[k]["retardance_deg_map"])) for k in cols)
    r_max = max(r_max, 5.0)

    row_specs = [
        ("Transmittance T(Px, Py)", "T_map", "viridis", 0.35, 1.0, "T"),
        ("Diattenuation D(Px, Py)", "D_map", "magma", 0.0, min(max(d_max * 1.02, 0.05), 0.65), "D"),
        ("Retardance δ(Px, Py) [deg]", "retardance_deg_map", "plasma", 0.0, r_max * 1.02, "δ (deg)"),
    ]

    for row, (row_title, field_key, cmap, vmin, vmax, cbar_lbl) in enumerate(row_specs):
        last_im = None
        for col, k in enumerate(cols):
            ax = fig.add_subplot(gs[row, col])
            jr = jones_results[k]
            arr = jr[field_key]
            last_im = ax.imshow(arr, origin="lower", extent=[-1, 1, -1, 1], cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_aspect("equal")
            ax.set_xticks([-1, 0, 1])
            ax.set_yticks([-1, 0, 1])
            if row < 2:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("Px")
            if col > 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(f"{row_title}\nPy", fontweight="bold", fontsize=8.8)

            s = jr["summary"]
            if row == 0:
                ax.set_title(
                    f"{SHORT_LABELS[k]}\nmean T = {s['mean_transmittance'] * 100:.1f}%",
                    fontweight="bold",
                    fontsize=9.2,
                )
            elif row == 1:
                ax.set_title(f"RMS D = {s['rms_diattenuation']:.3f} (max {s['max_diattenuation']:.2f})", fontsize=8.4)
            else:
                ax.set_title(f"RMS δ = {s['rms_retardance_deg']:.1f}° (max {s['max_retardance_deg']:.1f}°)", fontsize=8.4)

        cax = fig.add_subplot(gs[row, n_c])
        cb = fig.colorbar(last_im, cax=cax)
        cb.set_label(cbar_lbl, fontsize=9.0)

    fig.suptitle(
        "Exit-Pupil Chipman Polarization Aberration Maps Across Multilayer Coating Architectures (NA = 0.75, λ = 532 nm)",
        fontsize=12.4,
        fontweight="bold",
        y=0.98,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_vectorial_psf_and_strehl(
    psf_results: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    """Fig 3: RCP -> LCP Vortex Leakage maps + Vectorial PSF profiles + Strehl & Throughput summary."""
    _style()
    fig = plt.figure(figsize=(16.0, 9.0))
    gs_top = fig.add_gridspec(1, 5, left=0.05, right=0.98, top=0.90, bottom=0.55, wspace=0.18)
    gs_bot = fig.add_gridspec(1, 2, left=0.06, right=0.98, top=0.45, bottom=0.09, wspace=0.28)

    show_vortex = [
        "bare_fresnel",
        "qwot_1layer_mgf2",
        "vcoat_2layer",
        "broadband_ar_8layer",
        "polar_codesign_8layer",
    ]

    # Top row: Log-scale RCP -> LCP cross-polarized optical vortex halo |E_L|^2 (charge l=2 doughnut!)
    for idx, k in enumerate(show_vortex):
        ax = fig.add_subplot(gs_top[0, idx])
        il_map = psf_results[k]["rcp"]["I_L_crop"]
        vis = np.log10(np.maximum(il_map, 1e-7))
        im = ax.imshow(vis, origin="lower", cmap="inferno", vmin=-6.5, vmax=-1.5)
        ax.set_xticks([])
        ax.set_yticks([])
        leak_pct = psf_results[k]["rcp"]["rcp_to_lcp_vortex_frac"] * 100.0
        v_s = psf_results[k]["rcp"]["vectorial_strehl"]
        ax.set_title(
            f"{SHORT_LABELS[k]}\nRCP→LCP Leak: {leak_pct:.2f}% | S_vec={v_s:.3f}",
            fontweight="bold",
            fontsize=8.7,
        )
        if idx == 0:
            ax.set_ylabel("log₁₀(|E_L|² / I_ideal)\nOrthogonal Vortex Halo", fontweight="bold", fontsize=8.8)

    # Bottom Left: Grouped Bar Chart of RCP Vectorial Strehl vs Effective Throughput-Weighted Strehl
    ax_bar = fig.add_subplot(gs_bot[0, 0])
    order = [
        "ideal_rw_ceiling",
        "bare_fresnel",
        "qwot_1layer_mgf2",
        "vcoat_2layer",
        "broadband_ar_8layer",
        "polar_codesign_8layer",
        "polar_robust_8layer",
    ]
    bx = np.arange(len(order))
    w = 0.37
    v_strehls = [psf_results[k]["rcp"]["vectorial_strehl"] for k in order]
    e_strehls = [psf_results[k]["rcp"]["effective_strehl_abs"] for k in order]
    ax_bar.bar(bx - w / 2, v_strehls, width=w, color="#1f77b4", alpha=0.9, label="RCP Vectorial Strehl (Best Focus)")
    ax_bar.bar(bx + w / 2, e_strehls, width=w, color="#2ca02c", alpha=0.9, label="Effective Absolute Strehl (Throughput × Fidelity)")
    for xi, vs, es in zip(bx, v_strehls, e_strehls, strict=True):
        ax_bar.text(xi - w / 2, vs + 0.015, f"{vs:.3f}", ha="center", va="bottom", fontsize=7.2, rotation=0)
        ax_bar.text(xi + w / 2, es + 0.015, f"{es:.3f}", ha="center", va="bottom", fontsize=7.2, rotation=0)
    ax_bar.set_xticks(bx)
    ax_bar.set_xticklabels(
        ["Ideal RW\nCeiling", "Bare\nFresnel", "1L QWOT\nMgF₂", "2L\nV-Coat", "8L BB-AR\n(R-Only)", "8L Polar\nCo-Design", "8L Robust\nPolar"],
        fontsize=8.0,
    )
    ax_bar.set_ylim(0.0, 1.06)
    ax_bar.set_ylabel("Strehl Ratio (Relative to Ideal Scalar Peak)")
    ax_bar.set_title("Vectorial Strehl vs. Absolute Throughput-Weighted Strehl (RCP Input)", fontweight="bold")
    ax_bar.legend(loc="lower right", fontsize=8.0, framealpha=0.92)

    # Bottom Right: Focal-Plane Cross-Section of |E_tot(x, 0)|^2 (Linear scale showing peak irradiance loss!)
    ax_prof = fig.add_subplot(gs_bot[0, 1])
    for k in ["ideal_rw_ceiling", "bare_fresnel", "vcoat_2layer", "broadband_ar_8layer", "polar_codesign_8layer"]:
        crop = psf_results[k]["rcp"]["Itot_crop"]
        mid = crop.shape[0] // 2
        x_pix = np.arange(-mid, crop.shape[1] - mid)
        ax_prof.plot(
            x_pix,
            crop[mid, :],
            lw=2.2,
            ls="--" if k == "ideal_rw_ceiling" else "-",
            color=DESIGN_COLORS[k],
            label=f"{SHORT_LABELS[k].replace(chr(10), ' ')} (Peak={crop[mid, mid]:.3f})",
        )
    ax_prof.set_xlim(-14, 14)
    ax_prof.set_xlabel("Focal-Plane Coordinate x (FFT Pixels)")
    ax_prof.set_ylabel("Normalized Irradiance I(x, 0) / I_scalar_ideal")
    ax_prof.set_title("Vectorial Focal-Spot Irradiance Profile (NA = 0.75, RCP)", fontweight="bold")
    ax_prof.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    fig.suptitle(
        "Vectorial Diffraction PSF, Orthogonal Vortex Depolarization (RCP→LCP), and Strehl Ratio Across Coating Designs",
        fontsize=12.4,
        fontweight="bold",
        y=0.97,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_tolerance_robustness(
    tmm_mc_results: dict[str, dict[str, Any]],
    asbuilt_vec_mc: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    """Fig 4: Thin-film deposition thickness Monte Carlo (sigma = 1, 2, 4 nm) & As-Built Vectorial Strehl."""
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))
    compare_keys = ["qwot_1layer_mgf2", "vcoat_2layer", "broadband_ar_8layer", "polar_codesign_8layer", "polar_robust_8layer"]

    # Panel 1: P95 AOI-Weighted Reflectance vs Deposition Tolerance sigma_d (1, 2, 4 nm)
    ax0 = axes[0]
    sigmas = sorted([float(s) for s in tmm_mc_results[compare_keys[0]].keys()])
    for k in compare_keys:
        p95_r = [tmm_mc_results[k][f"{s:g}"]["R_pct_p95"] for s in sigmas]
        ax0.plot(sigmas, p95_r, "-o", lw=2.2, ms=6, color=DESIGN_COLORS[k], label=SHORT_LABELS[k].replace("\n", " "))
    ax0.set_xticks(sigmas)
    ax0.set_xlabel("Per-Layer Thickness Tolerance σ_d (nm)")
    ax0.set_ylabel("P95 AOI-Weighted Reflectance (%)")
    ax0.set_title("A. Broadband Reflectance Robustness\n(N = 250 MC Deposition Trials)", fontweight="bold")
    y0_max = max(tmm_mc_results[k][f"{sigmas[-1]:g}"]["R_pct_p95"] for k in compare_keys)
    ax0.set_ylim(0.0, y0_max * 1.38)
    ax0.legend(loc="upper left", fontsize=7.5, framealpha=0.92)

    # Panel 2: P95 Single-Interface Retardance vs Deposition Tolerance sigma_d
    ax1 = axes[1]
    for k in compare_keys:
        p95_ret = [tmm_mc_results[k][f"{s:g}"]["ret_deg_p95"] for s in sigmas]
        ax1.plot(sigmas, p95_ret, "-s", lw=2.2, ms=6, color=DESIGN_COLORS[k], label=SHORT_LABELS[k].replace("\n", " "))
    ax1.set_xticks(sigmas)
    ax1.set_xlabel("Per-Layer Thickness Tolerance σ_d (nm)")
    ax1.set_ylabel("P95 AOI-Weighted Retardance (deg)")
    ax1.set_title("B. Polarization Retardance Robustness\n(N = 250 MC Deposition Trials)", fontweight="bold")
    y1_max = max(tmm_mc_results[k][f"{sigmas[-1]:g}"]["ret_deg_p95"] for k in compare_keys)
    ax1.set_ylim(0.0, y1_max * 1.42)
    ax1.legend(loc="upper left", fontsize=7.5, framealpha=0.92)

    # Panel 3: End-to-End As-Built System Effective RCP Strehl Distribution (sigma_d = 3 nm, 8 interfaces)
    ax2 = axes[2]
    vec_keys = ["qwot_1layer_mgf2", "vcoat_2layer", "broadband_ar_8layer", "polar_codesign_8layer", "polar_robust_8layer"]
    samples = [asbuilt_vec_mc[k]["rcp_eff_strehl_samples"] for k in vec_keys]
    bp = ax2.boxplot(samples, patch_artist=True, widths=0.52, showfliers=True)
    for patch, k in zip(bp["boxes"], vec_keys, strict=True):
        patch.set_facecolor(DESIGN_COLORS[k])
        patch.set_alpha(0.75)
    for med in bp["medians"]:
        med.set_color("#111111")
        med.set_linewidth(1.8)
    ax2.set_xticklabels(["1L\nQWOT", "2L\nV-Coat", "8L BB-AR\n(R-Only)", "8L Polar\nCo-Design", "8L Robust\nPolar"], fontsize=8.2)
    ax2.set_ylabel("As-Built Effective RCP Strehl Ratio")
    ax2.set_title("C. As-Built NA=0.75 Objective Yield\n(8 Perturbed Surfaces, σ_d = 3 nm)", fontweight="bold")
    ax2.axhline(0.75, color="#555555", ls="--", lw=1.2, label="Spec Floor (S_eff ≥ 0.75)")
    ax2.legend(loc="lower right", fontsize=7.8, framealpha=0.92)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
