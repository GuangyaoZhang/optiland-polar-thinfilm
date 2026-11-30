"""One-command reproducible benchmark: High-NA Polarization Aberrations & Multilayer Thin-Film Co-Design."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import yaml

from polar_thinfilm.high_na_lens import extract_objective_aoi_profile
from polar_thinfilm.jones_analysis import analyze_jones_pupil
from polar_thinfilm.plotting import (
    plot_jones_pupil_aberrations,
    plot_lens_and_coating_physics,
    plot_tolerance_robustness,
    plot_vectorial_psf_and_strehl,
)
from polar_thinfilm.thinfilm_optimizer import (
    StackDesign,
    build_analytical_baselines,
    optimize_multilayer_stack,
)
from polar_thinfilm.tolerance_mc import run_asbuilt_vectorial_mc, run_tmm_thickness_mc
from polar_thinfilm.vectorial_psf import analyze_vectorial_psf, compute_scalar_reference


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run high-NA polarization aberration & multilayer thin-film co-design benchmark."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to YAML configuration (default: configs/high_na_polar_thinfilm.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for JSON/CSV summaries and figures (default: results/).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed override.",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip figure generation after saving JSON/CSV summaries.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    cfg_path = args.config if args.config is not None else (root / "configs" / "high_na_polar_thinfilm.yaml")
    cfg = yaml.safe_load(cfg_path.read_text())
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    results_dir = args.output_dir if args.output_dir is not None else (root / "results")
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    design_wl_um = float(cfg["lens"]["design_wavelength_um"])
    design_wl_nm = design_wl_um * 1000.0
    coat_c = cfg["coating"]
    opt_c = cfg["optimization"]
    ana_c = cfg["analysis"]
    tol_c = cfg["tolerancing"]
    seed = int(cfg["seed"])

    print("[1/5] Extracting exact air-equivalent ray AOI distribution of NA=0.75 N-LASF44 objective...", flush=True)
    aoi_profile = extract_objective_aoi_profile(
        design_wl_um=design_wl_um,
        num_rays_ring=16,
        aoi_bins_deg=np.array(coat_c["aoi_bins_deg"], dtype=np.float64),
    )
    n_sub = aoi_profile["n_substrate"]
    print(
        f"  -> n_sub(532nm)={n_sub:.4f} | Air-equiv AOI median={aoi_profile['overall_air_equiv_median_deg']:.1f} deg, "
        f"P95={aoi_profile['overall_air_equiv_p95_deg']:.1f} deg, max={aoi_profile['overall_air_equiv_max_deg']:.1f} deg",
        flush=True,
    )

    wls_nm = coat_c["wavelengths_nm"]
    aois_deg = aoi_profile["aoi_grid_deg"]
    aoi_w = aoi_profile["aoi_weights"]

    # Build analytical baselines + 4 differentiably optimized multilayer coating architectures
    print("[2/5] Running multi-start differentiable PyTorch TMM thin-film optimizations...", flush=True)
    designs: dict[str, StackDesign] = build_analytical_baselines(
        n_substrate=n_sub,
        wavelengths_nm=wls_nm,
        aois_deg=aois_deg,
        aoi_weights=aoi_w,
        n_mgf2=coat_c["n_mgf2"],
        design_wl_nm=design_wl_nm,
    )

    n_mgf2 = float(coat_c["n_mgf2"])
    n_sio2 = float(coat_c["n_sio2"])
    n_tio2 = float(coat_c["n_tio2"])

    # Classic 2-layer V-coat: Air | MgF2 | TiO2 | N-LASF44 (optimized at 532 nm, 0 deg)
    designs["vcoat_2layer"] = optimize_multilayer_stack(
        name="vcoat_2layer",
        display_label="2-Layer Normal V-Coat (MgF2/TiO2)",
        layer_materials=[("MgF2", n_mgf2), ("TiO2", n_tio2)],
        n_substrate=n_sub,
        wavelengths_nm=wls_nm,
        aois_deg=aois_deg,
        aoi_weights=aoi_w,
        mode="vcoat_normal",
        design_wl_nm=design_wl_nm,
        min_layer_nm=coat_c["min_layer_nm"],
        max_layer_nm=coat_c["max_layer_nm"],
        n_restarts=opt_c["n_restarts"],
        steps_per_restart=opt_c["steps_per_restart"],
        lr=opt_c["lr"],
        seed=seed,
    )

    # Identical 8-layer alternating dielectric stack for all three 8L regimes (fair comparison!):
    # Air | MgF2 | TiO2 | SiO2 | TiO2 | SiO2 | TiO2 | SiO2 | TiO2 | N-LASF44
    eight_layer_mats = [
        ("MgF2", n_mgf2),
        ("TiO2", n_tio2),
        ("SiO2", n_sio2),
        ("TiO2", n_tio2),
        ("SiO2", n_sio2),
        ("TiO2", n_tio2),
        ("SiO2", n_sio2),
        ("TiO2", n_tio2),
    ]

    for name, label, mode, s_off in [
        ("broadband_ar_8layer", "8-Layer Broadband AR (R-Only)", "broadband_ar", 10),
        ("polar_codesign_8layer", "8-Layer Polarization Co-Design (R+D+δ)", "polar_codesign", 20),
        ("polar_robust_8layer", "8-Layer Robust Polar Co-Design (R+D+δ+MC)", "polar_robust", 30),
    ]:
        t_opt = time.perf_counter()
        designs[name] = optimize_multilayer_stack(
            name=name,
            display_label=label,
            layer_materials=eight_layer_mats,
            n_substrate=n_sub,
            wavelengths_nm=wls_nm,
            aois_deg=aois_deg,
            aoi_weights=aoi_w,
            mode=mode,  # type: ignore[arg-type]
            design_wl_nm=design_wl_nm,
            min_layer_nm=coat_c["min_layer_nm"],
            max_layer_nm=coat_c["max_layer_nm"],
            n_restarts=opt_c["n_restarts"],
            steps_per_restart=opt_c["steps_per_restart"],
            lr=opt_c["lr"],
            polar_w_r=opt_c["polar_w_r"],
            polar_w_d=opt_c["polar_w_d"],
            polar_w_delta=opt_c["polar_w_delta"],
            robust_sigma_nm=opt_c["robust_sigma_nm"],
            robust_mc_samples=opt_c["robust_mc_samples"],
            seed=seed + s_off,
        )
        m = designs[name].metrics
        print(
            f"  -> {name:22s} ({time.perf_counter()-t_opt:.1f}s) | R_bb={m['aoi_weighted_R_pct']:.2f}% | "
            f"D_bb={m['aoi_weighted_diattenuation']:.4f} | Ret_bb={m['aoi_weighted_retardance_deg']:.2f} deg | "
            f"MaxRet532={m['design_wl_max_retardance_deg']:.1f} deg",
            flush=True,
        )

    # Evaluate Chipman Jones Pupil + Full 3D Vectorial Diffraction PSF for all 7 regimes
    print("[3/5] Computing exit-pupil Jones aberration maps and 3D VectorialFFTPSF across all 7 designs...", flush=True)
    scalar_ref = compute_scalar_reference(design_wl_um, num_rays=ana_c["psf_num_rays"], grid_size=ana_c["psf_grid_size"])
    print(f"  -> Scalar Reference Strehl (unaberrated geometry): {scalar_ref['scalar_strehl']:.5f}", flush=True)

    jones_results = {}
    psf_results = {}
    order = [
        "ideal_rw_ceiling",
        "bare_fresnel",
        "qwot_1layer_mgf2",
        "vcoat_2layer",
        "broadband_ar_8layer",
        "polar_codesign_8layer",
        "polar_robust_8layer",
    ]
    for k in order:
        jones_results[k] = analyze_jones_pupil(designs[k].spec, design_wl_um=design_wl_um, grid_size=ana_c["jones_grid_size"])
        psf_results[k] = analyze_vectorial_psf(
            designs[k].spec,
            design_wl_um=design_wl_um,
            num_rays=ana_c["psf_num_rays"],
            grid_size=ana_c["psf_grid_size"],
            scalar_ref=scalar_ref,
        )
        js = jones_results[k]["summary"]
        pr = psf_results[k]["rcp"]
        px = psf_results[k]["x_linear"]
        print(
            f"  -> {k:22s} | T={js['mean_transmittance']*100:5.1f}% | RMS_D={js['rms_diattenuation']:.3f} | "
            f"RMS_δ={js['rms_retardance_deg']:5.1f}° | RCP_VStrehl={pr['vectorial_strehl']:.4f} | "
            f"EffStrehl={pr['effective_strehl_abs']:.4f} | VortexLeak={pr['rcp_to_lcp_vortex_frac']*100:5.2f}% | "
            f"XPolLeak={px['cross_pol_ey_frac']*100:4.2f}%",
            flush=True,
        )

    # Monte Carlo Thickness Tolerance Analysis (TMM sweeps + Full As-Built NA=0.75 Vectorial MC)
    print("[4/5] Running thin-film deposition thickness Monte Carlo (TMM sweeps & full 8-surface as-built Vectorial PSF)...", flush=True)
    mc_keys = ["qwot_1layer_mgf2", "vcoat_2layer", "broadband_ar_8layer", "polar_codesign_8layer", "polar_robust_8layer"]
    tmm_mc_all: dict[str, dict[str, dict]] = {}
    asbuilt_vec_mc_all: dict[str, dict] = {}
    for k in mc_keys:
        tmm_mc_all[k] = {}
        for sig in tol_c["sigma_levels_nm"]:
            tmm_mc_all[k][f"{float(sig):g}"] = run_tmm_thickness_mc(
                designs[k].spec,
                n_substrate=n_sub,
                wavelengths_nm=wls_nm,
                aois_deg=aois_deg,
                aoi_weights=aoi_w,
                sigma_nm=float(sig),
                n_trials=int(tol_c["mc_trials"]),
                seed=seed + 500,
            )
        asbuilt_vec_mc_all[k] = run_asbuilt_vectorial_mc(
            designs[k].spec,
            sigma_nm=float(tol_c["vectorial_sigma_nm"]),
            n_trials=int(tol_c["vectorial_mc_trials"]),
            design_wl_um=design_wl_um,
            seed=seed + 900,
        )
        av = asbuilt_vec_mc_all[k]
        print(
            f"  -> MC(σ={tol_c['vectorial_sigma_nm']}nm) {k:22s} | AsBuilt EffStrehl mean={av['rcp_eff_strehl_mean']:.4f}, "
            f"P05={av['rcp_eff_strehl_p05']:.4f} | Yield(≥0.75)={av['yield_eff_strehl_ge_075']:5.1f}% | "
            f"P95 Pupil δ={av['pupil_ret_rms_p95_deg']:.1f}°",
            flush=True,
        )

    # Save structured JSON & comparison CSV tables
    summary_rows = []
    designs_json = {}
    for k in order:
        d = designs[k]
        js = jones_results[k]["summary"]
        px = psf_results[k]["x_linear"]
        pr = psf_results[k]["rcp"]
        row = {
            "design": k,
            "label": d.display_label,
            "n_layers": d.metrics["n_layers"],
            "total_thickness_nm": d.metrics["total_thickness_nm"],
            "single_iface_aoi_R_pct": d.metrics["aoi_weighted_R_pct"],
            "single_iface_532_aoi_R_pct": d.metrics["design_wl_aoi_R_pct"],
            "single_iface_aoi_diatt": d.metrics["aoi_weighted_diattenuation"],
            "single_iface_aoi_ret_deg": d.metrics["aoi_weighted_retardance_deg"],
            "pupil_mean_T_pct": js["mean_transmittance"] * 100.0,
            "pupil_rms_diatt": js["rms_diattenuation"],
            "pupil_max_diatt": js["max_diattenuation"],
            "pupil_rms_ret_deg": js["rms_retardance_deg"],
            "pupil_max_ret_deg": js["max_retardance_deg"],
            "pauli_aberration_rel_rms": js["pauli_aberration_rel_rms"],
            "xpol_vstrehl": px["vectorial_strehl"],
            "xpol_eff_strehl": px["effective_strehl_abs"],
            "xpol_cross_ey_pct": px["cross_pol_ey_frac"] * 100.0,
            "xpol_long_ez_pct": px["longitudinal_ez_frac"] * 100.0,
            "rcp_vstrehl": pr["vectorial_strehl"],
            "rcp_vstrehl_unfocused": pr["unfocused_vectorial_strehl"],
            "best_focus_shift_um": pr["best_focus_shift_um"],
            "rcp_eff_strehl": pr["effective_strehl_abs"],
            "rcp_vortex_leak_pct": pr["rcp_to_lcp_vortex_frac"] * 100.0,
        }
        if k in asbuilt_vec_mc_all:
            av = asbuilt_vec_mc_all[k]
            row["mc3nm_eff_strehl_mean"] = av["rcp_eff_strehl_mean"]
            row["mc3nm_eff_strehl_p05"] = av["rcp_eff_strehl_p05"]
            row["mc3nm_yield_eff_ge_075_pct"] = av["yield_eff_strehl_ge_075"]
            row["mc3nm_p95_pupil_ret_deg"] = av["pupil_ret_rms_p95_deg"]
        summary_rows.append(row)

        designs_json[k] = {
            "display_label": d.display_label,
            "kind": d.spec.kind,
            "layers_air_to_glass": [
                {"material": m, "n": n_v, "thickness_nm": th} for m, n_v, th in d.spec.layers_air_to_glass
            ],
            "tmm_metrics": d.metrics,
            "jones_pupil_summary": js,
            "vectorial_psf_summary": {
                "x_linear": {key: val for key, val in px.items() if not isinstance(val, np.ndarray)},
                "rcp": {key: val for key, val in pr.items() if not isinstance(val, np.ndarray)},
            },
            "tmm_mc": {
                s_key: {mk: mv for mk, mv in mval.items() if not mk.endswith("_samples")}
                for s_key, mval in tmm_mc_all.get(k, {}).items()
            },
            "asbuilt_vectorial_mc": {
                mk: mv for mk, mv in asbuilt_vec_mc_all.get(k, {}).items() if not mk.endswith("_samples")
            },
        }

    pd.DataFrame(summary_rows).to_csv(results_dir / "coating_comparison_table.csv", index=False)
    full_json = {
        "config": cfg,
        "scalar_reference": scalar_ref,
        "objective_aoi_summary": {k: v for k, v in aoi_profile.items() if k != "pooled_air_equiv_aoi_deg"},
        "designs": designs_json,
    }
    (results_dir / "polar_thinfilm_summary.json").write_text(json.dumps(full_json, indent=2))

    # Generate all 4 publication-grade figures
    if not args.skip_plots:
        print("[5/5] Generating all 4 publication figures...", flush=True)
        plot_lens_and_coating_physics(
            designs,
            aoi_profile,
            n_substrate=n_sub,
            design_wl_nm=design_wl_nm,
            out_path=fig_dir / "fig1_lens_and_coating_physics.png",
        )
        plot_jones_pupil_aberrations(jones_results, fig_dir / "fig2_jones_pupil_aberrations.png")
        plot_vectorial_psf_and_strehl(psf_results, fig_dir / "fig3_vectorial_psf_and_strehl.png")
        plot_tolerance_robustness(tmm_mc_all, asbuilt_vec_mc_all, fig_dir / "fig4_tolerance_robustness.png")

    print(f"[Done] High-NA Polar Thin-Film Co-Design completed in {(time.perf_counter() - t0) / 60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
