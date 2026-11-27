"""High-NA Vectorial Diffraction PSF Analysis using Optiland's VectorialFFTPSF."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import optiland.backend as be
from optiland.psf.fft import ScalarFFTPSF
from optiland.psf.vectorial_fft import VectorialFFTPSF
from optiland.rays import PolarizationState

from polar_thinfilm.high_na_lens import CoatingSpec, attach_coating_to_optic, build_high_na_objective


def _fft_field_components(pupils: list[np.ndarray], grid_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute centered focal-plane complex electric fields (Ex, Ey, Ez) from 3 exit-pupil arrays."""
    assert len(pupils) == 3, f"Expected 3 Cartesian pupil components [Ex, Ey, Ez], got {len(pupils)}"
    fields = []
    for p in pupils:
        p_np = np.asarray(p, dtype=np.complex128)
        n_rays = p_np.shape[0]
        pad_l = (grid_size - n_rays) // 2
        pad_r = grid_size - n_rays - pad_l
        padded = np.pad(p_np, ((pad_l, pad_r), (pad_l, pad_r)), mode="constant")
        efield = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(padded)))
        fields.append(efield)
    return fields[0], fields[1], fields[2]


def compute_scalar_reference(
    design_wl_um: float = 0.532,
    num_rays: int = 65,
    grid_size: int = 256,
) -> dict[str, float]:
    """Compute ideal scalar diffraction-limited peak irradiance and scalar Strehl of the objective."""
    be.set_backend("numpy")
    lens = build_high_na_objective(design_wl_um)
    spsf = ScalarFFTPSF(lens, field=(0.0, 0.0), wavelength=design_wl_um, num_rays=num_rays, grid_size=grid_size)
    # Ideal unaberrated uniform unit-amplitude pupil peak intensity (sum of valid pupil pixels)^2
    p_amp = np.abs(np.asarray(spsf.pupils[0]))
    n_valid = float(np.sum(p_amp > 0.0))
    return {
        "scalar_strehl": float(spsf.strehl_ratio()),
        "ideal_uniform_peak_irradiance": float(n_valid * n_valid),
        "n_valid_pupil_pixels": n_valid,
        "num_rays": int(num_rays),
    }


def _find_best_focus_shift_um(
    lens,
    design_wl_um: float,
    pol_state: PolarizationState,
    z0_mm: float,
) -> float:
    """Two-stage micro-refocus search (coarse +/-3.0 um, fine +/-0.25 um) compensating coating-induced defocus."""
    lens.updater.set_polarization(pol_state)
    best_dz = 0.0
    best_s = -1.0
    # Coarse sweep
    for dz_um in np.linspace(-3.0, 1.0, 17):
        lens.surfaces[9].geometry.cs.z = z0_mm + dz_um * 1e-3
        with np.errstate(divide="ignore", invalid="ignore"):
            v = VectorialFFTPSF(lens, field=(0.0, 0.0), wavelength=design_wl_um, num_rays=25, grid_size=64)
        s = float(v.strehl_ratio())
        if s > best_s:
            best_s = s
            best_dz = float(dz_um)
    # Fine sweep around best_dz
    for dz_um in np.linspace(best_dz - 0.25, best_dz + 0.25, 11):
        lens.surfaces[9].geometry.cs.z = z0_mm + dz_um * 1e-3
        with np.errstate(divide="ignore", invalid="ignore"):
            v = VectorialFFTPSF(lens, field=(0.0, 0.0), wavelength=design_wl_um, num_rays=25, grid_size=64)
        s = float(v.strehl_ratio())
        if s > best_s:
            best_s = s
            best_dz = float(dz_um)
    return best_dz


def analyze_vectorial_psf(
    spec: CoatingSpec,
    design_wl_um: float = 0.532,
    num_rays: int = 65,
    grid_size: int = 256,
    scalar_ref: dict[str, float] | None = None,
    refocus: bool = True,
) -> dict[str, Any]:
    """Run full 3D VectorialFFTPSF under X-Linear and Right-Circular (RCP) polarization.

    For multilayer thin-film coatings, compensates the sub-micron coating-induced paraxial
    focus shift (reporting both best-focus and fixed-plane unfocused Vectorial Strehl) so
    residual Strehl degradation cleanly reflects non-defocus polarization aberrations
    (diattenuation, retardance, spherical coating phase, and high-NA Richards-Wolf Ez).
    """
    be.set_backend("numpy")
    if scalar_ref is None or scalar_ref.get("num_rays") != int(num_rays):
        scalar_ref = compute_scalar_reference(design_wl_um, num_rays, grid_size)
    ideal_peak = scalar_ref["ideal_uniform_peak_irradiance"]

    lens = build_high_na_objective(design_wl_um)
    attach_coating_to_optic(lens, spec, design_wl_um)
    z0_mm = float(lens.surfaces[9].geometry.cs.z)

    results_by_pol: dict[str, Any] = {}
    pol_configs = {
        "x_linear": PolarizationState(is_polarized=True, Ex=1.0, Ey=0.0, phase_x=0.0, phase_y=0.0),
        "rcp": PolarizationState(
            is_polarized=True,
            Ex=1.0 / math.sqrt(2.0),
            Ey=1.0 / math.sqrt(2.0),
            phase_x=0.0,
            phase_y=math.pi / 2.0,
        ),
    }

    best_dz_um = 0.0
    if refocus and spec.kind == "thin_film":
        best_dz_um = _find_best_focus_shift_um(lens, design_wl_um, pol_configs["rcp"], z0_mm)

    for pol_name, pol_state in pol_configs.items():
        lens.updater.set_polarization(pol_state)

        # Record fixed-plane (unfocused) Strehl first
        lens.surfaces[9].geometry.cs.z = z0_mm
        with np.errstate(divide="ignore", invalid="ignore"):
            vpsf_nom = VectorialFFTPSF(
                lens,
                field=(0.0, 0.0),
                wavelength=design_wl_um,
                num_rays=num_rays,
                grid_size=grid_size,
            )
        unfocused_vstrehl = float(vpsf_nom.strehl_ratio())

        # Evaluate primary metrics at best-focus plane (identical to z0 when best_dz_um == 0)
        if abs(best_dz_um) > 1e-9:
            lens.surfaces[9].geometry.cs.z = z0_mm + best_dz_um * 1e-3
            with np.errstate(divide="ignore", invalid="ignore"):
                vpsf = VectorialFFTPSF(
                    lens,
                    field=(0.0, 0.0),
                    wavelength=design_wl_um,
                    num_rays=num_rays,
                    grid_size=grid_size,
                )
        else:
            vpsf = vpsf_nom

        Ex, Ey, Ez = _fft_field_components(vpsf.pupils, grid_size)
        Ix = np.abs(Ex) ** 2
        Iy = np.abs(Ey) ** 2
        Iz = np.abs(Ez) ** 2
        Itot = Ix + Iy + Iz

        tot_energy = float(np.sum(Itot)) + 1e-18
        peak_abs = float(np.max(Itot))
        abs_effective_strehl = peak_abs / ideal_peak
        optiland_vstrehl = float(vpsf.strehl_ratio())

        # Pupil throughput (mean |E_exit|^2 across active circular pupil)
        p_arr = np.stack([np.asarray(p, dtype=np.complex128) for p in vpsf.pupils], axis=0)
        p_int = np.sum(np.abs(p_arr) ** 2, axis=0)
        n_valid = scalar_ref["n_valid_pupil_pixels"]
        pupil_throughput = float(np.sum(p_int) / max(n_valid, 1.0))

        # Normalize intensity maps so ideal diffraction peak = 1.0 (for direct cross-coating comparison)
        center = grid_size // 2
        half_crop = 32
        sl = slice(center - half_crop, center + half_crop)

        entry = {
            "vectorial_strehl": optiland_vstrehl,
            "unfocused_vectorial_strehl": unfocused_vstrehl,
            "best_focus_shift_um": best_dz_um,
            "effective_strehl_abs": abs_effective_strehl,
            "pupil_throughput": pupil_throughput,
            "longitudinal_ez_frac": float(np.sum(Iz) / tot_energy),
            "peak_to_ideal_ratio": abs_effective_strehl,
            "Ix_crop": Ix[sl, sl] / ideal_peak,
            "Iy_crop": Iy[sl, sl] / ideal_peak,
            "Iz_crop": Iz[sl, sl] / ideal_peak,
            "Itot_crop": Itot[sl, sl] / ideal_peak,
        }

        if pol_name == "x_linear":
            entry["cross_pol_ey_frac"] = float(np.sum(Iy) / tot_energy)
            entry["cross_pol_ey_peak_ratio"] = float(np.max(Iy) / max(float(np.max(Ix)), 1e-18))
        else:
            # Circular polarization basis decomposition in focal plane:
            # Input RCP has (Ex, Ey) ~ (1, i)/sqrt(2), so E_R = (Ex - i*Ey)/sqrt(2), E_L = (Ex + i*Ey)/sqrt(2)
            E_R = (Ex - 1j * Ey) / math.sqrt(2.0)
            E_L = (Ex + 1j * Ey) / math.sqrt(2.0)
            I_R = np.abs(E_R) ** 2
            I_L = np.abs(E_L) ** 2
            entry["rcp_to_lcp_vortex_frac"] = float(np.sum(I_L) / tot_energy)
            entry["rcp_copol_peak_abs"] = float(np.max(I_R) / ideal_peak)
            entry["I_R_crop"] = I_R[sl, sl] / ideal_peak
            entry["I_L_crop"] = I_L[sl, sl] / ideal_peak

        results_by_pol[pol_name] = entry

    return {
        "scalar_strehl_ref": scalar_ref["scalar_strehl"],
        "best_focus_shift_um": best_dz_um,
        "x_linear": results_by_pol["x_linear"],
        "rcp": results_by_pol["rcp"],
    }
