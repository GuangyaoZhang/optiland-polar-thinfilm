# optiland-polar-thinfilm

**Co-Design of Multilayer Optical Thin-Film Coatings, Chipman Jones Pupil Polarization Aberrations, and 3D Vectorial Diffraction PSF in High-NA Optiland Systems**

[![CI](https://github.com/GuangyaoZhang/optiland-polar-thinfilm/actions/workflows/ci.yml/badge.svg)](https://github.com/GuangyaoZhang/optiland-polar-thinfilm/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![Optiland](https://img.shields.io/badge/Optiland-Thin%20Film%20%26%20Vectorial%20PSF-0b7285.svg)](https://github.com/HarrisonOptical/optiland)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Research Motivation

In high-numerical-aperture (**high-NA**) microscopy, wafer inspection, and microlithography objectives ($\text{NA} \ge 0.70$), steep oblique angles of incidence ($\theta \in [0^\circ, 62^\circ]$) across multiple high-index air–glass interfaces create strong **polarization aberrations**—even when geometric wavefront error is negligible (`Scalar Strehl > 0.99`). Standard thin-film design optimizes **reflectance $R(\lambda, \theta)$ alone**, ignoring the complex $s$–$p$ transmission phase retardance $\delta_{sp}(\lambda, \theta)$, exit-pupil diattenuation $D(P_x, P_y)$, coating-induced paraxial focus shift, and layer-thickness deposition tolerances.

**`optiland-polar-thinfilm`** couples [Optiland](https://github.com/HarrisonOptical/optiland)'s native **Abelès Transfer Matrix Method (`_tmm_coh`)**, **3D Polarization Ray Tracing (`ThinFilmCoating` & `JonesPupil`)**, and **Vectorial Diffraction PSF (`VectorialFFTPSF`)** into a fully differentiable PyTorch co-design and tolerancing framework evaluated on a diffraction-limited **NA = 0.75, 4-element N-LASF44 ($n = 1.810$) dry objective (`Scalar Strehl = 0.9945` at 532 nm)**:

1. **Exact Air-Equivalent AOI Coupling via Helmholtz Reciprocity**: Extracts the empirical ray angle-of-incidence density across all 8 air–glass and glass–air interfaces (mapping internal exit angles $\theta_{\text{glass}}$ via Snell's law $\theta_{\text{air}} = \arcsin(n_{\text{sub}}\sin\theta_{\text{glass}})$ and reversing the physical layer stack on glass–air exit faces).
2. **Chipman Parallel-Transported Jones Pupil Analysis**: Removes the pure-geometry $\mathrm{SO}(2)$ polar-projection rotation $Q_{\text{geom}}(P_x, P_y) = J_{\text{ideal}}(P_x, P_y)$ present in raw high-NA 3D Jones projections via $J_{\text{PT}} = Q_{\text{geom}}^\dagger J_{\text{raw}}$, isolating exact physical **Transmittance $T$**, **Diattenuation $D$**, **Retardance $\delta$**, and **Pauli polarization aberrations** to float64 precision (`< 4e-6°` on an ideal reference).
3. **Differentiable Polarization-Aware & Tolerance-Robust Multilayer TMM Design**: Differentiates directly through Optiland's complex PyTorch `_tmm_coh` matrix products (verified against central finite differences to `rtol = 1e-5`) to compare **7 coating architectures**—from uncoated Fresnel and 1L QWOT $\text{MgF}_2$ to 2L V-Coat and identical 8-layer $\text{MgF}_2/\text{TiO}_2/\text{SiO}_2$ stacks optimized for reflectance-only (`broadband_ar_8layer`), polarization co-design (`polar_codesign_8layer`), and stochastic deposition robustness (`polar_robust_8layer`).

---

## Mathematical Formulation

### 1. Differentiable Abelès Transfer Matrix Method & Polarization Merit

For an $M$-layer lossless dielectric stack with thicknesses $\mathbf{d} = (d_1, \dots, d_M)$ and indices $(n_1, \dots, n_M)$ between air ($n_0 = 1$) and high-index substrate ($n_s = 1.810$ for N-LASF44 at 532 nm), Optiland's `_tmm_coh` computes complex reflection and transmission amplitudes $(r_s, t_s, r_p, t_p)$ and power coefficients $(R_s, T_s, R_p, T_p)$ satisfying $R + T = 1$. From $(t_s, t_p)$ we compute the smooth, branch-cut-free polarization metrics:

$$\bar{R}(\lambda, \theta) = \frac{R_s + R_p}{2}, \qquad D(\lambda, \theta) = \frac{|T_p - T_s|}{T_p + T_s}, \qquad \delta_{sp}(\lambda, \theta) = \operatorname{atan2}\!\left(\operatorname{Im}(t_s t_p^*),\;\operatorname{Re}(t_s t_p^*)\right)$$

Weighted over the full VIS–NIR broadband band $\lambda \in [400, 720]\text{ nm}$ (with a $3\times$ spectral anchor at the $532\text{ nm}$ inspection line) and the objective's empirical air-equivalent AOI distribution $w(\theta)$ ($\theta \in [0^\circ, 60^\circ]$), our polarization co-design objective is:

$$\mathcal{L}_{\text{polar}}(\mathbf{d}) = \sum_{\lambda,\,\theta} w_\lambda\, w(\theta) \left[ w_R\,\bar{R}(\lambda, \theta) + w_D\,D(\lambda, \theta)^2 + w_\delta\,\delta_{sp}(\lambda, \theta)^2 \right]$$

For **deposition-robust co-design (`polar_robust_8layer`)**, we optimize a reparameterized Monte Carlo + upper-tail CVaR objective under realistic per-layer Gaussian thickness errors $\boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \sigma_d^2 I)$ ($\sigma_d = 3.5\text{ nm}$):

$$\min_{\mathbf{d}}\; 0.25\,\mathcal{L}_{\text{polar}}(\mathbf{d}) + 0.45\,\mathbb{E}_{\boldsymbol{\varepsilon}}[\mathcal{L}_{\text{polar}}(\mathbf{d} + \boldsymbol{\varepsilon})] + 0.30\,\operatorname{CVaR}_{0.80}[\mathcal{L}_{\text{polar}}(\mathbf{d} + \boldsymbol{\varepsilon})]$$

### 2. Chipman Parallel-Transported Jones Pupil Decomposition & Vectorial Diffraction

At every exit-pupil coordinate $(P_x, P_y)$ ($P_x^2 + P_y^2 \le 1$), singular value decomposition of the parallel-transported Jones matrix $J_{\text{PT}} = Q_{\text{geom}}^\dagger J_{\text{raw}} = U \operatorname{diag}(\sigma_1, \sigma_2) V^\dagger$ yields exact physical transmittance, diattenuation, and unitary retarder $U_R = U V^\dagger$:

$$T = \frac{\sigma_1^2 + \sigma_2^2}{2}, \qquad D = \frac{\sigma_1^2 - \sigma_2^2}{\sigma_1^2 + \sigma_2^2}, \qquad \delta = 2\arccos\!\left(\operatorname{clip}\!\left(\frac{|\operatorname{Tr}(U_R)|}{2},\,0,\,1\right)\right)$$

Coupling the coated objective into Optiland's `VectorialFFTPSF` computes all three Cartesian focal-plane fields $(E_x, E_y, E_z)$ under both **X-linear** and **Right-Circular (RCP)** illumination. Under RCP input, orthogonal LCP conversion $E_L = (E_x + i E_y)/\sqrt{2}$ forms a topological charge $l = 2$ doughnut vortex halo whose energy fraction directly quantifies coating retardance + high-NA spin–orbit depolarization.

---

## Experimental Results

All metrics below are from a single reproducible run (`configs/high_na_polar_thinfilm.yaml`, seed `42`; full raw outputs in [`results/coating_comparison_table.csv`](results/coating_comparison_table.csv) and [`results/polar_thinfilm_summary.json`](results/polar_thinfilm_summary.json)).

### 1. System-Level Coating Comparison on the NA = 0.75 N-LASF44 Objective (Scalar Strehl = 0.9945)

| Coating Architecture | Layers (Total nm) | Broadband 400–720 nm AOI $R$ (%) ↓ | 8-Surf. Mean $T_{532}$ (%) ↑ | Pupil RMS $D$ ↓ | Pupil RMS $\delta$ (max) ↓ | Best-Focus RCP $S_{\text{vec}}$ ↑ | Unfocused RCP $S_{\text{vec}}$ ($\Delta z$) | Effective Abs. Strehl ↑ | RCP→LCP Vortex Leak (%) ↓ | X-Pol $|E_y|^2$ Leak (%) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ideal RW Ceiling** *(no coating)* | 0 (0) | 0.00 | 100.0 | 0.000 | 0.0° (0.0°) | **0.820** | 0.820 (0.00 µm) | **0.795** | 1.59 | 0.80 |
| **Uncoated Bare Fresnel** | 0 (0) | 8.72 | 47.2 | 0.243 | 0.0° (0.0°) | 0.789 | 0.789 (0.00 µm) | 0.358 | 0.04* | 0.02* |
| **1L QWOT $\text{MgF}_2$** | 1 (96) | 1.00 | 97.8 | 0.095 | 3.0° (7.8°) | 0.809 | 0.675 (-0.30 µm) | 0.765 | 0.80 | 0.40 |
| **2L Normal V-Coat** | 2 (190) | 2.19 | 98.4 | 0.071 | 6.1° (15.0°) | 0.811 | 0.531 (-0.40 µm) | 0.771 | 1.11 | 0.56 |
| **8L Broadband AR (R-Only)** | 8 (506) | **0.43** | **98.8** | **0.079** | 13.7° (21.7°) | 0.805 | 0.061 (-1.05 µm) | 0.765 | 1.85 | 0.93 |
| **8L Polar Co-Design ($R+D+\delta$)** | 8 (244) | 0.53 | 97.3 | 0.095 | 8.2° (12.7°) | **0.807** | 0.372 (-0.55 µm) | 0.758 | 1.10 | 0.56 |
| **8L Robust Polar ($R+D+\delta+\text{MC}$)** | 8 (226) | 0.62 | 97.2 | 0.091 | **7.8° (12.1°)** | 0.806 | **0.406** (-0.55 µm) | 0.757 | **1.09** | **0.55** |

*\*Physical note: At $\text{NA} = 0.75$, geometric Richards–Wolf focusing alone attenuates the radial $p$-field by $\cos\theta$, generating `1.59%` intrinsic spin–orbit RCP→LCP vortex conversion (`ideal_rw_ceiling`). Bare Fresnel's strong $T_p > T_s$ Brewster diattenuation ($D_{\max} = 0.49$) partially cancels $\cos\theta$ (lowering vortex fraction to `0.04%`), at the catastrophic cost of `52.8%` throughput loss (`EffStrehl = 0.358`) and strong longitudinal $E_z$ growth (`22.7%`).*

### 2. Thin-Film Deposition Thickness Tolerance Robustness (Monte Carlo)

| Coating Architecture | TMM MC ($\sigma_d = 4\text{ nm}$, $N=250$) P95 $R_{\text{bb}}$ (%) ↓ | TMM MC ($\sigma_d = 4\text{ nm}$) Yield $R_{\text{bb}} \le 2\%$ ↑ | TMM MC ($\sigma_d = 4\text{ nm}$) P95 $\delta_{\text{bb}}$ (deg) ↓ | Full 8-Surf. As-Built MC ($\sigma_d = 3\text{ nm}$, $N=40$) Mean Eff. Strehl ↑ | As-Built MC Yield ($S_{\text{eff}} \ge 0.75$) ↑ | As-Built MC P95 Pupil RMS $\delta$ (deg) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1L QWOT $\text{MgF}_2$ *(narrowband)* | 1.16 | 100.0% | 0.45° | 0.764 | 100.0% | 3.7° |
| 2L Normal V-Coat *(narrowband)* | 2.98 | 20.0% | 1.10° | 0.767 | 97.5% | 7.5° |
| **8L Broadband AR (R-Only)** | 2.83 | 82.0% | 2.16° | 0.744 | 42.5% | 16.0° |
| **8L Polar Co-Design ($R+D+\delta$)** | **1.73** (-39%) | **96.4%** | 1.21° (-44%) | 0.743 | **50.0%** | 10.2° (-36%) |
| **8L Robust Polar ($R+D+\delta+\text{MC}$)** | 1.80 (-36%) | **96.4%** | **1.09°** (-50%) | **0.745** | 47.5% | **9.5°** (-41%) |

### Key Scientific Takeaways

- **Why Reflectance-Only Broadband AR Corrupts High-NA Polarization**: Optimizing an 8-layer VIS–NIR stack strictly for minimum reflectance (`broadband_ar_8layer`, `R_bb = 0.43%`) converges to a thick `506 nm` multi-cavity design that accumulates **`13.7°` RMS (`21.7°` max) exit-pupil retardance**, inflates **RCP→LCP vortex leakage to `1.85%`** (worse than the uncoated ideal ceiling `1.59%`), induces a `-1.05 µm` coating focus shift (`0.061` unfocused Strehl), and suffers severe manufacturing sensitivity (`P95 R_bb = 2.83%` at $\sigma_d = 4\text{ nm}$).
- **Polarization Co-Design Cuts Retardance & Vortex Depolarization by ~40% While Preserving Broadband AR**: Using the identical 8-layer material sequence, `polar_codesign_8layer` and `polar_robust_8layer` maintain broadband AOI reflectance at **`0.53%–0.62%`** (`3.5×–4.1×` lower than 2L V-Coat across 400–720 nm) while cutting cumulative exit-pupil retardance by **40%–43%** (`13.7° -> 7.8°–8.2°`), slashing orthogonal vortex & cross-pol leakage by **41%** (`1.85% -> 1.09%`), boosting drop-in unfocused Strehl by **`6.7×`** (`0.061 -> 0.406`), and raising as-built 8-surface objective yield (`42.5% -> 50.0%`).
- **Co-Design Naturally Improves Manufacturing Tolerance Yield**: Suppressing oblique retardance favors compact, non-resonant impedance-matching stacks (`226–244 nm` vs. `506 nm`), cutting $\sigma_d = 4\text{ nm}$ P95 broadband reflectance degradation by **36%–39%** (`2.83% -> 1.73%–1.80%`), boosting broadband $R \le 2\%$ yield from `82.0%` to **`96.4%`**, and reducing as-built P95 pupil retardance from `16.0°` to **`9.5°`**.

---

## Visual Results

### 1. High-NA 0.75 Objective Layout, Air-Equivalent AOI Profile & Spectral/Angular Coating Physics
![High-NA Objective Layout and Multilayer Coating Spectra](results/figures/fig1_lens_and_coating_physics.png)

### 2. Chipman Parallel-Transported Exit-Pupil Maps (Transmittance, Diattenuation & Retardance)
![Exit-Pupil Chipman Polarization Aberration Maps](results/figures/fig2_jones_pupil_aberrations.png)

### 3. 3D Vectorial Diffraction PSF, RCP→LCP Optical Vortex Halos & Strehl Summary
![Vectorial Diffraction PSF and Vortex Depolarization](results/figures/fig3_vectorial_psf_and_strehl.png)

### 4. Thin-Film Deposition Thickness Monte Carlo Robustness & As-Built NA=0.75 Objective Yield
![Thin-Film Deposition Tolerance Robustness](results/figures/fig4_tolerance_robustness.png)

---

## Repository Structure

```text
optiland-polar-thinfilm/
├── configs/
│   └── high_na_polar_thinfilm.yaml         # NA=0.75 objective, VIS-NIR band, optimizer & MC settings
├── experiments/
│   └── run_polar_thinfilm_study.py         # One-command full study -> JSON, CSV, 4 figures
├── results/
│   ├── polar_thinfilm_summary.json         # Full stack prescriptions, Jones, PSF & MC statistics
│   ├── coating_comparison_table.csv        # Publication summary table across all 7 regimes
│   └── figures/                            # 4 visually verified 220-DPI PNG figures
├── src/polar_thinfilm/
│   ├── high_na_lens.py                     # Diffraction-limited NA=0.75 N-LASF44 objective & AOI extractor
│   ├── thinfilm_optimizer.py               # Differentiable PyTorch TMM optimizer wrapping _tmm_coh
│   ├── jones_analysis.py                   # Chipman parallel-transported Jones pupil SVD decomposition
│   ├── vectorial_psf.py                    # VectorialFFTPSF with micro-refocus & vortex decomposition
│   ├── tolerance_mc.py                     # TMM sweeps & full 8-surface as-built vectorial MC
│   └── plotting.py                         # Automated 4-figure plotting suite
├── tests/
│   ├── test_tmm_physics_and_gradients.py   # R+T=1, Brewster angle, reciprocity & autograd vs FD
│   ├── test_jones_and_vectorial_psf.py     # Chipman SVD identities & high-NA objective physics
│   └── test_pipeline.py                    # End-to-end co-design + MC smoke test
├── pyproject.toml
└── LICENSE
```

---

## Quickstart & Reproduction

```bash
# 1. Clone repository
git clone https://github.com/GuangyaoZhang/optiland-polar-thinfilm.git
cd optiland-polar-thinfilm

# 2. Install into an existing Python 3.12+ environment with PyTorch & Optiland
pip install -e . --no-deps

# 3. Verify TMM conservation, reciprocity, autograd vs FD & Jones/Vectorial PSF physics
pytest -v

# 4. Reproduce all 7 coating designs, Jones/PSF analyses, MC tolerances & 4 figures (~5.5 min)
PYTHONPATH=src python3 experiments/run_polar_thinfilm_study.py
```

---

## Verification Suite

`pytest -v` validates:
- **Lossless TMM Energy Conservation & Brewster Physics**: Verifies $R_s + T_s = 1$ and $R_p + T_p = 1$ to `1e-12` across 4-layer stacks and $[0^\circ, 60^\circ]$ AOI, and confirms $R_p(\theta_B) < 10^{-14}$ with zero dielectric retardance at Brewster's angle $\theta_B = \arctan(n_s)$.
- **Helmholtz Reverse-Stack Reciprocity**: Confirms `[Air | d_1 .. d_M | Glass]` at $\theta_{\text{air}}$ matches `[Glass | d_M .. d_1 | Air]` at Snell-matched $\theta_{\text{glass}}$ in $R_s, R_p, D, |\delta_{sp}|$ to `1e-11`.
- **Complex TMM Autograd vs. Central Finite Differences**: Verifies exact PyTorch gradients through Optiland `_tmm_coh` for joint $R + D^2 + \delta_{sp}^2$ merit w.r.t. all 6 layer thicknesses (`rtol = 1e-5`, `eps = 1e-4 nm`).
- **Chipman SVD Identities & High-NA System Checks**: Verifies analytical retarder/diattenuator SVD recovery to `1e-10`, confirms `Scalar Strehl > 0.99` on the NA = 0.75 objective, and verifies physical throughput/Strehl hierarchy across ideal, bare Fresnel, and coated optics.

---

## Citation

If you find this benchmark or parallel-transported Optiland thin-film co-design pipeline useful in your research, please cite:

```bibtex
@software{zhang2026optiland_polar_thinfilm,
  author       = {Zhang, Guangyao},
  title        = {optiland-polar-thinfilm: Co-Design of Multilayer Optical Thin-Film Coatings, Jones Pupil Polarization Aberrations, and Vectorial Diffraction PSF in High-NA Optiland Systems},
  year         = {2026},
  url          = {https://github.com/GuangyaoZhang/optiland-polar-thinfilm},
  note         = {Built on open-source Optiland and PyTorch}
}
```

## License

Released under the [MIT License](LICENSE).
