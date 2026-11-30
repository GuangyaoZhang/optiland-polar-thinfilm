"""High-NA Polarization Aberration & Multilayer Thin-Film Co-Design in Optiland."""

from polar_thinfilm.high_na_lens import (
    CoatingSpec,
    attach_coating_to_optic,
    build_high_na_objective,
    extract_objective_aoi_profile,
)
from polar_thinfilm.jones_analysis import analyze_jones_pupil
from polar_thinfilm.sensitivity import compute_layer_sensitivities, export_coating_recipe_markdown
from polar_thinfilm.thinfilm_optimizer import (
    StackDesign,
    build_analytical_baselines,
    evaluate_stack_tmm_torch,
    optimize_multilayer_stack,
)
from polar_thinfilm.vectorial_psf import analyze_vectorial_psf

__all__ = [
    "CoatingSpec",
    "StackDesign",
    "analyze_jones_pupil",
    "analyze_vectorial_psf",
    "attach_coating_to_optic",
    "build_analytical_baselines",
    "build_high_na_objective",
    "compute_layer_sensitivities",
    "evaluate_stack_tmm_torch",
    "export_coating_recipe_markdown",
    "extract_objective_aoi_profile",
    "optimize_multilayer_stack",
]
