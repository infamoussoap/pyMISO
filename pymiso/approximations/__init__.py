"""Laplace-based posterior approximations."""

from .corrections import apply_tmc, third_order_mean_shift
from .laplace import LaplaceApproximation, LaplaceFitDiagnostics, fit_laplace
from .latent_gaussian import (
    JointLaplaceDraws, LaplaceMarginal, LinearizedJointLaplace,
    fit_laplace_marginal, fit_lmq, linearized_joint_laplace,
)

__all__ = [
    "JointLaplaceDraws", "LaplaceApproximation", "LaplaceFitDiagnostics",
    "LaplaceMarginal", "LinearizedJointLaplace", "apply_tmc", "fit_laplace",
    "fit_laplace_marginal", "fit_lmq", "linearized_joint_laplace",
    "third_order_mean_shift",
]
