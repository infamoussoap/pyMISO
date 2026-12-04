"""Laplace-based posterior approximations and adaptive quadrature."""

from .corrections import apply_tmc, third_order_mean_shift
from .inla import GaussianMarginal, INLAResult, LatentGaussianModel, fit_inla
from .laplace import LaplaceApproximation, LaplaceFitDiagnostics, fit_laplace
from .latent_gaussian import (
    JointLaplaceDraws, LaplaceMarginal, LinearizedJointLaplace,
    fit_laplace_marginal, fit_lmq, linearized_joint_laplace,
)
from .quadrature import AGHQResult, adaptive_gauss_hermite

__all__ = [
    "AGHQResult", "GaussianMarginal", "INLAResult", "JointLaplaceDraws",
    "LaplaceApproximation", "LaplaceFitDiagnostics", "LaplaceMarginal",
    "LatentGaussianModel", "LinearizedJointLaplace", "adaptive_gauss_hermite",
    "apply_tmc", "fit_inla", "fit_laplace",
    "fit_laplace_marginal", "fit_lmq", "linearized_joint_laplace",
    "third_order_mean_shift",
]
