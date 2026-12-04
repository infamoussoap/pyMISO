# pyMISO

MISO stands for **Modular Inference, Sampling, and Optimisation**.

[pyMISO on GitHub](https://github.com/infamoussoap/pyMISO)

pyMISO is a JAX library for gradient-based Monte Carlo, constrained sampling,
replica exchange, approximate inference, and stochastic optimization.

## Install

```sh
python -m pip install .
```

## Sample a PyTree

```python
import jax
import jax.numpy as jnp

from pymiso import MALA, Target, sample

position = {"weights": jnp.zeros(2), "bias": jnp.array(0.0)}


def log_density(params):
    weights, bias = params["weights"], params["bias"]
    return -0.5 * (jnp.vdot(weights, weights) + bias ** 2)


target = Target(log_density, position)
result = sample(MALA(target), jax.random.key(42), position, 2000,
                num_chains=4, num_warmup=500, adapt_metric=True)

print(result.draws["weights"].shape)  # (4, 2000, 2)
print(result.rhat["weights"], result.ess["weights"], result.ess_tail["weights"])
```

The same API accepts a flat JAX array. A flat log-density callable can also be
passed directly to the kernel. A `Target` uses JAX automatic differentiation
by default and accepts a custom `value_and_grad` callable on the same PyTree.
Kernels operate on flattened coordinates, and `target.codec.coordinates` gives
the leaf paths and slices for specifying matrices and polytope constraints in
those coordinates.

## Methods

- **Gradient-based sampling** includes HMC, NUTS, MALA, proximal MALA, MAKLA,
  and two-stage delayed-rejection HMC and GHMC. Unadjusted HMC, overdamped
  Langevin (ULA), and kinetic Langevin are available alongside the adjusted
  kernels. `sample` supports finite step-size warmup and diagonal
  preconditioning on kernels with a configurable metric. `two_system_sample`
  cross-fits the metric for MALA or MAKLA across two groups of walkers.
- **Laplace-reference split HMC** combines exact Gaussian rotations with
  residual force updates. `BlockedKernel` composes such transitions and other
  conditional samplers into sweeps with per-block diagnostics.
- **Laplace approximations** include Gaussian mode fitting, linearized joint
  mode–quadrature (L-MQ), and third-order mean correction (TMC).
- **Adaptive quadrature and INLA** use Gauss–Hermite nodes adapted to the
  posterior geometry. The INLA workflow integrates Gaussian conditional
  marginals over a low-dimensional hyperparameter block.
- **Constrained sampling** includes reflective HMC, Metropolis-adjusted and
  unadjusted Dikin–Langevin, and transforms for positive, interval, and simplex
  parameters. Use `penalized_log_density` to define a normalizable extension
  and `feasible_trace` to retain every feasible visit, including repeats.
- **Parallel tempering** supports energy, likelihood, and soft-constraint
  ladders with alternating or random-parity swaps. A soft-constraint ladder can
  include a hard cold replica. Use cold draws from independent runs for
  between-chain diagnostics. Annealed SMC uses the same target paths and
  estimates ratios of normalizing constants.
- **Optimization** includes simulated annealing and interacting Dikin
  annealing, with objective traces and best feasible points.
- **SamAdams** uses the ZBAOABZ integrator and returns clock weights. Use
  `result.expectation()` for clock-weighted estimates. Standard R-hat and ESS
  apply to equally weighted chains. The weights correct the change of clock
  in the underlying diffusion, and discrete steps still introduce bias.

`sample` JIT-compiles the transition loops. Use `chain_method="sequential"`
to run chains individually through the compiled loop when they follow
different branches, for example in delayed rejection or near a reflective
boundary. For numerical work near tight constraints, enable JAX's 64-bit mode
before creating arrays.

## Laplace-reference split HMC in blocks

`GaussianReference.from_target` constructs a reference from the negative log
Hessian at a supplied point. You can also supply a fitted mean and precision
factor directly. For a supported target, an optional `proposal_force` can
continue the dynamics beyond its support. Endpoint acceptance always uses
the exact target log density.

For a blocked fit, give each move a conditional kernel and a way to extract and
replace its coordinates. This example runs two conditional updates per draw.

```python
import jax
import jax.numpy as jnp

from pymiso import (
    BlockedKernel, ConditionalBlock, GaussianReference, LaplaceReferenceHMC,
    sample,
)


def log_density(q):
    return -0.5 * (q[0] ** 2 + (q[1] - 0.6 * q[0]) ** 2)


reference = GaussianReference(jnp.zeros(1), jnp.ones(1))


def coordinate_block(index):
    block = slice(index, index + 1)

    def kernel_for(q):
        def conditional(x):
            return log_density(q.at[block].set(x))

        return LaplaceReferenceHMC(conditional, reference, step_size=0.2)

    return ConditionalBlock(kernel_for, lambda q: q[block],
                            lambda q, x, _: q.at[block].set(x),
                            condition=lambda q: q)


kernel = BlockedKernel(log_density, [coordinate_block(0), coordinate_block(1)])
result = sample(kernel, jax.random.key(42), jnp.zeros(2), 1000, num_chains=4)
print(result.info.blocks[0].accepted.mean())
```

The extraction, conditioning, and replacement callbacks also support blocks in
different coordinate systems. Supply the conditional density in those
coordinates, including any change-of-variables terms. Each block can use a
separate reference and rotation step size. Standalone split HMC supports the
usual step-size warmup with its supplied reference. Blocked sweeps use the
block settings supplied by the caller throughout the run.

## Laplace, L-MQ, and TMC

`fit_laplace` finds an interior mode of a smooth continuous target and uses its
negative log-density Hessian as the Gaussian precision. It accepts flat vectors
and PyTrees. The fit exposes Gaussian draws, a log normalizer on the supplied
log-density scale, and a reference for `LaplaceReferenceHMC`.

```python
import jax
import jax.numpy as jnp

from pymiso import LaplaceReferenceHMC, Target, fit_laplace, sample

initial = jnp.array([1.0, -1.0])
target = Target(lambda x: -0.5 * jnp.vdot(x, x), initial)
fit = fit_laplace(target, initial)
result = sample(LaplaceReferenceHMC(target, fit.as_reference()),
                jax.random.key(42), fit.mode, 1000, num_chains=4)
```

The default fit requires positive-definite curvature. An explicit eigenvalue
floor can repair a precision factor for proposal geometry. The result reports
the repair and omits the ordinary Laplace log normalizer when curvature is
modified.

Use `fit_lmq` for a joint log density with a latent block and a low-dimensional
hyperparameter block. It fits the conditional latent Gaussian, approximates the
hyperparameter marginal including the conditional log determinant, and
propagates hyperparameter variation through the sensitivity of the latent mode.
`apply_tmc` adds the leading third-derivative correction to the latent mean at
the hyperparameter mode, using the same covariance and hyperparameter law.

```python
import jax
import jax.numpy as jnp

from pymiso import apply_tmc, fit_lmq


def joint_log_density(field, hyper):
    residual = field[0] - 0.8 * hyper[0]
    return (-0.5 * hyper[0] ** 2 - 2 * residual ** 2
            - 0.5 * residual ** 3 - 0.2 * residual ** 4)


joint = fit_lmq(joint_log_density, jnp.zeros(1), jnp.zeros(1))
corrected = apply_tmc(joint)
draws = corrected.sample(jax.random.key(42), (2000,))
print(draws.latent.shape, draws.hyper.shape)
```

The default TMC calculation contracts third derivatives through Hessian-vector
products. `apply_tmc` also accepts a precomputed `contraction` so applications
can supply model-specific calculations. These fits use dense JAX linear
algebra. The [spatial extremes paper](https://arxiv.org/html/2611.40183v2#S3.SS2)
describes the joint reconstruction and mean correction.

## Quadrature and INLA

`adaptive_gauss_hermite` centers and scales a tensor Gauss–Hermite rule at the
Laplace mode and precision. Use it to integrate a low-dimensional continuous
target or compute weighted posterior expectations. It accepts flat vectors and
PyTrees. The number of nodes is `order ** dimension`, and `max_nodes` limits
the size of the grid.

```python
import jax.numpy as jnp

from pymiso import adaptive_gauss_hermite


def log_density(params):
    x = params["location"]
    return -0.5 * x ** 2 - 0.1 * x ** 4


quadrature = adaptive_gauss_hermite(log_density, {"location": jnp.array(0.0)},
                                    order=11)
print(quadrature.expectation(lambda q: q["location"] ** 2))
print(quadrature.log_normalizer)
```

`fit_inla` reuses conditional Laplace fits and adaptive quadrature for models
with a proper Gaussian latent prior and observations specified through a linear
predictor. The latent vector matches the columns of the design matrix, and the
hyperparameters can be a PyTree. The result includes a weighted hyperparameter
rule and latent marginal means, variances, densities, and CDFs. This version
uses dense precision factors and Gaussian conditional marginals.
Enable JAX 64-bit mode for fits that need tighter mode tolerances.

```python
import jax.numpy as jnp
from jax.scipy.special import gammaln

from pymiso import LatentGaussianModel, fit_inla

counts = jnp.array([3.0, 4.0, 6.0])


def log_likelihood(log_rate, hyper):
    return counts * log_rate - jnp.exp(log_rate) - gammaln(counts + 1)


def log_hyperprior(log_precision):
    return (-0.5 * (log_precision[0] / 0.5) ** 2
            - jnp.log(0.5 * jnp.sqrt(2 * jnp.pi)))


model = LatentGaussianModel(jnp.ones((counts.size, 1)), log_likelihood,
                            log_hyperprior, jnp.exp)
result = fit_inla(model, jnp.zeros(1), jnp.zeros(1), order=7)
print(result.latent_mean, result.latent_variance)
print(result.marginal(0).cdf(1.0))
```

The log normalizer is on the scale of the supplied log density. Include the
likelihood and prior normalizing constants when using it as an evidence
estimate. See the [adaptive quadrature paper](https://arxiv.org/abs/2102.06801)
and the [INLA paper](https://doi.org/10.1111/j.1467-9868.2008.00700.x).

## Tests

```sh
python -m pip install '.[test]'
JAX_ENABLE_X64=1 python -m pytest
```
