# pyFORGE

FORGE stands for **Framework for Optimisation, Random Sampling, and Geometric Exploration**.

[pyFORGE on GitHub](https://github.com/infamoussoap/pyFORGE)

pyFORGE is a JAX library for gradient-based Monte Carlo, constrained sampling,
replica exchange, and stochastic optimization.

## Install

```sh
python -m pip install .
```

## Sample a PyTree

```python
import jax
import jax.numpy as jnp

from pyforge import MALA, Target, sample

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

## Tests

```sh
python -m pip install '.[test]'
JAX_ENABLE_X64=1 python -m pytest
```
