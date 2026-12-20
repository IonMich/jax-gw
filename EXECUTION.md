# Detector execution and reproducible benchmarks

The frozen-node detector response can run as one compiled JAX computation and
differentiate a real objective through complex responses. The repaired path is
`get_michelson_triplet` → prepared link geometry → link timing responses → path
synthesis → pairwise differential strain. Its name is historical: the wrapper
accepts any even number of compatible paths, not only a triplet.

This change fixes demonstrated failures, rather than claiming every original
JAX operation was broken. On the parent revision `4fdb866`, a small complete
Michelson response already passed `jit`, `grad`, and `jit(vmap(...))` on CPU.
`get_vertex_angle` failed under JIT and silently returned a zero derivative
because it converted its scalar array with `.item()`. The BBO forecast wrapper
failed under JIT at another `.item()`. These conversions are removed. Invalid
node labels and self edges previously aliased unrelated links; compiled path
synthesis now returns NaNs for those invalid paths. Odd differential path
counts now raise a shape error instead of broadcasting a partner path.

## Precision and input contract

Enable x64 **before constructing float64 physical arrays**:

```python
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
```

Detector imports no longer change JAX's global precision setting. This is an
intentional migration requirement. A 4 km displacement is about `2.674e-8 AU`;
float32 rounds `1 AU + 4 km` back to `1 AU`. Converting those rounded positions
to float64 later cannot restore the lost arm. The benchmark fixes float64 inputs
and complex128 responses; lower precision is not an interchangeable speed score.

| Array | Shape | Meaning |
|---|---|---|
| `orbits` | `(nodes, 3, times)` | Frozen position samples, AU |
| `ResponseGeometry.arms` | `(pairs, times, 3)` | Receiver minus emitter, AU |
| `ResponseGeometry.arm_lengths` | `(pairs, times)` | Positive link length, AU |
| `ResponseGeometry.receiver_positions` | `(pairs, times, 3)` | Receiver location, AU |
| `sky_basis` | `(3, sky, 3)` | Propagation direction, theta basis, phi basis |
| `freqs` | `(frequencies,)` | Hz |
| `paths` | `(paths, depth)` | Integer labels in **reception-to-emission** order |
| Link response | `(pairs, times, sky, frequencies, 2)` | Plus/cross timing response, seconds |
| Differential response | `(path_pairs, times, sky, frequencies, 2)` | Dimensionless strain |

Node count, grid sizes and path depth determine array shapes and therefore JIT
specializations. Node labels are nondifferentiable integers. Positions,
frequencies, sky coordinates and physical parameters remain dynamic arrays;
do not mark a whole detector or cosmology object as a static JIT argument.
`ResponseGeometry` is a named tuple of arrays, so JAX can transform its leaves.

Use `validate_detector_inputs(orbits, paths, require_equal_pairs=True)` from
`jax_gw.detector.validation` when accepting external data. It checks finite
real positions, distinct nodes, integer in-range labels, no self edges, even
pair counts and equal total path lengths within a relative tolerance. This
explicit **host boundary** may synchronize arrays. Call it before JIT/device
placement and again when external data changes, not inside a loss function.
If geometry varies during inference, the model must remain in the domain of
nonzero links and equal path lengths; an initial validation does not enforce
those constraints for all later parameter values.

Paths start at the final photodetector and move backward along the photon route.
Convert a chronological emission-to-reception path with `chronological[..., ::-1]`.
The raw pair `(i, j)` means receiver `i`, emitter `j`; prefix distances then give
lookback delays. Palindromic Michelson paths `[0, 1, 0]` conceal this distinction.
For example, in light-seconds take nodes `(0,0,0)`, `(1,0,0)`, `(1,1,0)`, a wave
propagating along z with plus axes x/y, and `f=0.25 Hz`: chronological `0→1→2`
has plus timing response `-2/pi s`. The API input `[2,1,0]` gives that value;
`[0,1,2]` describes the reverse physical route and gives `+2/pi s`.

The differential strain normalization requires equal cumulative lengths in each
pair. Its numerical mean length accommodates rounding; it does not establish a
physical unequal-arm observable. The validator checks length equality but does
not establish a shared receiver or an experimentally meaningful channel.
Motion between the frozen samples, retarded moving endpoints, and TDI noise
cancellation remain separate physics work.

## Choose the compilation boundary

For **fixed geometry**, prepare once and pass the arrays to
`jax.jit(response_from_geometry)(geometry, freqs, sky_basis)`. For **variable
geometry**, call `prepare_response_geometry` inside the transformed function,
or use `response_pipe`/`get_michelson_triplet`, which do this automatically.
Preparing geometry outside a derivative calculation disconnects it from the
parameters that originally created it.

Compile a complete observable or loss once, then reuse it at fixed shapes.
The legacy jitted transfer-function alias remains available, but the response
pipeline allows the outer JIT to see the entire calculation. Link separations
use broadcasting, topology uses one constant integer table, and the BBO wrapper
batches spectral indices with `vmap`. Extra detector/parameter batches belong
outside the kernel with `vmap`, as demonstrated in the benchmark.

Complex response values are not themselves a real scalar optimization target.
For a residual `r`, use `real(vdot(r, r))`, then `jax.grad` or
`jax.value_and_grad`. Do not pass `holomorphic=True` to bypass conjugation in a
power, overlap or likelihood. The execution tests compare reverse-mode gradients
with forward-mode derivatives, central differences and analytic translation
phase derivatives.

## Reproduce locally without changing project dependencies

Create a small environment beside this checkout. The first `uv add` requires
package availability; subsequent commands can run offline from the lock/cache.
No cosmological data, network services or paid compute are used.

```sh
uv init --bare --no-workspace --python 3.12 ../jax-gw-execution-env
uv add --project ../jax-gw-execution-env 'jax==0.11.1' 'jaxlib==0.11.1' \
  'numpy==2.5.3' 'scipy==1.18.1' 'pytest==9.1.1' 'pytest-cov==7.1.0'
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu PYTHONPATH=src \
  uv run --offline --project ../jax-gw-execution-env pytest -q --override-ini addopts=''
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu PYTHONPATH=src \
  uv run --offline --project ../jax-gw-execution-env scripts/check_cpu_reference.py
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu PYTHONPATH=src \
  uv run --offline --project ../jax-gw-execution-env scripts/benchmark_response.py \
  --platform cpu --batch 4 --times 4 --sky 256 --freqs 64 --repeats 7 \
  --output benchmark-results.json
```

The benchmark refuses an unavailable backend, rather than silently using CPU.
It records source hashes, Git revision/dirty state, dependency versions, device,
precision, exact shapes, raw timing samples and correctness errors. Before
accepting a timing it checks the independent ray integral and analytic antenna,
JIT/eager equality, `vmap`/loop equality, and five physical parameter derivatives
against central differences. It also compares values and gradients at the exact
measured dimensions with their eager counterparts. Failure aborts the run.

Inputs and targets are placed on the requested device before timing. Each
execution blocks until the output is ready; transfer guards prohibit implicit
transfers inside timed calls. Lowering, compilation, first execution and warm
execution are separate. Persistent compilation caching is disabled. The runtime
is initialized during correctness gates, so these are **not process-cold startup
timings**. Setup, external data transfer, I/O and correctness checks are excluded.

For optimization experiments, retain this precision, grid, physics contract and
all gates; run the full test suite too. Compare repeated distributions on the
same otherwise-idle device, versions and workload. A smaller output or looser
reference tolerance is a different experiment. Large parameter batches scale
intermediate memory as well as output memory; future chunking must preserve the
same results and derivatives. No speedup target has been selected yet.

## Remaining GPU test requirement and scope

The available macOS environment reports only `cpu:0`; explicitly requesting
`jax.devices('gpu')` reports that no GPU backend is present. The work establishes
traceable device-portable structure and CPU execution, not successful GPU
execution or a GPU speedup. No accelerator packages or remote machines were
altered.

On a separately provisioned supported GPU environment, run the same test suite
and benchmark with its GPU backend. For an NVIDIA CUDA installation:

```sh
JAX_ENABLE_X64=true JAX_PLATFORMS=cuda PYTHONPATH=src \
  uv run --offline --project /path/to/gpu-env pytest -q --override-ini addopts=''
JAX_ENABLE_X64=true JAX_PLATFORMS=cuda PYTHONPATH=src \
  uv run --offline --project /path/to/gpu-env scripts/benchmark_response.py \
  --platform gpu --batch 4 --times 4 --sky 256 --freqs 64 --repeats 7 \
  --output gpu-benchmark-results.json
```

Acceptance requires every reference/gradient/transform gate, finite outputs,
recorded GPU device residency, float64/complex128 execution, and synchronized
compile/warm timings. Retain the actual GPU, driver, accelerator plugin and
JAX/JAXlib versions with the report. Installation must follow the official JAX
hardware-specific instructions; this patch does not upgrade a backend.

The BBO wrapper's small regression checks compilation and spectral-index
sensitivity only. They do not validate its forecast physics or its existing
initial-time approximation. `signal/agwb.py` remains outside this repair: it
mixes host FITS/SciPy work, mutable argument objects, data-dependent masks/index
selection, and dynamic grid construction. Those need an agreed mathematical
contract and a separate preparation/kernel boundary before cosmology inference
can be called differentiable. No cosmo-infer integration is included.

Implementation guidance follows the official JAX documentation on
[tracing](https://docs.jax.dev/en/latest/tracing.html),
[asynchronous dispatch](https://docs.jax.dev/en/latest/async_dispatch.html),
[complex differentiation](https://docs.jax.dev/en/latest/advanced-autodiff.html),
and [installation](https://docs.jax.dev/en/latest/installation.html).
The frozen-node phase convention and path limits are from the repository's
response formalism and the separately supplied thesis/theory verification, not
a new inference model.
