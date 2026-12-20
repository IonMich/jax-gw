# Independent detector verification

This reusable suite checks the frozen-node detector response against an independent NumPy null-ray integral and analytic limits. It imports this checkout by default and never edits the source. The mathematical contract and source attributions are in [DERIVATION.md](DERIVATION.md); JAX execution and precision requirements are in [EXECUTION.md](../EXECUTION.md).

Run from the repository root:

```sh
uv run --python 3.12 --locked --project verification verification/run_reference.py
uv run --python 3.12 --locked --project verification verification/contract_probes.py
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu PYTHONPATH=src \
  uv run --python 3.12 --locked --project verification pytest tests -q --override-ini addopts=''
```

`uv.lock` pins the small detector-only environment; the first run downloads missing dependencies. This locked environment uses Python 3.12 for source verification; the installable package separately retains Python 3.9 (`==3.9.*` in `setup.cfg`). The commands above do not install the package into Python 3.12. No editable installation or cosmological dependencies are needed because the scripts explicitly select the source checkout. The test command selects it through `PYTHONPATH`. Set `JAX_PLATFORMS=cpu` explicitly if your shell already selects another backend; otherwise the scripts default to CPU. Both scripts enable x64 before creating JAX arrays.

The default reports are `work/verification/physics-results.json` and `work/verification/contract-results.json`, under the repository root. Generated reports and the local virtual environment are ignored by Git. To check a different checkout or preserve multiple runs, pass explicit paths:

```sh
uv run --python 3.12 --locked --project verification verification/run_reference.py \
  --source-root /absolute/path/to/jax-gw \
  --result-file /absolute/path/to/physics-results.json
uv run --python 3.12 --locked --project verification verification/contract_probes.py \
  --source-root /absolute/path/to/jax-gw \
  --result-file /absolute/path/to/contract-results.json
```

The physics report records 32 comparisons, individual tolerances and errors, source revision and hashes, dirty state, environment, device and precision. A failed comparison or a source-file change during the run gives a nonzero exit status. Results describe the recorded revision, not an untested later checkout.

Contract probes are diagnostic: inspect their JSON, rather than interpreting their exit code as a correctness gate. The repaired host validator should reject six invalid cases (self edge, out-of-range or negative node, coincident nodes, odd pair count and unequal total lengths) and accept the unequal-arm/equal-total TDI control. Raw-kernel behavior is recorded separately: invalid labels and self edges produce NaNs, odd pair counts raise, and unequal totals still use mean-length normalization. Use the explicit host validator for external input; it does not prove a shared receiver or a physically meaningful observable.

`reference.py` imports only NumPy and constructs expected values without production antenna, transfer, indexing or delay functions. It integrates the plane wave along each physical segment with 64-point Gauss–Legendre quadrature; a separate 128-point check measures convergence. `run_reference.py` adapts chronological physical paths to the API's reverse order and compares timing/strain responses, symmetries, finite-frequency phase/nulls, DC limits and static delay composition. Report axes are `(path, epoch, frequency, sky, polarization)`; production path axes are `(path, epoch, sky, frequency, polarization)`.

The oracle was copied unchanged from the independently reviewed theory suite. Integration changes only make the command-line defaults portable and create missing report directories. The diagnostic named `unequal_path_lengths_are_silently_averaged` concerns the raw kernel; its `missing_contract_guard` label does not imply that the separate host validator is absent.

The scope is first-order TT plane-wave timing/strain response for fixed node snapshots, using synthetic geometry converted from light-seconds with the library's rounded AU/s constant. These checks do not reproduce the thesis plot or establish moving-endpoint, laser-noise, full TDI, cosmological, inference or GPU correctness. Execution tests independently exercise JIT, batching and derivatives; no performance claim follows from passing them.
