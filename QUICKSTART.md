# Static TDI and full angular Fisher quickstart

From this checkout, create a separate Python 3.12 consumer and install the package:

```sh
uv init --bare --no-workspace --python '==3.12.*' /private/tmp/jax-gw-demo
uv add --project /private/tmp/jax-gw-demo "$PWD"
```

For a wheel installation instead, build a wheel from this checkout and use it as the installation input:

```sh
uv build --wheel --python 3.12 --out-dir /private/tmp/jax-gw-wheel .
uv add --project /private/tmp/jax-gw-demo /private/tmp/jax-gw-wheel/jax_gw-0.0.0-py3-none-any.whl
```

Use a fresh consumer directory if `/private/tmp/jax-gw-demo` already exists. On a machine with cached dependencies, `--offline` can be added to these commands. The wheel contains the library; the example script remains in the source checkout.

Run the deterministic end-to-end example from the checkout:

```sh
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 \
uv run --project /private/tmp/jax-gw-demo "$PWD/examples/lisa_angular_power.py" \
  --fisher-only --jax-check
```

This writes `summary.json` and `arrays.npz` under **`outputs/lisa-angular-fisher`**. The summary labels units, axes, physical inputs, versions and library import paths. The arrays contain native XYZ response `(3,288,97,2)`, shared channel-noise covariance `(97,3,3)`, angular response derivatives `(97,25,3,3)`, and NumPy/optional JAX Fisher matrices `(25,25)`, plus geometry, quadrature and diagnostic arrays.

Fisher-only mode refuses to replace either existing output file. For another run, choose a fresh `--output-dir /private/tmp/my-new-fisher-run`. Omit `--jax-check` to use only the NumPy reference. Without `--fisher-only`, the example retains its existing illustrative posterior behavior and original `outputs/lisa-angular-power` default directory.

The existing fixture uses a frozen unequal-arm triangle, representative primitive spectra, frequencies 0.003–0.04 Hz, 288 sky points, real harmonics through `ell=4`, and one-year exposure. Full XYZ auto/cross covariance information is retained; shared proof-mass noise is not replaced with diagonal channel noise. The JAX comparison changes only the Fisher contraction. Float64 must be enabled before constructing physical arrays.

This is a deterministic usability example, not a moving-detector mission forecast or a source-population likelihood. Its primitive PSDs and geometry are illustrative inputs, not mission defaults. Python 3.12.9 wheel execution is verified; Python 3.9–3.11 were not newly tested. The legacy `jax-cosmo`/`jax_gw.signal.agwb` import path still fails on an undeclared `pkg_resources` dependency in the tested minimal environment. This quickstart uses modern static/angular modules that avoid that path; it does not establish that the legacy stack is repaired.

Conventions and source: [static TDI](STATIC_TDI.md), [stationary full-channel inference](STATIONARY_ANGULAR_INFERENCE.md), [optional JAX contraction](STATIONARY_ANGULAR_JAX.md), [this example](examples/lisa_angular_power.py), [static TDI-only example](examples/static_tdi_michelson.py), and [synthetic JAX example](examples/stationary_angular_jax.py).
