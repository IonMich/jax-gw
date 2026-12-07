"""Plot the frozen Michelson geometry used in the README.

Run with the README's external uv environment, for example:

    uv run --project ../jax-gw-demo examples/michelson_frequency_response.py

The plot shows the magnitude of the dimensionless response to unit cross
polarization, not a detector noise curve or strain sensitivity.
"""

from argparse import ArgumentParser
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from jax_gw.detector.orbits import flatten_pairs, get_arm_lengths, get_separations
from jax_gw.detector.pixel import get_directional_basis
from jax_gw.detector.response import (
    get_differential_strain_response,
    get_path_response,
    response_pipe,
)


def calculate_response() -> tuple[np.ndarray, np.ndarray]:
    """Return frequency and polarization response for the README geometry."""
    frequencies_hz = jnp.linspace(0.0, 0.15, 601)
    sky_basis = get_directional_basis(
        ecl_theta=jnp.array([jnp.pi / 3]),
        ecl_phi=jnp.array([jnp.pi / 4]),
    )

    arm_length_au = 2.5e9 / 149_597_870_700
    positions_au = jnp.array(
        [[0.0, 0.0, 0.0], [arm_length_au, 0.0, 0.0], [0.0, arm_length_au, 0.0]]
    )[:, :, None]
    link_response, _ = response_pipe(positions_au, frequencies_hz, sky_basis)

    arm_lengths_au = get_arm_lengths(flatten_pairs(get_separations(positions_au)))
    paths = jnp.array([[0, 1, 0], [0, 2, 0]])
    path_response, cumulative_length_au = get_path_response(
        paths, frequencies_hz, arm_lengths_au, link_response
    )
    if not bool(
        jnp.allclose(cumulative_length_au[:, 0, -1], cumulative_length_au[:, 1, -1])
    ):
        raise ValueError("The two paths must have equal round-trip length")
    response = get_differential_strain_response(
        path_response, 0, 1, cumulative_length_au
    )
    if response.shape != (1, 1, frequencies_hz.size, 2):
        raise ValueError(f"Unexpected response shape: {response.shape}")
    if not bool(jnp.all(jnp.isfinite(response))):
        raise ValueError("The response contains non-finite values")

    # For equal x/y arms and this sky position, the long-wavelength antenna
    # factors give R_plus(0) = 0 and R_cross(0) = -1/2.
    zero_frequency_response = np.asarray(response[0, 0, 0])
    np.testing.assert_allclose(zero_frequency_response, [0.0, -0.5], atol=1e-13)
    return np.asarray(frequencies_hz), np.asarray(response[0, 0])


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "docs/assets/michelson-frequency-response.png",
        help="PNG output path (default: docs/assets/michelson-frequency-response.png)",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        help="Optionally save the full complex plus and cross responses as CSV",
    )
    args = parser.parse_args()

    frequencies_hz, response = calculate_response()
    cross_magnitude = np.abs(response[:, 1])

    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(
            args.csv,
            np.column_stack(
                (
                    frequencies_hz,
                    response[:, 0].real,
                    response[:, 0].imag,
                    response[:, 1].real,
                    response[:, 1].imag,
                )
            ),
            delimiter=",",
            header="frequency_hz,R_plus_real,R_plus_imag,R_cross_real,R_cross_imag",
            comments="",
            fmt="%.17g",
        )
        print(f"Saved {args.csv}")

    fig, ax = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
    ax.plot(
        frequencies_hz,
        cross_magnitude,
        color="#1763a6",
        linewidth=2.2,
        label=r"$|R_\times(f)|$",
    )
    ax.axhline(
        0.5,
        color="#667085",
        linewidth=1.5,
        linestyle="--",
        label="Long-wavelength limit: 0.5",
    )
    ax.set(
        title="Frozen Michelson response · 2.5 × 10⁹ m arms",
        xlabel="Frequency (Hz)",
        ylabel="Cross-polarization response magnitude",
        xlim=(0.0, 0.15),
        ylim=(0.0, None),
    )
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, metadata={"Software": "JAX GW example"})
    plt.close(fig)
    print(f"Saved {args.output}")
    print(f"R_plus(0)={response[0, 0].real:.3g}, R_cross(0)={response[0, 1].real:.3g}")


if __name__ == "__main__":
    main()
