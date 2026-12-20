"""Render retained OGO Y1 arrays (requires matplotlib; no JAX execution)."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    data = np.load(args.output_dir / "arrays.npz")
    f = data["frequency_hz"]
    response = np.linalg.norm(data["response_Y1"][0, 0], axis=-1)
    noise = np.sqrt(data["shot_noise_Y1"])
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.2), layout="constrained")
    color, warning = "#176979", "#bf6730"
    ax = axs[0, 0]
    ax.loglog(f, response, color=color, label="Y1 polarization norm")
    low = f < f[0] * 8
    ax.loglog(
        f[low],
        response[0] * (f[low] / f[0]) ** 3,
        "--",
        color=warning,
        label="low-frequency f³ reference",
    )
    ax.set(
        ylabel="Fractional frequency / metric amplitude",
        title="Gravitational-wave response survives",
    )
    ax.legend(fontsize=8)
    ax = axs[0, 1]
    ax.loglog(f, noise, color=color, label="computed Y1 shot ASD")
    ax.loglog(
        f,
        4 * np.sqrt(data["primitive_fractional_frequency_psd"]),
        "--",
        color=warning,
        label="4 × single-link ASD",
    )
    ax.set(
        ylabel="Fractional-frequency ASD [Hz⁻½]",
        title="Sixteen independent shot-noise contributions",
    )
    ax.legend(fontsize=8)
    ax = axs[1, 0]
    for key, label, style in [
        ("laser_transfer", "laser residual", "-"),
        ("motion_transfer", "endpoint-motion residual", "--"),
        ("wrong_delay_laser_transfer", "one missing delay", ":"),
    ]:
        values = np.max(np.abs(data[key]), axis=(1, 2))
        ax.loglog(f, np.maximum(values, 1e-17), style, label=label)
    ax.set(
        ylabel="Maximum primitive transfer magnitude",
        title="Noise cancels; a missing delay breaks cancellation",
    )
    ax.legend(fontsize=8)
    ax.text(0.02, 0.03, "Display floor: 10⁻¹⁷", transform=ax.transAxes, fontsize=8)
    ax = axs[1, 1]
    ax.loglog(f, noise / response, color=color)
    ax.set(
        ylabel="Shot ASD / polarization norm [Hz⁻½]",
        title="Response-normalized noise for this direction",
    )
    for ax in axs.flat:
        ax.set_xlabel("Frequency [Hz]")
        ax.grid(True, which="major", alpha=0.18)
    fig.suptitle("Frozen OGO Y1 · published observable reproduced", fontsize=16)
    fig.supxlabel(
        "Single direction · illustrative white timing shot noise · no full-network or mission forecast",
        fontsize=10,
    )
    fig.savefig(args.output_dir / "ogo-y1.png", dpi=160)
    fig.savefig(args.output_dir / "ogo-y1.svg")
    plt.close(fig)


if __name__ == "__main__":
    main()
