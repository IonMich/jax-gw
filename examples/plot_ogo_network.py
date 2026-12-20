"""Render retained OGO full-network results; matplotlib only, no JAX run."""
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
    blue, orange, gray = "#126777", "#b04c2d", "#6c7480"
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8), layout="constrained")
    ax = axs[0, 0]
    ax.loglog(f, data["s5_asd"], color=gray, ls=":", label="S5 alone")
    ax.loglog(f, data["network_asd"], color=blue, lw=2, label="Full correlated S1–S7")
    ax.loglog(
        f,
        data["paper_approximation_asd"],
        color=orange,
        ls="--",
        label="Paper approximation: S5 / √12",
    )
    ax.set(
        title="Sky- and polarization-averaged strain sensitivity",
        ylabel="Strain ASD [Hz⁻½]",
    )
    ax.legend(fontsize=8)
    ax = axs[0, 1]
    ax.semilogx(f, data["exact_over_approximation"], color=blue, lw=2)
    ax.axhline(1, color=gray, ls=":")
    ax.axhline(
        np.sqrt(12 / 7.5),
        color=orange,
        ls="--",
        label="Low-frequency numerical value ≈ 1.265",
    )
    ax.set(
        title="The channel-count approximation is optimistic",
        ylabel="Full / approximate strain ASD",
        ylim=(0.9, 2.15),
    )
    ax.legend(fontsize=8)
    ax = axs[1, 0]
    singular = data["singular_values"]
    normalized = singular / singular[:, :1]
    for i in range(7):
        ax.loglog(
            f,
            np.maximum(normalized[:, i], 1e-17),
            color=blue if i < 4 else gray,
            alpha=0.9 if i < 4 else 0.55,
            label="Four retained directions"
            if i == 0
            else ("Three dependent rows" if i == 4 else None),
        )
    ax.axhline(1e-10, color=orange, ls="--", label="Relative SVD cutoff")
    ax.set(
        title="Seven written combinations span four directions",
        ylabel="Channel singular value / largest",
    )
    ax.legend(fontsize=8)
    ax = axs[1, 1]
    # Eigenvalues of the noise-whitened sky signal Gram are independent of
    # the arbitrary orthonormal channel basis. Keep only the four noise modes.
    eigen = []
    for noise, signal in zip(data["channel_covariance"], data["channel_signal_gram"]):
        values, vectors = np.linalg.eigh(noise)
        keep = values > values[-1] * 1e-10
        w = vectors[:, keep].conj().T / np.sqrt(values[keep])[:, None]
        info = w @ signal @ w.conj().T
        eigen.append(
            np.maximum(np.linalg.eigvalsh((info + info.conj().T) / 2), 0)[::-1]
        )
    eigen = np.array(eigen)
    np.testing.assert_allclose(
        eigen.sum(axis=1), data["information"], rtol=1e-9, atol=0
    )
    fractions = eigen / eigen.sum(axis=1)[:, None]
    ax.stackplot(
        f,
        fractions.T,
        labels=["Mode1", "Mode2", "Mode3", "Mode4"],
        colors=["#126777", "#5096a1", "#dcaf67", "#b04c2d"],
        alpha=0.9,
    )
    ax.set_xscale("log")
    ax.set(
        title="Independent modes contribute unequal information",
        ylabel="Fraction of averaged information",
        ylim=(0, 1),
    )
    ax.legend(fontsize=8, ncol=2, loc="lower left")
    for ax in axs.flat:
        ax.set_xlabel("Frequency [Hz]")
        ax.grid(True, alpha=0.16)
    fig.suptitle("OGO: sensitivity from the complete channel covariance", fontsize=16)
    fig.supxlabel(
        "Frozen 1414 km octahedron · Eq.14 GW response · Eq.9/11 shot-noise convention · 97 sampled frequencies",
        fontsize=9,
    )
    fig.savefig(args.output_dir / "ogo-network.png", dpi=160)
    fig.savefig(args.output_dir / "ogo-network.svg")
    plt.close(fig)


if __name__ == "__main__":
    main()
