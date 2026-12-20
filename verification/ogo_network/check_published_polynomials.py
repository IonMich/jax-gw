"""Exact arithmetic audit of the transcribed OGO polynomials.

Run from the repository root with JAX_ENABLE_X64=1 and PYTHONPATH=src:
    uv run verification/ogo_network/check_published_polynomials.py --output result.json

The integer incidence below is independent of link_model. Multiplying the
octahedron's unit direction by sqrt(2) makes every component integral without
altering its null space. Thus all delay-polynomial cancellation checks are exact.
The shot identities use integer autocorrelation, also avoiding Fourier rounding.
"""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from jax_gw.detector import ogo_channels


PAPER_ORDER = (
    "BA",
    "EA",
    "CA",
    "FA",
    "BD",
    "ED",
    "CD",
    "FD",
    "AB",
    "DB",
    "CB",
    "FB",
    "AE",
    "DE",
    "CE",
    "FE",
    "AC",
    "DC",
    "BC",
    "EC",
    "AF",
    "DF",
    "BF",
    "EF",
)
EXPECTED_SHOT_COSINES = np.array(
    [
        [36, 8, 12, 0],
        [40, 0, 0, 0],
        [24, -12, 0, 0],
        [96, -52, 24, 0],
        [36, -8, 12, 0],
        [180, -24, 68, 0],
        [24, 12, 0, 0],
    ],
    dtype=np.int64,
)


def independent_nuisance_polynomials():
    vertices = np.array(
        [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [-1, 0, 0],
            [0, -1, 0],
            [0, 0, -1],
        ],
        dtype=np.int64,
    )
    matrix = np.zeros((24, 24, 2), dtype=np.int64)
    for link, pair in enumerate(PAPER_ORDER):
        emitter, receiver = ("ABCDEF".index(label) for label in pair)
        direction = vertices[receiver] - vertices[emitter]
        matrix[link, emitter, 1] = 1
        matrix[link, receiver, 0] = -1
        matrix[link, 6 + 3 * emitter : 9 + 3 * emitter, 1] = direction
        matrix[link, 6 + 3 * receiver : 9 + 3 * receiver, 0] = -direction
    return matrix


def exact_rank(values):
    matrix = [[Fraction(int(value)) for value in row] for row in values]
    rank = 0
    for column in range(len(matrix[0])):
        pivot = next((i for i in range(rank, len(matrix)) if matrix[i][column]), None)
        if pivot is None:
            continue
        matrix[rank], matrix[pivot] = matrix[pivot], matrix[rank]
        value = matrix[rank][column]
        matrix[rank] = [entry / value for entry in matrix[rank]]
        for row in range(len(matrix)):
            if row != rank and matrix[row][column]:
                value = matrix[row][column]
                matrix[row] = [x - value * y for x, y in zip(matrix[row], matrix[rank])]
        rank += 1
        if rank == len(matrix):
            break
    return rank


def check_published_polynomials():
    assert ogo_channels.PAPER_LINKS == PAPER_ORDER
    nuisance = independent_nuisance_polynomials()
    checks = {}
    for family, polynomials in (
        ("S", ogo_channels.S_POLYNOMIALS),
        ("Y", ogo_channels.Y_POLYNOMIALS),
    ):
        product = np.zeros((len(polynomials), 24, 5), dtype=np.int64)
        for i in range(4):
            for j in range(2):
                product[:, :, i + j] += polynomials[:, :, i] @ nuisance[:, :, j]
        assert np.all(product == 0), f"{family} fails exact noise cancellation"
        cosine_coefficients = np.array(
            [
                np.sum(
                    polynomials[:, :, : 4 - degree] * polynomials[:, :, degree:],
                    axis=(1, 2),
                )
                for degree in range(4)
            ]
        ).T * np.array([1, 2, 2, 2])
        expected = (
            EXPECTED_SHOT_COSINES if family == "S" else np.tile([16, 0, 0, 0], (3, 1))
        )
        np.testing.assert_array_equal(cosine_coefficients, expected)
        checks[family] = {
            "integer_cancellation_residual": int(np.max(np.abs(product))),
            "raw_shot_cosine_coefficients": cosine_coefficients.tolist(),
        }

    checks["exact_ranks"] = []
    for delay, expected_primitive in [(-1, 17), (1, 17), (2, 20)]:
        powers = delay ** np.arange(4)
        s = ogo_channels.S_POLYNOMIALS @ powers
        y = ogo_channels.Y_POLYNOMIALS @ powers
        b = nuisance[:, :, 0] + delay * nuisance[:, :, 1]
        ranks = [exact_rank(s), exact_rank(np.concatenate((s, y))), exact_rank(b)]
        assert ranks == [4, 4, expected_primitive]
        checks["exact_ranks"].append(
            {
                "delay": delay,
                "S_rank": ranks[0],
                "S_and_Y_rank": ranks[1],
                "primitive_rank": ranks[2],
                "primitive_nullity": 24 - ranks[2],
            }
        )
    return {
        "source": "https://arxiv.org/pdf/1306.3865v2",
        "source_equations": ["4", "6a-c", "8a-g", "9a-g"],
        "arithmetic": "integer polynomial convolution and Fraction Gaussian elimination",
        "shot_convention": "raw |G|^2; multiply by (2*pi*f*tau)^2 for paper Eq9",
        "rank_limitation": "D=2 is an exact generic example, not a physical Fourier delay; D=+/-1 are physical special bins",
        "checks": checks,
    }


def test_exact_polynomial_cancellation_and_shot_identities():
    check_published_polynomials()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    result = check_published_polynomials()
    serialized = json.dumps(result, indent=2) + "\n"
    if arguments.output is not None:
        arguments.output.write_text(serialized)
    print(serialized, end="")
