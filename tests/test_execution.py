"""Execution regressions; physical conventions follow the frozen-node model."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_gw.detector.orbits import (
    flat_to_matrix_indices,
    flatten_pairs,
    get_receiver_positions,
    get_separations,
    get_vertex_angle,
)
from jax_gw.detector.overlap import unpolarized_cross_overlap
from jax_gw.detector.pixel import get_directional_basis
from jax_gw.detector.response import (
    C_IN_AU_PER_S,
    get_path_response,
    prepare_response_geometry,
    response_from_geometry,
    response_pipe,
    transfer_function,
)
from jax_gw.pipes.N_ell import get_michelson_triplet, get_N_ell_BBO

jax.config.update("jax_enable_x64", True)
L = 4.0 / 149597871.0
PATHS = jnp.array([[0, 1, 0], [0, 2, 0]], dtype=jnp.int32)
THETA = jnp.array([0.0, 0.4, 0.9, 1.7, 2.4, jnp.pi])
PHI = jnp.array([0.0, 0.3, 0.8, 2.1, 4.2, 0.0])
FREQS = jnp.array([0.0, 100.0, 10000.0, 25000.0])
PARAMS = jnp.array([0.21, 0.08, 0.17, 1.03, 0.07])


def model(params):
    """Rotation, log arm length, position, frequency and sky are dynamic."""
    angle, log_length, shift, frequency_scale, theta_shift = params
    angles = angle + jnp.array([0.0, 0.27])
    a = jnp.stack([jnp.cos(angles), jnp.sin(angles), jnp.zeros_like(angles)])
    b = jnp.stack([-jnp.sin(angles), jnp.cos(angles), jnp.zeros_like(angles)])
    orbits = L * jnp.exp(log_length) * jnp.stack([jnp.zeros_like(a), a, b])
    orbits = orbits + L * shift * jnp.array([1.0, -2.0, 0.7])[None, :, None]
    basis = get_directional_basis(THETA + theta_shift, PHI)
    return get_michelson_triplet(orbits, FREQS * frequency_scale, basis, PATHS)[0]


@pytest.mark.parametrize("angle", [0.7, 1.3, 2.1])
def test_vertex_angle_keeps_jit_and_derivative(angle):
    def vertex(a):
        nodes = (
            L
            * jnp.stack(
                [
                    jnp.zeros(3),
                    jnp.array([1.0, 0.0, 0.0]),
                    jnp.stack([jnp.cos(a), jnp.sin(a), jnp.zeros_like(a)]),
                ]
            )[..., None]
        )
        return get_vertex_angle(nodes)

    np.testing.assert_allclose(jax.jit(vertex)(angle), angle, atol=1e-14)
    np.testing.assert_allclose(jax.jit(jax.grad(vertex))(angle), 1.0, atol=1e-14)


@pytest.mark.parametrize("n", [2, 3, 5])
def test_pair_layout_and_broadcast_receivers(n):
    positions = jnp.arange(n * 3 * 2, dtype=jnp.float64).reshape(n, 3, 2)
    pairs = [
        pair for i in range(n) for j in range(i + 1, n) for pair in ((i, j), (j, i))
    ]
    np.testing.assert_array_equal(flat_to_matrix_indices(n), pairs)
    actual = jax.jit(lambda p: flatten_pairs(get_separations(p)))(positions)
    expected = np.stack([(positions[i] - positions[j]).T for i, j in pairs])
    np.testing.assert_array_equal(actual, expected)

    def receiver(p):
        return flatten_pairs(get_receiver_positions(p))

    np.testing.assert_array_equal(
        jax.jit(receiver)(positions), np.stack([positions[i].T for i, j in pairs])
    )
    np.testing.assert_array_equal(
        jax.grad(lambda p: receiver(p).sum())(positions),
        np.full(positions.shape, n - 1),
    )


def test_geometry_does_not_promote_float32():
    p = jnp.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=jnp.float32
    )[..., None]
    assert all(x.dtype == jnp.float32 for x in prepare_response_geometry(p))


def test_prepared_geometry_jit_and_dynamic_paths():
    orbits = (
        L * jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])[..., None]
    )
    sky = get_directional_basis(THETA, PHI)
    geometry = prepare_response_geometry(orbits)
    expected, _ = response_pipe(orbits, FREQS, sky)
    actual, _ = jax.jit(response_from_geometry)(geometry, FREQS, sky)
    np.testing.assert_allclose(actual, expected, atol=1e-18, rtol=1e-13)
    compiled_paths = jax.jit(get_path_response)
    paths, lengths = compiled_paths(PATHS, FREQS, geometry.arm_lengths, actual)
    reversed_paths, reversed_lengths = compiled_paths(
        PATHS[::-1], FREQS, geometry.arm_lengths, actual
    )
    np.testing.assert_allclose(reversed_paths, paths[::-1], atol=1e-18, rtol=1e-13)
    np.testing.assert_array_equal(reversed_lengths, lengths[:, ::-1])


def test_long_wavelength_rotated_michelson_analytic():
    params = PARAMS.at[4].set(0.0)
    actual = jax.jit(model)(params)[:, :, 0, :]
    azimuth = PHI[None, :] - (params[0] + jnp.array([0.0, 0.27]))[:, None]
    expected = jnp.stack(
        [
            0.5 * (1 + jnp.cos(THETA)[None, :] ** 2) * jnp.cos(2 * azimuth),
            -jnp.cos(THETA)[None, :] * jnp.sin(2 * azimuth),
        ],
        axis=-1,
    )
    np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=1e-13)


def test_jit_vmap_response_and_real_loss_gradients():
    params_batch = jnp.stack(
        [PARAMS, PARAMS + jnp.array([0.1, -0.03, 0.2, 0.01, -0.02])]
    )
    eager = jnp.stack([model(p) for p in params_batch])
    np.testing.assert_allclose(
        jax.jit(jax.vmap(model))(params_batch), eager, atol=1e-13, rtol=1e-13
    )
    target = model(PARAMS + jnp.array([0.13, -0.07, 0.03, -0.05, 0.08]))

    # Conjugation is non-holomorphic: differentiate a real scalar likelihood.
    def loss(p):
        delta = model(p) - target
        return jnp.real(jnp.vdot(delta, delta)) / delta.size

    grad = jax.jit(jax.grad(loss))(PARAMS)
    forward = jax.jacfwd(loss)(PARAMS)
    h = 1e-5
    finite = jnp.array(
        [
            (loss(PARAMS.at[i].add(h)) - loss(PARAMS.at[i].add(-h))) / (2 * h)
            for i in range(PARAMS.size)
        ]
    )
    assert np.isfinite(grad).all()
    np.testing.assert_allclose(grad, forward, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(grad, finite, atol=2e-9, rtol=3e-6)
    batched_grad = jax.jit(jax.vmap(jax.grad(loss)))(params_batch)
    np.testing.assert_allclose(
        batched_grad,
        jnp.stack([jax.grad(loss)(p) for p in params_batch]),
        atol=1e-12,
        rtol=1e-12,
    )


def test_translation_phase_derivative_and_overlap_invariance():
    shift_direction = jnp.array([1.0, -2.0, 0.7])
    sky = get_directional_basis(THETA + PARAMS[4], PHI)
    response = model(PARAMS)
    phase_derivative = (
        -2j
        * jnp.pi
        * (FREQS * PARAMS[3])[None, None, :, None]
        * (sky[0] @ shift_direction)[None, :, None, None]
        * L
        / C_IN_AU_PER_S
    )
    tangent = jax.jvp(model, (PARAMS,), (jnp.array([0.0, 0.0, 1.0, 0.0, 0.0]),))[1]
    np.testing.assert_allclose(
        tangent, phase_derivative * response, atol=2e-13, rtol=2e-12
    )

    def real_sum(shift):
        return jnp.real(model(PARAMS.at[2].set(shift))).sum()

    np.testing.assert_allclose(
        jax.grad(real_sum)(PARAMS[2]),
        jnp.real(phase_derivative * response).sum(),
        atol=1e-12,
    )
    translated = model(PARAMS.at[2].add(1.2))
    np.testing.assert_allclose(
        unpolarized_cross_overlap(translated, translated),
        unpolarized_cross_overlap(response, response),
        atol=1e-13,
        rtol=1e-13,
    )


@pytest.mark.parametrize("kx", [1.0, -1.0, 0.0])
def test_transfer_zero_frequency_derivative(kx):
    # sinc form must retain the removable limit and its phase derivative.
    arm = jnp.array([[L, 0.0, 0.0]])
    k = jnp.array([kx, jnp.sqrt(1.0 - kx**2), 0.0])

    def transfer(f):
        return transfer_function(k, jnp.reshape(f, (1,)), arm)[0, 0]

    np.testing.assert_allclose(jax.jit(transfer)(0.0), L / C_IN_AU_PER_S, atol=1e-18)
    expected_derivative = -1j * jnp.pi * (L / C_IN_AU_PER_S) ** 2 * (1.0 - kx)
    np.testing.assert_allclose(
        jax.jvp(transfer, (0.0,), (1.0,))[1], expected_derivative, atol=1e-18
    )


def test_bbo_wrapper_jit_and_spectral_gradient_execution_only():
    # A tiny execution regression, not a physical validation of BBO noise.
    def bbo(alpha):
        return get_N_ell_BBO(
            N_times=1,
            N_freqs=4,
            N_theta=5,
            N_phi=6,
            l_max=2,
            spectral_indices=jnp.reshape(alpha, (1,)),
        )

    eager = bbo(-2.3)
    np.testing.assert_allclose(jax.jit(bbo)(-2.3), eager, rtol=2e-10, atol=0.0)

    # Log avoids hiding small 1e-90-scale quantities behind absolute tolerances.
    def loss(alpha):
        return jnp.log(bbo(alpha)).sum()

    grad = jax.jit(jax.grad(loss))(-2.3)
    h = 1e-5
    finite = (loss(-2.3 + h) - loss(-2.3 - h)) / (2 * h)
    np.testing.assert_allclose(grad, finite, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize(
    "paths",
    [
        [[0, 0]],
        [[3, 0]],
        [[-1, 0]],
        [[0.0, 1.0]],
        [[0]],
    ],
)
def test_host_boundary_rejects_invalid_topology(paths):
    from jax_gw.detector.validation import validate_detector_inputs

    nodes = (
        L * jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])[..., None]
    )
    with pytest.raises(ValueError):
        validate_detector_inputs(nodes, paths)


def test_host_boundary_geometry_and_equal_path_contract():
    from jax_gw.detector.validation import validate_detector_inputs

    nodes = (
        L * jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])[..., None]
    )
    validate_detector_inputs(nodes, PATHS, require_equal_pairs=True)
    with pytest.raises(ValueError, match="nonzero separation"):
        validate_detector_inputs(nodes.at[2].set(nodes[1]), PATHS)
    with pytest.raises(ValueError, match="equal total lengths"):
        validate_detector_inputs(
            nodes.at[2].multiply(2), PATHS, require_equal_pairs=True
        )
    with pytest.raises(ValueError, match="even number"):
        validate_detector_inputs(nodes, PATHS[:1], require_equal_pairs=True)
    with pytest.raises(TypeError, match="host boundary"):
        jax.jit(lambda p: validate_detector_inputs(p, PATHS))(nodes)


@pytest.mark.parametrize("bad_path", [[[0, 0]], [[3, 0]], [[-1, 0]]])
def test_jitted_invalid_paths_cannot_alias_valid_links(bad_path):
    nodes = (
        L * jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])[..., None]
    )
    geometry = prepare_response_geometry(nodes)
    response, _ = response_from_geometry(
        geometry, FREQS, get_directional_basis(THETA, PHI)
    )
    paths, lengths = jax.jit(get_path_response)(
        jnp.array(bad_path), FREQS, geometry.arm_lengths, response
    )
    assert np.isnan(paths).all()
    assert np.isnan(lengths).all()


def test_odd_differential_path_count_is_rejected_under_jit():
    from jax_gw.detector.response import get_pairwise_differential_strain_response

    with pytest.raises(ValueError, match="even number"):
        jax.jit(get_pairwise_differential_strain_response)(
            jnp.zeros((3, 1, 1, 1, 2)), jnp.zeros((1, 3, 3))
        )
