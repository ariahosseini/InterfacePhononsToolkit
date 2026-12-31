"""Films, wires and spheres: closed forms against numerical integration, limits and the ray tracing"""

import numpy as np
import pytest
from scipy.special import expn

from interfacephonons.confined_conductivity import (
    casimir_length,
    film_cross_plane,
    film_in_plane,
    film_in_plane_acf,
    sphere,
    stack_cross_plane,
    wire_circular,
    wire_rectangular,
)
from interfacephonons.phonon_ensemble import simulate_ensemble
from interfacephonons.scattering_limits import wall_conductivity

KN = np.array([0.03, 0.3, 1, 3, 30])


def quadrature(num=200):
    nodes, weights = np.polynomial.legendre.leggauss(num)
    return (nodes + 1) / 2, weights / 2


def black_film(kn, num=200):
    """Exact heat flux between black walls over the diffusive one, from the integral equation for the energy density"""
    size = 1 / kn
    u = np.linspace(0, 1, num + 1)
    x = size * (u - np.sin(2 * np.pi * u) / (2 * np.pi))  # Dense at the walls
    low, high, step = x[:-1], x[1:], np.diff(x)
    matrix = np.zeros((num + 1, num + 1))
    for i, xi in enumerate(x):  # The density is linear between the points, and E1 is integrated exactly
        below = high <= xi
        e2, e3 = expn(2, abs(xi - x)), expn(3, abs(xi - x))
        whole = np.where(below, e2[1:] - e2[:-1], e2[:-1] - e2[1:])
        slope = np.where(below, step * e2[1:] - e3[1:] + e3[:-1], -step * e2[1:] + e3[:-1] - e3[1:]) / step
        matrix[i, 1:] += slope
        matrix[i, :-1] += whole - slope
    density = np.linalg.solve(np.eye(num + 1) - matrix / 2, expn(2, x) / 2)
    whole = expn(3, low) - expn(3, high)
    slope = (-step * expn(3, high) + expn(4, low) - expn(4, high)) / step
    flux = 1 - 2 * np.sum(density[:-1] * (whole - slope) + density[1:] * slope)
    return 3 / 4 * size * flux


def test_film_agrees_with_diffuse_walls_of_the_ray_tracing_model():
    """Transport along closed walls that emit by the cosine law. The code in scattering_limits is independent"""
    expected = [wall_conductivity(kn, 1, 'cosine')[1] for kn in KN]
    assert film_in_plane(KN, 1) == pytest.approx(expected, rel=1e-5)


def test_film_conductivity_agrees_with_ray_tracing():
    run = simulate_ensemble('DiffWall', 1.0, 1.0, 1.0, alpha=1.0, num_phonons=20000, rng=3, time_step=0.5)
    assert 3 * run.kappa[1] == pytest.approx(film_in_plane(1, 1), abs=4 * 3 * run.kappa_se[1])


def test_film_autocorrelation_against_random_flights():
    rng = np.random.default_rng(2)
    height, mu = rng.random((2, 400000))
    for time in (0, 0.2, 0.8, 3):
        inside = height + mu * 1.5 * time < 1
        expected = 1.5 * np.exp(-time) * np.mean((1 - mu**2) * inside)
        assert film_in_plane_acf(time, 1.5, 1) == pytest.approx(expected, rel=0.01)


@pytest.mark.parametrize('kn', [0.1, 1, 20])
def test_film_autocorrelation_integrates_to_the_conductivity(kn):
    time, weights = quadrature(2000)
    assert np.sum(weights * 40 * film_in_plane_acf(40 * time, kn, 1)) == pytest.approx(film_in_plane(kn, 1), rel=1e-5)


def test_circular_wire_is_the_triple_integral():
    """M Eq. 42, with points in the cross section and not chords"""
    rho, w_rho = quadrature(120)
    phi = (np.arange(200) + 0.5) * np.pi / 200
    theta, w_theta = quadrature(120)
    w_theta, theta = w_theta * 3 * theta**2 * np.pi / 2, theta**3 * np.pi / 2
    distance = np.sqrt(1 - (rho[:, None] * np.sin(phi))**2) - rho[:, None] * np.cos(phi)
    for kn in (0.3, 1, 10, 100):
        flight = 1 - np.exp(-distance[:, :, None] / (kn * np.sin(theta)))
        expected = 3 * np.einsum('i,k,ijk->', 2 * rho * w_rho, w_theta * np.sin(theta) * np.cos(theta)**2, flight) / 200
        assert wire_circular(kn, 2) == pytest.approx(expected, rel=1e-4)  # mfp = kn, radius 1


def test_circular_wire_limits_and_joint():
    assert (1 - wire_circular(1e-3, 1)) / 1e-3 == pytest.approx(3 / 4, rel=1e-5)
    assert wire_circular(1e6, 1) * 1e6 == pytest.approx(1, rel=1e-4)
    assert wire_circular(1 / 40 * (1 - 1e-9), 1) == pytest.approx(wire_circular(1 / 40 * (1 + 1e-9), 1), abs=1e-10)


def test_rectangular_wire_is_the_manuscript_result():
    """M Eqs. 37 to 39"""
    nodes, weights = quadrature()
    for kw, kh in ((0.1, 0.1), (1, 0.3), (0.3, 1), (5, 5)):
        split = np.arctan(kw / kh)
        theta = np.pi / 2 * nodes[:, None]
        s, c = np.sin(theta), np.cos(theta)
        phi = split * nodes
        eta = -3 * s**2 * c**2 * np.exp(-1 / (s * np.cos(phi) * kw)) \
            * (kh * (s * kw * np.sin(2 * phi) + np.sin(phi)) - kw * np.cos(phi))
        integral = np.pi / 2 * split * weights @ eta @ weights
        phi = split + (np.pi / 2 - split) * nodes
        eta = 3 * s**3 * c**2 * np.sin(phi) * np.exp(-1 / (s * np.sin(phi) * kh)) \
            * ((kh - kw / np.tan(phi)) / s - 2 * kh * kw * np.cos(phi))
        integral += np.pi / 2 * (np.pi / 2 - split) * weights @ eta @ weights
        expected = 1 - 3 / 8 * (kw + kh) + 4 * kh * kw / (5 * np.pi) + 2 / np.pi * integral
        assert wire_rectangular(1, 1 / kw, 1 / kh) == pytest.approx(expected, rel=1e-6)


def test_rectangular_wire_limits():
    assert wire_rectangular(KN, 1, 1e7) == pytest.approx(film_in_plane(KN, 1), rel=1e-4)
    assert wire_rectangular(KN, 1, 3) == pytest.approx(wire_rectangular(KN, 3, 1), rel=1e-9)
    assert wire_rectangular(1e6, 1, 3) * 1e6 == pytest.approx(casimir_length(1, 3), rel=1e-4)


def test_casimir_length_and_equivalent_circular_wire():
    points = np.random.default_rng(1).random((2, 2, 400000))
    inverse = 1 / np.hypot(points[0, 0] - points[1, 0], 2 * (points[0, 1] - points[1, 1]))
    assert casimir_length(1, 2) == pytest.approx(3 / 8 * 2 * inverse.mean(), rel=0.01)
    mfp = np.logspace(-2, 3, 41)
    for height, error in ((1, 0.011), (2, 0.024), (3, 0.043)):
        ratio = wire_circular(mfp, casimir_length(1, height)) / wire_rectangular(mfp, 1, height)
        assert np.abs(ratio - 1).max() < error


def test_cross_plane_film_against_the_transport_equation():
    kn = np.logspace(-1.5, 2, 15)
    exact = np.array([black_film(value) for value in kn])
    assert film_cross_plane(kn, 1) == pytest.approx(exact, rel=0.003)
    assert np.abs(1 / (1 + 4 / 3 * kn) / exact - 1).max() > 0.03  # M Eq. 28


def test_cross_plane_contacts_and_planes():
    # Each contact adds the resistance 4/(C v) (1/T - 1)
    assert 1 / film_cross_plane(KN, 1, 0.4) - 1 / film_cross_plane(KN, 1) == pytest.approx(4 / 3 * KN * 2 * 1.5)
    assert film_cross_plane(KN, 1, 0) == pytest.approx(0)
    assert stack_cross_plane(KN, 1, 1) == pytest.approx(0)
    assert stack_cross_plane(KN, 1, 0) == pytest.approx(1)
    # Without scattering in the crystal, mirror planes agree with the exact result for the ray tracing model
    assert stack_cross_plane(1e4, 1, 0.3) == pytest.approx(wall_conductivity(1e4, 0.3, 'specular')[0], rel=1e-3)


def walk_through_planes(kn, reflection, mirror, num, duration, rng):
    """Conductivity over the bulk, and its standard error, of phonons that are emitted again where they scatter"""
    size = 1 / kn  # Lengths in mean free paths and times in lifetimes
    start = rng.random(num) * size
    x, mu, cell = start.copy(), rng.uniform(-1, 1, num), np.zeros(num)
    clock, free = np.full(num, float(duration)), rng.exponential(size=num)
    moving = np.arange(num)
    while len(moving):
        i = moving
        wall = np.where(mu[i] > 0, size - x[i], x[i]) / np.abs(mu[i])
        step = np.minimum(np.minimum(wall, free[i]), clock[i])
        x[i] += mu[i] * step
        clock[i] -= step
        free[i] -= step
        inside, side = i[(step < wall) & (free[i] <= 0)], np.sign(mu[i])
        back = (step == wall) & (rng.random(len(i)) < reflection)
        through = (step == wall) & ~back
        x[i[step == wall]] = np.where(side > 0, size, 0)[step == wall]
        x[i[through]] = np.where(side > 0, 0, size)[through]
        cell[i[through]] += side[through]
        mu[i[back]] = -mu[i[back]] if mirror else -side[back] * np.sqrt(rng.random(back.sum()))
        mu[inside], free[inside] = rng.uniform(-1, 1, len(inside)), rng.exponential(size=len(inside))
        moving = i[clock[i] > 0]
    squared = 1.5 * (x + cell * size - start)**2 / duration
    return squared.mean(), squared.std() / np.sqrt(num)


@pytest.mark.parametrize('mirror', [True, False])
def test_planes_against_phonons_that_are_emitted_again(mirror):
    """Without this emission, as in the published ray tracing model, more heat passes"""
    value, error = walk_through_planes(1, 0.9, mirror, 5000, 150, np.random.default_rng(4))
    assert stack_cross_plane(1, 1, 0.9) == pytest.approx(value, abs=0.05 * value + 3 * error)
    reflection = 'specular' if mirror else 'cosine'
    assert wall_conductivity(1, 0.9, reflection)[0] == pytest.approx(value, abs=4 * error)
    assert wall_conductivity(1, 0.9, reflection, re_emission=False)[0] > 2 * value


def test_sphere_against_random_flights():
    rng = np.random.default_rng(5)
    r, u = rng.random(400000)**(1 / 3), rng.uniform(-1, 1, 400000)
    distance = np.sqrt(1 - r**2 * (1 - u**2)) - r * u
    for mfp in (0.3, 3, 30):
        assert sphere(mfp, 2) == pytest.approx(np.mean(1 - np.exp(-distance / mfp)), rel=0.005)
    assert sphere(4 * (1 - 1e-9), 2) == pytest.approx(sphere(4 * (1 + 1e-9), 2), rel=1e-8)
    assert sphere(1e6, 1) * 1e6 == pytest.approx(3 / 8, rel=1e-5)


def test_short_paths_follow_the_surface():
    """1 - S = (3/16) mfp/volume times the integral of 1 + n_z^2 over the surface, n_z along the heat flow"""
    mfp = 1e-3
    assert 1 - film_in_plane(mfp, 1) == pytest.approx(3 / 16 * mfp * 2, rel=1e-3)
    assert 1 - wire_circular(mfp, 1) == pytest.approx(3 / 16 * mfp * 4, rel=1e-3)
    assert 1 - wire_rectangular(mfp, 1, 2) == pytest.approx(3 / 16 * mfp * 3, rel=1e-3)
    assert 1 - sphere(mfp, 1) == pytest.approx(3 / 16 * mfp * 6 * 4 / 3, rel=1e-3)


def test_specularity():
    mu, weights = quadrature(400)
    for p in (0.3, 0.9):
        decay = np.exp(-1 / (KN[:, None] * mu))
        expected = 1 - 1.5 * (1 - p) * KN * np.sum(weights * (mu - mu**3) * (1 - decay) / (1 - p * decay), axis=1)
        assert film_in_plane(KN, 1, p) == pytest.approx(expected, rel=1e-5)
        assert wire_circular(1e6, 1, p) * 1e6 == pytest.approx((1 + p) / (1 - p), rel=0.01)
    assert film_in_plane(KN, 1, np.array([0, 1, 0, 1, 0])) == pytest.approx(
        np.where([True, False, True, False, True], film_in_plane(KN, 1), 1))


@pytest.mark.parametrize('function, sizes', [
    (film_in_plane, (1,)), (film_cross_plane, (1,)), (wire_circular, (1,)), (wire_rectangular, (1, 2)), (sphere, (1,))])
def test_every_shape(function, sizes):
    mfp = np.concatenate([[0], np.logspace(-6, 6, 60)])
    value = function(mfp, *sizes)
    assert value[0] == pytest.approx(1, abs=1e-12)
    assert np.all(np.diff(value) <= 1e-9) and np.all(value > 0)
    assert np.ndim(function(1.0, *sizes)) == 0
    with pytest.raises(ValueError):
        function(-1, *sizes)
    with pytest.raises(ValueError):
        function(1, *([0]*len(sizes)))


def test_fractions_are_checked():
    for call in (lambda: film_in_plane(1, 1, 1.1), lambda: film_cross_plane(1, 1, -0.1),
                 lambda: stack_cross_plane(1, 1, 2)):
        with pytest.raises(ValueError):
            call()
