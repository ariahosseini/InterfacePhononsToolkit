"""Holes, absorbing layers and the energy budget of a scattered packet, against counts, closed forms and a chain"""

import numpy as np
import pytest

from interfacephonons.hole_scattering import absorbing_layers, cut_holes, dwell_time, energy_budget, ray_shares

A = 4.32


def zincblende(cells):
    corner = np.stack(np.meshgrid(*[range(n) for n in cells], indexing='ij'), -1).reshape(-1, 3)
    sites = np.array([[0, 0, 0], [0, 2, 2], [2, 0, 2], [2, 2, 0]])[:, None] + np.array([[0, 0, 0], [1, 1, 1]])

    return A * (corner[:, None] + sites.reshape(-1, 3) / 4).reshape(-1, 3), A * np.array(cells)


def test_holes_have_the_volume_of_the_cylinders_and_no_loose_atoms():
    positions, box = zincblende([20, 2, 30])
    centers = np.array([[0.0, 0.0], [10 * A, 15 * A]])  # The first one crosses the corner of the box
    kept = cut_holes(positions, box, centers, 16.0)
    volume = np.prod(box) / len(positions)
    assert np.sum(~kept) * volume == pytest.approx(2 * np.pi * 16 ** 2 * box[1], rel=0.05)
    away = positions[:, [0, 2]] - centers[:, None]
    away -= box[[0, 2]] * np.round(away / box[[0, 2]])
    assert not np.any(kept & (np.linalg.norm(away, axis=-1).min(axis=0) < 16))
    # Both holes are the same, although one crosses the boundary
    assert np.sum(~kept) == 2 * np.sum(~cut_holes(positions, box, centers[:1], 16.0))
    left = positions[kept]
    gap = left[:, None] - left[None]
    gap -= box * np.round(gap / box)
    neighbours = np.sum(np.linalg.norm(gap, axis=2) < 2.2, axis=1) - 1
    assert neighbours.min() == 2 and neighbours.max() == 4


def test_nothing_is_cut_without_holes():
    positions, box = zincblende([3, 3, 3])
    assert cut_holes(positions, box, np.empty((0, 2)), 16.0).all()


def test_layer_takes_the_wanted_share():
    """The energy of a wave falls by exp(-integral of g / speed)"""
    z = np.linspace(0, 100, 100001)
    points = np.column_stack([np.full_like(z, 50), np.zeros_like(z), z])
    rate = absorbing_layers(points, np.array([100.0, 1.0, 100.0]), 40.0, 120.0, passes=5)
    assert np.trapezoid(rate[z >= 50], z[z >= 50]) / 120 == pytest.approx(5, rel=1e-6)
    assert np.all(rate[(z >= 40) & (z <= 60)] == 0)
    assert rate == pytest.approx(rate[::-1], abs=1e-9)
    corner = absorbing_layers(np.array([[0.0, 0, 0]]), np.array([100.0, 1.0, 100.0]), 40.0, 120.0)
    assert corner == pytest.approx(2 * 4 * 12 * 120 / 40)


@pytest.mark.parametrize('defect', [1.0, 4.0])
def test_budget_of_a_packet_in_a_chain(defect):

    """
    A packet meets one atom with another mass in a chain. The budget closes and gives the closed form
    T = 1 / (1 + (defect - 1)^2 tan^2(q / 2)), averaged over the packet
    """

    num, place, center, sigma, step = 600, 300, 1.0, 0.05, 0.02
    z = np.arange(num, dtype=float)
    q = 2 * np.pi * np.fft.fftfreq(num)
    omega = 2 * np.abs(np.sin(q / 2))
    weight = np.exp(-(q - center) ** 2 / (2 * sigma ** 2)) * (q > 0)
    wave = weight * np.exp(-1j * q * 200) * num
    u, v = np.fft.ifft(wave).real, np.fft.ifft(-1j * omega * wave).real
    mass = np.ones(num)
    mass[place] = defect
    rate = absorbing_layers(np.column_stack([z, z, z]), np.full(3, num), 100, np.cos(center / 2), axes=(2,))

    def force(u):
        return np.roll(u, 1) + np.roll(u, -1) - 2 * u

    start = np.sum(mass * v ** 2) / 2 + np.sum((np.roll(u, -1) - u) ** 2) / 2
    lost = np.zeros(num)
    for _ in range(round(700 / step)):
        v += step / 2 * (force(u) / mass - rate * v)
        u += step * v
        v = (v + step / 2 * force(u) / mass) / (1 + step / 2 * rate)
        lost += step * rate * mass * v ** 2
    result = energy_budget(lost, mass * v ** 2 / 2, z, np.array([place]))
    assert result['total'] / start == pytest.approx(1, abs=1e-3)
    assert result['inside'] < 1e-4 and result['sideways'] == 0
    share = (weight * omega) ** 2 / np.sum((weight * omega) ** 2)
    expected = share @ (1 / (1 + (defect - 1) ** 2 * np.tan(q / 2) ** 2))
    assert result['transmitted'] == pytest.approx(expected, abs=2e-3)
    assert result['reflected'] == pytest.approx(1 - expected, abs=2e-3)


def test_two_holes_leave_a_sideways_share():
    result = energy_budget(np.array([[1.0, 2, 3, 4], [0, 0, 1, 0]]), np.full(4, 0.5), np.arange(4.0), np.array([0.5, 2.5]))
    assert result['total'] == 15
    assert [result[key] * 15 for key in ('reflected', 'sideways', 'transmitted', 'inside')] == pytest.approx([1, 6, 4, 4])


def test_dwell_time_of_a_free_packet():
    """A packet of any shape that crosses a region of the length L at the speed c stays for L / c"""
    time = np.linspace(0, 5, 5001)
    z = np.linspace(-200, 800, 4001)
    inside = (z > 100) & (z < 160)
    density = np.exp(-(z[:, None] - 100 * time) ** 2 / (2 * 9 ** 2)) / (9 * np.sqrt(2 * np.pi)) * (z[1] - z[0])
    assert dwell_time(time, density[inside].sum(axis=0)) == pytest.approx(60 / 100, rel=0.01)


def test_rays_at_a_cylinder():
    """Against traced rays: reflection from the normal at the point where a ray meets the cylinder"""
    b = np.random.default_rng(1).normal(0, 10.0, 400000)
    hit = np.abs(b) < 16
    normal = np.column_stack([b, -np.sqrt(np.clip(16 ** 2 - b ** 2, 0, None))]) / 16  # x and z
    forward = 1 - 2 * normal[:, 1] ** 2  # z component of (0, 1) - 2 (n.(0, 1)) n
    back, missed = ray_shares(16.0, 10.0)
    assert np.mean(hit & (forward < 0)) == pytest.approx(back, abs=3e-3)
    assert np.mean(~hit) == pytest.approx(missed, abs=3e-3)
