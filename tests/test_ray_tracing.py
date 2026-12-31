import numpy as np
import pytest

from interfacephonons import ray_tracing as rt

V_G, TAU = 5.0, 0.5
GRID = dict(tau_max=12.5, time_intervals=501, v_g=V_G, tau_mean=TAU)


@pytest.mark.parametrize('mode', ['SpecWall', 'DiffWall', 'SpecCyli', 'DiffCyli'])
def test_without_scatterers_conductivity_is_bulk(mode):
    _, _, km, ke = rt.average_phonons(10, 150, L=1.0, alpha=0.0, mode=mode, rng=1, **GRID)
    bulk = V_G ** 2 * TAU / 3
    # 5 standard errors, plus 5 % for the time step of tau_mean / 20
    assert np.all(np.abs(km[:, -1] - bulk) < 5 * ke[:, -1] + 0.05 * bulk)
    assert np.all((ke[:, -1] > 0) & (ke[:, -1] < 0.2 * bulk))


def test_specular_scatterers_leave_the_parallel_directions_alone():
    """Same seed, so the same phonon: only the components normal to the scatterer may change"""
    changed = 0
    for seed in range(20):
        free, _ = rt.get_random_phonon_spec_wall(L=1.0, P_reflection=0.0, rng=seed, **GRID)
        wall, _ = rt.get_random_phonon_spec_wall(L=1.0, P_reflection=1.0, rng=seed, **GRID)
        assert wall[1:] == pytest.approx(free[1:])
        changed += not np.allclose(wall[0], free[0])

        free, _ = rt.get_random_phonon_spec_cyli(L=1.0, alpha=0.0, rng=seed, **GRID)
        pores, _ = rt.get_random_phonon_spec_cyli(L=1.0, alpha=0.8, rng=seed, **GRID)
        assert pores[1] == pytest.approx(free[1])  # The pores are along y
    assert changed > 5


@pytest.mark.parametrize('time_intervals', [500, 501])
def test_fft_wall_agrees_with_direct_wall(time_intervals):
    grid = GRID | {'time_intervals': time_intervals}
    for seed in range(5):
        direct, kappa = rt.get_random_phonon_spec_wall(L=1.0, P_reflection=0.6, rng=seed, **grid)
        fft, kappa_fft = rt.get_random_phonon_spec_wall_fft(L=1.0, P_reflection=0.6, rng=seed, **grid)
        assert fft == pytest.approx(direct, abs=1e-9)
        assert kappa_fft == pytest.approx(kappa[:, :kappa_fft.shape[1]], abs=1e-9)


def test_random_number_sources():
    def run(rng=None):
        return rt.get_random_phonon_diff_wall(L=1.0, P_reflection=0.6, rng=rng, **GRID)[0]

    assert np.array_equal(run(5), run(np.random.default_rng(5)))
    assert not np.array_equal(run(5), run(6))
    np.random.seed(5)
    from_global_state = run()
    assert np.array_equal(from_global_state, run(np.random.RandomState(5)))


@pytest.mark.parametrize('emission, first, second', [('uniform', 1/2, 1/3), ('cosine', 2/3, 1/2)])
def test_half_space_direction_follows_the_emission_law(emission, first, second):
    rng = np.random.default_rng(0)
    normal = np.array([0.6, 0, -0.8])
    n = np.array([rt.random_half_space_direction(normal, emission, rng) for _ in range(20000)])
    cos = n @ normal
    assert np.linalg.norm(n, axis=1) == pytest.approx(1)
    assert cos.min() >= 0
    assert [cos.mean(), (cos**2).mean()] == pytest.approx([first, second], abs=0.01)
    # No preferred direction about the normal
    assert [n[:, 1].mean(), (n @ [0.8, 0, 0.6]).mean()] == pytest.approx([0, 0], abs=0.02)


def test_diffuse_pores_change_the_motion_along_their_axis():
    """The specular model never does. The diffuse one used to be a copy of it"""
    changed = 0
    for seed in range(20):
        free, _ = rt.get_random_phonon_diff_cyli(L=1.0, alpha=0.0, rng=seed, **GRID)
        pores, _ = rt.get_random_phonon_diff_cyli(L=1.0, alpha=0.8, rng=seed, **GRID)
        changed += not np.allclose(pores[1], free[1])
    assert changed > 5


def test_diffuse_pores_lower_the_conductivity_along_their_axis():
    _, _, km, ke = rt.average_phonons(10, 150, L=1.0, alpha=0.9, mode='DiffCyli', rng=1, emission='cosine', **GRID)
    assert km[1, -1] + 4 * ke[1, -1] < V_G ** 2 * TAU / 3


def test_unknown_emission_law_is_refused():
    for model in (rt.get_random_phonon_diff_wall, rt.get_random_phonon_diff_cyli):
        with pytest.raises(ValueError, match='emission'):
            model(12.5, 501, V_G, TAU, 1.0, 0.5, emission='lambert')
