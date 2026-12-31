"""
Pore-resolved ray tracing against exact results: billiard geometry, detailed balance and the first collision

Here paths end where a phonon scatters inside the crystal (re_emission=False). The default is in test_endless_paths.py and
test_temperature_field.py.
"""

import numpy as np
import pytest

from interfacephonons import phonon_spectrum as ps
from interfacephonons import pore_ray_tracing as prt
from interfacephonons.pore_ray_tracing import PoreLattice
from interfacephonons.ray_tracing import PUBLISHED

V_G, TAU = 5.0, 2.0  # Mean free path 10
BULK = V_G**2*TAU/3
LATTICES = [PoreLattice(8.0, 3.0, 1.2, layout) for layout in prt.LAYOUTS]
by_layout = pytest.mark.parametrize('lattice', LATTICES, ids=prt.LAYOUTS)


def simulate_pores(*arguments, **options):
    return prt.simulate_pores(*arguments, **{'re_emission': False, **options})


def fly(lattice, place, direction, life, specularity=1.0, thermalization=0.0):
    """One phonon with v_g = 1 from the point "place" (x, y) in the cell. Returns its paths"""
    x, y = place
    place = np.array([[(x - y/lattice.pitch*lattice.shift)/lattice.spacing, y/lattice.pitch]])
    direction = np.array([direction], dtype=float)
    return prt._trace(place, direction/np.linalg.norm(direction), np.array([life]), lattice, specularity,
                      thermalization, 'cosine', np.random.default_rng(0))


@by_layout
def test_without_pores_every_direction_is_bulk(lattice):
    empty = PoreLattice(lattice.spacing, lattice.pitch, 0.0, lattice.layout)
    run = simulate_pores(empty, V_G, TAU, 4000, rng=1)
    assert run.collisions == 0
    assert run.kappa_cv == pytest.approx(np.full(3, BULK))
    assert np.all(np.abs(run.kappa - BULK) < 4*run.kappa_se)
    exact = V_G**2/3*np.exp(-run.time/TAU)[:, None]
    assert np.all(np.abs(run.acf - exact)[::50] < 5*run.acf_se[::50])


@pytest.mark.parametrize('layout, axis, gap', [
    ('aligned', 0, 8.0 - 2.4), ('staggered', 0, 8.0 - 2.4),
    ('aligned', 1, 3.0 - 2.4), ('staggered', 1, 6.0 - 2.4)])  # Staggered: the row between is out of the way
def test_phonon_bounces_between_two_facing_pores(layout, axis, gap):
    lattice = PoreLattice(8.0, 3.0, 1.2, layout)
    direction = np.eye(3)[axis]
    paths = fly(lattice, direction[:2]*1.2001, direction, 20.0)
    expected = np.arange(gap - 1e-4, 20.0, gap)
    assert paths.collisions[0] == len(expected)
    assert paths.time[1:-1] == pytest.approx(expected)
    assert np.sign(paths.step[1:-1, axis]) == pytest.approx(-(-1.0)**np.arange(len(expected)))


def test_specular_reflection_off_a_known_point():
    """Hits the pore at 45 degrees of its circumference, so a phonon along -x leaves along +y"""
    r = 1.2
    lattice = PoreLattice(8.0, 3.0, r)
    paths = fly(lattice, (3.0, r/np.sqrt(2)), (-1, 0, 0), 2.3)
    assert paths.time[1] == pytest.approx(3.0 - r/np.sqrt(2))
    assert paths.step[1] == pytest.approx([1, 1, 0])


@pytest.mark.parametrize('specularity, emission', [(1.0, 'uniform'), (0.0, 'cosine'), (0.4, 'cosine')])
@by_layout
def test_detailed_balance(lattice, specularity, emission):
    """
    These laws keep an isotropic gas isotropic and uniform. The mean free path between pores is then 4 V/S (the mean chord
    of a billiard, whatever its shape), and the flux at equal times is that of the bulk
    """
    run = simulate_pores(lattice, V_G, TAU, 20000, specularity, 0.5, emission, rng=2)
    assert abs(run.collisions - V_G*TAU*lattice.surface_to_volume/4) < 4*run.collisions_se
    assert np.all(np.abs(run.v_squared - 1/3) < 4*run.v_squared_se)
    assert np.all(np.abs(run.acf[0] - V_G**2/3) < 4*run.acf_se[0])


def test_uniform_emission_does_not_keep_the_gas_isotropic():
    run = simulate_pores(LATTICES[0], V_G, TAU, 20000, emission='uniform', rng=2)
    assert run.v_squared[0] < 1/3 - 5*run.v_squared_se[0]
    assert run.v_squared[2] > 1/3 + 5*run.v_squared_se[2]


# Mean change of v(0) v(t) in a collision with the surface of a cylinder, over v_g^2, for x (or y) and for z, times the
# rate S/V. With mu = -v.n > 0 and averages over the sphere, <mu> = 1/4, <mu^2> = 1/6, <mu^3> = 1/8 for that half:
#   specular   (2 mu n)^2/2 * mu           -> <mu^3> * 2 * 1/2 for x, 0 for z
#   thermal    v_x^2 mu                    -> <mu^3>/2 + (<mu> - <mu^3>)/4, and (<mu> - <mu^3>)/2 for z
#   diffuse    thermal, plus the mean velocity after the collision, <mu^2>*c/2 for x with c = 2/3 for the cosine law
SLOPES = {'specular': (1/8, 0), 'thermal': (3/32, 1/16), 'diffuse': (3/32 + 1/18, 1/16)}


@pytest.mark.parametrize('kind', SLOPES)
@by_layout
def test_autocorrelation_before_a_second_collision(lattice, kind):
    """Exact while no phonon can meet two pores: exp(-t/tau) (v^2/3 - slope v^3 t S/V)"""
    gap = lattice.pitch - 2*lattice.radius if lattice.layout == 'aligned' else np.hypot(4, 3) - 2*lattice.radius
    time = np.linspace(0, gap/V_G, 4)
    run = simulate_pores(lattice, V_G, TAU, 100000, float(kind == 'specular'), float(kind == 'thermal'), 'cosine',
                         rng=3, time=time)
    x, z = SLOPES[kind]
    drop = np.array([x, x, z])*V_G**3*lattice.surface_to_volume
    # Relative to time 0, where all values share most of their noise
    exact = np.exp(-time/TAU)[:, None]*(1 - 3*drop/V_G**2*time[:, None])
    ratio = run.acf/run.acf[0]
    assert ratio[1:] == pytest.approx(exact[1:], abs=0.006)
    assert np.all(1 - exact[-1, :2] > 0.05)  # The drop is much larger than the tolerance


@by_layout
def test_specular_pores_leave_the_motion_along_them_alone(lattice):
    run = simulate_pores(lattice, V_G, TAU, 2000, 1.0, rng=4, time=[])
    assert run.kappa_cv[2] == pytest.approx(BULK)
    assert run.kappa_cv[0] < 0.7*BULK
    diffuse = simulate_pores(lattice, V_G, TAU, 2000, 0.0, rng=4, time=[])
    assert diffuse.kappa_cv[2] < 0.9*BULK


@pytest.mark.parametrize('thermalization', [0.0, 0.5, 1.0])
def test_autocorrelation_is_exact_on_any_grid_and_integrates_to_the_conductivity(thermalization):
    options = dict(num_phonons=500, specularity=0.3, thermalization=thermalization, rng=5)
    fine = simulate_pores(LATTICES[1], V_G, TAU, time=np.linspace(0, 40, 8001), **options)
    coarse = simulate_pores(LATTICES[1], V_G, TAU, time=[0, 0.5, 0.7, 6.0], **options)
    assert coarse.acf == pytest.approx(fine.acf[[0, 100, 140, 1200]], abs=1e-9*V_G**2)
    assert fine.kappa_time[-1] == pytest.approx(fine.kappa, rel=1e-3)


def test_autocorrelation_agrees_with_a_direct_sum():
    """Flux of a few phonons on a fine grid of time, correlated term by term"""
    lattice = PoreLattice(0.8, 0.3, 0.12, 'staggered')
    rng = np.random.default_rng(6)
    paths = prt._trace(prt._birth_places(20, lattice, rng), prt._isotropic(20, rng), rng.exponential(1, 20), lattice,
                       0.5, 0.0, 'uniform', rng)
    dt = 5e-4
    grid = np.arange(0, paths.time.max(), dt) + dt/2
    direct = np.zeros((3, 3))
    for i in range(20):
        mine = paths.phonon == i
        flux = np.cumsum(paths.step[mine], axis=0)[np.searchsorted(paths.time[mine], grid, side='right') - 1]
        for row, shift in enumerate((0, 200, 600)):
            direct[row] += np.sum(flux[:len(grid) - shift]*flux[shift:], axis=0)*dt
    exact = prt._correlate(paths, np.array([0, 0.1, 0.3]), np.zeros(20, dtype=int), 1)[0]
    assert exact == pytest.approx(direct, abs=0.02)


def test_backscattering_from_aligned_pores_is_anticorrelated_and_thermalization_removes_it():
    time = np.linspace(0, 3*TAU, 100)
    correlated = simulate_pores(LATTICES[0], V_G, TAU, 20000, rng=7, time=time)
    thermal = simulate_pores(LATTICES[0], V_G, TAU, 20000, thermalization=1.0, rng=7, time=time)
    dip = np.argmin(correlated.acf[:, 0])
    assert correlated.acf[dip, 0] < -5*correlated.acf_se[dip, 0]
    assert np.all(thermal.acf >= -1e-9*V_G**2)  # Each part of a path has a constant velocity
    assert thermal.kappa_cv[0] > correlated.kappa_cv[0] + 5*correlated.kappa_cv_se[0]


def test_standard_errors_match_the_scatter_between_seeds():
    runs = [simulate_pores(LATTICES[0], V_G, TAU, 400, rng=seed, time=[0, 1.0]) for seed in range(60)]
    for name in ('kappa', 'kappa_cv', 'acf', 'v_squared', 'collisions'):
        scatter = np.std([getattr(run, name) for run in runs], axis=0, ddof=1)
        quoted = np.mean([getattr(run, name + '_se') for run in runs], axis=0)
        assert scatter == pytest.approx(quoted, rel=0.4), name


def test_seeds_and_chunks():
    def kappa(rng, **options):
        return simulate_pores(LATTICES[0], V_G, TAU, 300, rng=rng, time=[], **options).kappa

    assert np.array_equal(kappa(1), kappa(np.random.default_rng(1)))
    assert not np.array_equal(kappa(1), kappa(2))
    assert simulate_pores(LATTICES[0], V_G, TAU, 301, rng=1, chunk=100).kappa.shape == (3,)


def test_lattice_of_the_2024_paper():
    """S goes to 1 - phi at small Kn: about 0.86 to 0.87 in P3 Fig. 7(b, c), which needs a pitch of L/2 = 13 nm"""
    assert 1 - PoreLattice(54, 13, 5.4).porosity == pytest.approx(0.87, abs=0.005)
    assert 1 - PoreLattice(54, 26, 5.4).porosity == pytest.approx(0.935, abs=0.005)


def test_table_feeds_the_sum_over_a_spectrum():
    lattice = PoreLattice(8e-9, 3e-9, 1.2e-9)
    table = prt.pore_suppression_table(lattice, [0.3, 1.0, 3.0], 3000, rng=8, re_emission=False)
    spectrum = ps.PhononSpectrum([1e6], [5e3], [8e-9/5e3])  # One mode with Kn = 1
    kappa, error = ps.multigray_conductivity(spectrum, table, lattice.spacing)
    direct = simulate_pores(lattice, 5e3, 8e-9/5e3, 20000, rng=9, time=[])
    assert abs(kappa - 1e6*direct.kappa_cv[0]) < 4*np.hypot(error, 1e6*direct.kappa_cv_se[0])
    acf, _ = ps.multigray_acf(spectrum, table, lattice.spacing, [0, 1e-12])
    assert acf == pytest.approx(1e6*5e3**2*np.array([table.acf[1, 0], np.interp(1/1.6, table.lag[1], table.acf[1])])/3)
    assert prt.pore_suppression_table(lattice, [1.0], 10, correlation=False, re_emission=False).lag.shape == (1, 0)


def test_defaults_and_the_published_model():
    def run(**options):
        return prt.simulate_pores(LATTICES[0], V_G, TAU, 200, rng=1, time=[], **options).kappa

    assert np.array_equal(run(), run(emission='cosine', re_emission=True))
    assert np.array_equal(run(**PUBLISHED), run(emission='uniform', re_emission=False))
    assert not np.any(run() == run(**PUBLISHED))


def test_published_settings_give_the_published_suppression():
    """The fit of P3 for the aligned pores of its Fig. 7, which describes its Monte Carlo points up to Kn of about 5"""
    table = prt.pore_suppression_table(PoreLattice(54.3, 13.03, 5.43), [0.1, 1.0], 20000, rng=1, correlation=False,
                                       **PUBLISHED)
    assert table.suppression == pytest.approx(ps.matthiessen_suppression(table.kn, 0.92, 0.17, 0.19), rel=0.08)


@pytest.mark.parametrize('arguments', [
    (8, 3, 1.5), (8, 3, -0.1), (2, 3, 1.2), (0, 3, 1), (3, 3, 1.4, 'staggered'), (8, 3, 1, 'random')])
def test_impossible_lattices_are_refused(arguments):
    with pytest.raises(ValueError):
        PoreLattice(*arguments)


@pytest.mark.parametrize('options', [
    dict(specularity=1.1), dict(thermalization=-0.1), dict(emission='lambert'), dict(time=[1, 2]), dict(time=[0, 2, 1]),
    dict(num_phonons=1), dict(tau_mean=0.0)])
def test_impossible_options_are_refused(options):
    with pytest.raises(ValueError):
        simulate_pores(LATTICES[0], **{'v_g': V_G, 'tau_mean': TAU, **options})
