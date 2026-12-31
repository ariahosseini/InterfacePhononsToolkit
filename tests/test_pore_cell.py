"""
Pores at any place and membranes against exact results: films, Laplace's equation, detailed balance, and the regular lattices
"""

import numpy as np
import pytest

from interfacephonons import pore_ray_tracing as prt
from interfacephonons import temperature_field
from interfacephonons.confined_conductivity import film_in_plane
from interfacephonons.normal_scattering import pore_drift_table
from interfacephonons.phonon_ensemble import _isotropic
from interfacephonons.phonon_spectrum import PhononSpectrum, load_silicon
from interfacephonons.phonon_transport import transport
from interfacephonons.pore_cell import PoreCell, random_pores
from interfacephonons.pore_ray_tracing import PoreLattice, pore_suppression_table, simulate_pores
from interfacephonons.rough_surface import rough_film_conductivity

FILM = PoreCell(1.0, 1.0, thickness=1.0)
RADII = np.random.default_rng(0).lognormal(-2, 0.4, 12)


def mixed(**options):
    """Twelve pores of mixed sizes at random places"""
    return random_pores(RADII, 0.3, rng=1, **options)


def agree(one, other, sigma=4):
    """Two tables have the same suppression within their errors"""
    error = np.hypot(one.suppression_se, other.suppression_se)
    assert np.all(np.abs(one.suppression - other.suppression) < sigma*error)


@pytest.mark.parametrize('specularity', [0.0, 0.6])
def test_film_has_the_conductivity_of_fuchs(specularity):
    kn = np.array([0.1, 1, 10])
    exact = film_in_plane(kn, 1, specularity)
    for film in (FILM, PoreCell(3.0, 0.7, thickness=1.0, surface_specularity=specularity)):
        options = {} if film is not FILM else {'specularity': specularity}
        table = pore_suppression_table(film, kn, 20000, rng=1, **options)
        assert np.all(np.abs(table.suppression - exact) < 4*table.suppression_se)
        assert np.all(table.suppression_se < 0.06*exact)


def test_rough_film():
    table = pore_suppression_table(FILM, [1.0], 20000, k_eta=0.5, rng=2)
    assert abs(table.suppression[0] - rough_film_conductivity(1.0, 0.5)) < 4*table.suppression_se[0]


def test_endless_paths_in_a_film():
    run = simulate_pores(FILM, 1.0, 1.0, 4000, rng=3, time=[])
    assert np.all(np.abs(3*run.kappa_cv[:2] - film_in_plane(1, 1)) < 4*3*run.kappa_cv_se[:2])
    assert abs(run.kappa[2]) < 0.01/3  # Nothing gets through the surfaces
    assert abs(run.collisions - 0.5) < 4*run.collisions_se


@pytest.mark.parametrize('layout', prt.LAYOUTS)
def test_same_pores_as_in_a_lattice(layout):
    lattice = PoreLattice(1.0, 0.4, 0.16, layout)
    cell = PoreCell.from_lattice(lattice)
    assert cell.porosity == pytest.approx(lattice.porosity)
    assert cell.surface_to_volume == pytest.approx(lattice.surface_to_volume)
    kn = np.array([0.03, 0.3, 3, 30])
    agree(pore_suppression_table(lattice, kn, 20000, rng=4),
          pore_suppression_table(cell, kn*lattice.spacing/cell.spacing, 20000, rng=5))


@pytest.mark.parametrize('cell', [mixed(), PoreCell(2.0, 0.5, [(0.1, 0.2, 0.2), (1.0, 0.45, 0.24), (1.7, 0.0, 0.05)])],
                         ids=['random', 'narrow'])
def test_flights_end_at_the_first_pore(cell):
    """The search from box to box against a search through all pores of the neighbouring cells"""
    rng = np.random.default_rng(6)
    place, direction = cell.birth_places(500, rng), _isotropic(500, rng)
    start = cell.positions(place)
    length, going, where = np.zeros(500), np.arange(500), place.copy()
    while going.size and length[going].min() < 1:
        flight, is_hit, side, speed = cell.next_event(where[going], direction[going])
        length[going] += flight
        ahead = ~is_hit
        where[going[ahead]] = cell.cross(where[going[ahead]], speed[ahead], flight[ahead], side[ahead])
        going = going[ahead]

    shifts = np.stack(np.meshgrid(range(-3, 4), range(-3, 4), indexing='ij'), axis=-1).reshape(-1, 2)
    pores = np.concatenate([cell.pores + (*shift*(cell.length, cell.width), 0) for shift in shifts])
    away = start[:, None] - pores[:, :2]
    a, b = np.sum(direction[:, :2]**2, axis=1)[:, None], np.sum(away*direction[:, None, :2], axis=2)
    root = b**2 - a*(np.sum(away**2, axis=2) - pores[:, 2]**2)
    exact = np.where((b < 0) & (root > 0), (-b - np.sqrt(np.maximum(root, 0)))/a, np.inf).min(axis=1)
    near = exact < 1
    assert near.sum() > 200
    assert length[near] == pytest.approx(exact[near])
    assert np.all(length[~near] >= 1 - 1e-9)


@pytest.mark.parametrize('options', [
    {}, {'specularity': 0.5}, {'k_eta': 0.4}, {'thermalization': 0.5}, {'surface': 0.7}, {'surface': 0.7, 'k_eta': 0.4}])
def test_detailed_balance(options):
    """The gas stays isotropic and uniform, and the mean free path between surfaces is 4 V/S, that of a billiard"""
    options = dict(options)
    cell = mixed(thickness=0.3, surface_specularity=options.pop('surface', None))
    run = simulate_pores(cell, 0.5, 1.0, 3000, rng=7, time=[], **options)
    assert abs(run.collisions - 0.5*cell.surface_to_volume/4) < 4*run.collisions_se
    assert np.all(np.abs(run.v_squared - 1/3) < 4*run.v_squared_se)


@pytest.mark.parametrize('cell, kn', [
    (mixed(), 0.3), (mixed(), 3.0), (mixed(thickness=0.3), 1.0), (PoreCell(1, 1, [(0, 0, 0.35)], 1.0), 0.3)],
    ids=['pores', 'pores-ballistic', 'membrane', 'thick-membrane'])
def test_single_flights_against_endless_paths(cell, kn):
    table = pore_suppression_table(cell, [kn], 20000, rng=8)
    run = simulate_pores(cell, kn*cell.spacing, 1.0, 5000, rng=9, time=[])
    bulk = (kn*cell.spacing)**2/3
    error = np.hypot(table.suppression_se[0], run.kappa_cv_se[0]/bulk)
    assert abs(table.suppression[0] - run.kappa_cv[0]/bulk) < 4*error
    assert error < 0.1*table.suppression[0]


def test_short_mean_free_paths_follow_laplace():
    """
    Rayleigh's formula for a square lattice of cylinders that do not conduct, in the form of Perrins, McKenzie and McPhedran,
    Proc. R. Soc. A 369, 207 (1979), over the volume of the solid. Exact to this order
    """
    cell = PoreCell(1, 1, [(0.3, 0.8, 0.35)])
    f = cell.porosity
    exact = (1 - 2*f/(1 + f - 0.305827*f**4/(1 - 1.402958*f**8) - 0.013362*f**8))/(1 - f)
    table = pore_suppression_table(cell, [0.003, 0.01], 40000, rng=10)
    assert np.all(np.abs(table.suppression - exact) < 4*table.suppression_se + 0.01)  # Kn is not 0
    # A membrane changes nothing if phonons hardly get to its surface
    thick = pore_suppression_table(PoreCell(1, 1, cell.pores, 1.0), [0.003], 40000, rng=11)
    assert abs(thick.suppression[0] - exact) < 4*thick.suppression_se[0] + 0.01


def test_membrane_with_mirrors_is_a_crystal_without_surfaces():
    kn = [0.2, 2]
    agree(pore_suppression_table(mixed(), kn, 20000, rng=12),
          pore_suppression_table(mixed(thickness=0.2, surface_specularity=1.0), kn, 20000, rng=13))


def test_thermalizing_surfaces_are_diffuse_for_one_mean_free_path():
    cell = mixed(thickness=0.3)
    agree(pore_suppression_table(cell, [0.3, 1], 20000, thermalization=1.0, rng=14),
          pore_suppression_table(cell, [0.3, 1], 20000, rng=15))


def test_turned_cell_conducts_along_y():
    """Dense columns stop the heat along x and not along y. Endless paths give both in one run"""
    cell = PoreCell.from_lattice(PoreLattice(1.0, 0.4, 0.16), thickness=0.5)
    run = simulate_pores(cell, 0.5, 1.0, 6000, rng=16, time=[])
    assert run.kappa_cv[1] > 1.3*run.kappa_cv[0]
    for axis, one in enumerate((cell, cell.turned())):
        table = pore_suppression_table(one, [0.5/cell.spacing], 20000, rng=17)
        error = np.hypot(table.suppression_se[0], run.kappa_cv_se[axis]*12)
        assert abs(table.suppression[0] - 12*run.kappa_cv[axis]) < 4*error


def test_random_pores():
    cell = mixed(gap=0.03, thickness=0.2, aspect=2.0)
    assert cell.porosity == pytest.approx(0.3)
    assert np.sort(cell.pores[:, 2]) == pytest.approx(np.sort(RADII))
    assert cell.neck > 0.03
    assert cell.length == pytest.approx(2*cell.width)
    assert np.array_equal(cell.pores, mixed(gap=0.03, thickness=0.2, aspect=2.0).pores)
    smaller = cell.over(2.0)
    assert (smaller.neck, smaller.thickness, smaller.spacing) == pytest.approx((cell.neck/2, 0.1, cell.spacing/2))


def test_neck_sees_the_copies_in_the_next_cell():
    assert PoreCell(1, 1, [(0.05, 0.5, 0.1), (0.9, 0.5, 0.02)]).neck == pytest.approx(0.03)
    assert PoreCell(1, 2, [(0, 0, 0.45)]).neck == pytest.approx(0.1)
    with pytest.raises(ValueError, match='overlap'):
        PoreCell(1, 1, [(0.05, 0.5, 0.1), (0.9, 0.5, 0.06)])


def test_transport_with_a_spectrum():
    """The conductivity of a silicon membrane is the sum over Fuchs's formula, and holes lower it"""
    silicon = load_silicon(300)
    film = PoreCell(100e-9, 100e-9, thickness=100e-9)
    run = transport(film, silicon, num_phonons=3000, rng=18)
    exact = np.sum(silicon.kappa*film_in_plane(silicon.mean_free_path, 100e-9))
    assert abs(run.kappa - exact) < 4*run.kappa_se + 0.01*exact
    thicker = run.scaled(400e-9)
    assert thicker.kappa == pytest.approx(np.sum(silicon.kappa*film_in_plane(silicon.mean_free_path, 400e-9)), rel=0.03)
    holes = PoreCell(100e-9, 100e-9, [(0, 0, 30e-9)], 100e-9)
    time = np.linspace(0, 20e-12, 21)
    porous = transport(holes, silicon, time, num_phonons=2000, acf_phonons=1000, rng=19)
    assert porous.kappa < 0.7*run.kappa
    assert porous.acf[0] < np.sum(silicon.heat_capacity*silicon.speed**2)/3


def test_field_when_lapack_gives_up(monkeypatch):
    """LAPACK's least squares fail now and then with many functions that are zero everywhere"""
    table = pore_suppression_table(PoreCell(1, 1, [(0, 0, 0.3)]), [0.3], 2000, rng=20)

    def fail(*_, **__):
        raise np.linalg.LinAlgError

    monkeypatch.setattr(np.linalg, 'lstsq', fail)
    assert temperature_field.conductivity(table.moments[0], table.fields)[0] == pytest.approx(table.suppression[0])


@pytest.mark.parametrize('make', [
    lambda: PoreCell(1, 1), lambda: PoreCell(1, 0, thickness=1), lambda: PoreCell(1, 1, thickness=0.0),
    lambda: PoreCell(1, 1, [(0, 0, 0.5)]), lambda: PoreCell(1, 1, [(0, 0, -0.1)]),
    lambda: PoreCell(1, 1, [(0, 0, 0.1)], surface_specularity=0.5),
    lambda: PoreCell(1, 1, thickness=1, surface_specularity=1.5), lambda: random_pores([], 0.1),
    lambda: random_pores([1.0], 0.9), lambda: random_pores(np.ones(30), 0.7, rng=1, attempts=2000),
    lambda: random_pores([1.0, 1.0], 0.2, gap=-1)])
def test_impossible_cells_are_refused(make):
    with pytest.raises(ValueError):
        make()


def test_what_a_cell_cannot_do():
    with pytest.raises(TypeError):
        pore_drift_table(mixed(), [1.0], 1000)
    with pytest.raises(ValueError, match='wave numbers'):
        transport(FILM, PhononSpectrum([1.0], [1.0], [1.0]), roughness=0.1)
