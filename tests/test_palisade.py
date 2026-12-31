"""Rows of cylinders: all collisions of a phonon within a row, against exact results and against resolved pores"""

import numpy as np
import pytest

from interfacephonons.palisade import meet_row, mirror
from interfacephonons.phonon_ensemble import _emit, simulate_ensemble
from interfacephonons.phonon_spectrum import PhononSpectrum, spectrum_acf, suppression_table
from interfacephonons.pore_ray_tracing import PoreLattice, simulate_pores

NUM = 200000


def arrive(alpha, reflection, second_collision=True):
    """Phonons of an isotropic gas that meet a row: directions before and after, and the mean number of collisions"""
    rng = np.random.default_rng(1)
    before = _emit(np.tile([1.0, 0, 0], (NUM, 1)), 'cosine', rng)
    hits = []

    def reflect(direction, normal):
        assert np.sum(direction*normal, axis=1).max() < 1e-6  # From outside
        assert np.linalg.norm(normal, axis=1) == pytest.approx(1)
        hits.append(len(normal))
        return mirror(direction, normal) if reflection == 'specular' else _emit(normal, reflection, rng)

    return before, meet_row(before, alpha, reflect, rng, second_collision), sum(hits)/NUM


@pytest.mark.parametrize('alpha', [0.2, 0.6, 0.9, 1.0])
@pytest.mark.parametrize('reflection', ['specular', 'cosine'])
def test_an_isotropic_gas_stays_isotropic(alpha, reflection):
    """
    What leaves the row follows the cosine law again, on both sides, and the number of collisions is the surface of the
    cylinders over that of the row. Mirror cylinders let through what arrives at the open part of the row
    """
    _, after, hits = arrive(alpha, reflection)
    assert np.linalg.norm(after, axis=1) == pytest.approx(1)
    assert np.mean(np.abs(after[:, 0])) == pytest.approx(2/3, abs=0.003)
    assert np.mean(after**2, axis=0) == pytest.approx([1/2, 1/4, 1/4], abs=0.003)
    assert hits == pytest.approx(np.pi*alpha/2, rel=0.02)
    if reflection == 'specular':
        assert np.mean(after[:, 0] > 0) == pytest.approx(1 - alpha, abs=0.005)


@pytest.mark.parametrize('reflection', ['specular', 'cosine', 'uniform'])
def test_cylinders_that_touch_let_nothing_through(reflection):
    _, after, _ = arrive(1.0, reflection)
    assert np.all(after[:, 0] < 0)
    _, after, hits = arrive(1.0, reflection, second_collision=False)  # P2
    assert np.mean(after[:, 0] > 0) > 0.09
    assert hits == 1


def test_only_the_next_cylinder_is_in_the_way():
    """Mirror cylinders at alpha = 0.8, struck head-on: a phonon that turns to the side meets the neighbour or passes it"""
    rng = np.random.default_rng(2)
    head_on = np.tile([1.0, 0, 0], (NUM, 1))
    normals = []

    def reflect(direction, normal):
        normals.append(normal)
        return mirror(direction, normal)

    after = meet_row(head_on, 0.8, reflect, rng)
    assert np.mean(np.all(after == head_on, axis=1)) == pytest.approx(0.2, abs=0.005)
    # From the place (-0.4 cos(beta), 0.4 sin(beta)) the path goes on at the angle 180 degrees - 2 beta. It strikes the next
    # cylinder, at 1 or -1 on the z axis, if it comes closer to its center than 0.4
    beta = np.arcsin(np.linspace(-1, 1, 200001))
    away = np.abs(np.sin(2*beta)*0.4*np.cos(beta) + np.cos(2*beta)*(np.sign(beta) - 0.4*np.sin(beta)))
    assert len(normals[1])/len(normals[0]) == pytest.approx(np.mean(away < 0.4), abs=0.005)


@pytest.mark.parametrize('mode', ['SpecCyli', 'DiffCyli'])
@pytest.mark.parametrize('kn', [0.3, 3])
def test_no_heat_through_closed_rows(mode, kn):
    run = simulate_ensemble(mode, 1, 1, 1/kn, 1.0, 3000, rng=3, time_step=0.1)
    assert abs(run.kappa[0]) < 4*run.kappa_se[0] + 1e-4
    assert np.all(np.abs(3*run.v_squared - 1) < 4*3*run.v_squared_se)
    assert suppression_table(mode, 1.0, [kn], 2000, rng=3).suppression[0] == pytest.approx(0, abs=1e-9)
    single = suppression_table(mode, 1.0, [kn], 10000, rng=3, second_collision=False)
    assert single.suppression[0] > 10*single.suppression_se[0] > 0


@pytest.mark.parametrize('mode, specularity', [('SpecCyli', 1.0), ('DiffCyli', 0.0)])
def test_rows_agree_with_resolved_pores_close_together(mode, specularity):
    """The model takes the thickness of a row as small, so the pores of a row are 33 times closer than the rows"""
    alpha, pitch = 0.9, 0.03
    row = simulate_ensemble(mode, 1, 1, 1, alpha, 8000, rng=4, time_step=0.05)
    pores = simulate_pores(PoreLattice(1, pitch, alpha*pitch/2), 1, 1, 4000, specularity, rng=4, time=np.arange(101)*0.05)
    order = [0, 2, 1]  # The pores are along z there
    error = np.hypot(row.kappa_cv_se, pores.kappa_cv_se[order])
    assert np.all(np.abs(row.kappa_cv - pores.kappa_cv[order]) < 4*error + 1e-9)
    assert row.acf.min() == pytest.approx(pores.acf[:, 0].min(), abs=0.01)
    assert 3*error[0] < 0.005
    single = suppression_table(mode, alpha, [1], 8000, rng=4, second_collision=False)
    assert single.suppression[0] > 1.6*3*pores.kappa_cv[0]


def test_correlation_of_a_spectrum_knows_the_second_collision():
    """Of one mode here. Closed rows give a much deeper dip than rows that leak"""
    spectrum, time = PhononSpectrum([3.0], [1.0], [1.0]), np.linspace(0, 3, 61)
    all_of_them, single = (spectrum_acf(spectrum, 'DiffCyli', 1.0, 1.0, time, 6000, rng=5, second_collision=second)[0]
                           for second in (True, False))
    assert all_of_them.min() == pytest.approx(simulate_ensemble('DiffCyli', 1, 1, 1, 1.0, 6000, rng=6, time_step=0.05).acf.min()*3,
                                              abs=0.03)
    assert all_of_them.min() < 1.25*single.min() < 0
