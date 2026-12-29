"""The example scripts run, with small settings"""

import importlib.util
from pathlib import Path

import matplotlib
import numpy as np
import pytest

from util.lammps_io import kinetic_temperature

matplotlib.use('Agg')
EXAMPLES = Path(__file__).parents[1] / 'examples'


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_wavepacket_example(tmp_path):
    """Everything but the LAMMPS runs, with one cell in the cross section"""
    folder = EXAMPLES / 'Ex1-Phonon-Wavepacket'
    load(folder / 'STRUCTURE.py').main(1, tmp_path / 'data.structure')
    rows = (tmp_path / 'data.structure').read_text().split('# atomic\n\n')[1].split('\n\nVelocities')[0]
    bounds = 'ITEM: BOX BOUNDS xy xz yz pp pp pp\n0 2218 2.77\n0 2.77 2212.888\n0 2212.888 0\n'
    (tmp_path / 'data.relaxed').write_text(f'ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1600\n{bounds}'
                                           f'ITEM: ATOMS id type xu yu zu\n{rows}\n')
    displacements, velocities = load(folder / 'WAVEPACKET.py').main(tmp_path / 'data.relaxed', tmp_path / 'data.wp')

    masses = np.repeat([28.08, 72.61], 800)
    assert kinetic_temperature(velocities, masses) == pytest.approx(5)
    layers = np.arange(1600) // 2
    energy = masses * (velocities ** 2).sum(axis=1)
    assert np.average(layers, weights=energy) == pytest.approx(200, abs=2)  # In the middle of the Si half
    assert 'Velocities' in (tmp_path / 'data.wp').read_text()

    rows = '\n'.join(f'{i + 1} {e} 0' for i, e in enumerate(energy))
    (tmp_path / 'pad.d').write_text(''.join(
        f'ITEM: TIMESTEP\n{step}\nITEM: NUMBER OF ATOMS\n1600\n{bounds}ITEM: ATOMS id c_KE c_PE\n{rows}\n'
        for step in (0, 500)))
    time, layer_energy = load(folder / 'KINETIC_ENERGY.py').main(tmp_path / 'pad.d', tmp_path / 'figure.png')
    assert time == pytest.approx([0, 0.25])
    assert layer_energy[0] == pytest.approx(energy.reshape(200, 8).mean(axis=1))
    assert (tmp_path / 'figure.png').exists()


def test_ray_tracing_example(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    load(EXAMPLES / 'Ex2-Ray-Tracing' / 'RAY_TRACING.py').main(time_intervals=101, nblocks=2, samplesPerBlock=3)
    assert len(list(tmp_path.glob('specular-wall-ACF-*.txt'))) == 3


def test_scattering_model_sweep():
    sweep = load(EXAMPLES / 'Ex4-Scattering-Models' / 'SWEEP.py')
    point = sweep.run(('SpecWall', 'uniform', 1.0, 2.5, 500, 0))
    data = {key: value[None, None, None] for key, value in point.items()} | {'time': point['time']}
    time_dip, acf_dip = sweep.dips(data)
    assert time_dip.shape == (1, 1, 1)
    assert acf_dip[0, 0, 0] < -0.2


def test_pore_suppression():
    """Diffuse pores against the published fits, where these describe the published Monte Carlo points (Kn < 2)"""
    results = load(EXAMPLES / 'Ex5-Pore-Ray-Tracing' / 'SUPPRESSION.py').main(phonons=20000, points=9)
    for kn, s, s_se, published in results.values():
        close = kn < 2
        assert np.all(np.abs(s - published)[close] < 4 * s_se[close] + 0.01)


def test_participation_ratio_structures():
    """Atom counts, and bond lengths close to those of the crystals in the unrelaxed structures"""
    structure = load(EXAMPLES / 'Ex6-Participation-Ratio' / 'STRUCTURE.py')
    for name, count, silicon, (low, high) in (('ge', 1728, 864, (2.3, 2.5)), ('sic', 2368, 768, (1.85, 2.36))):
        types, positions, box = structure.build(name)
        assert len(types) == len(positions) == count and structure.num_silicon(name) == silicon
        assert np.all(types[:silicon] == 1)
        delta = positions[:, None] - positions[None]
        distance = np.linalg.norm(delta - box * np.round(delta / box), axis=2)
        nearest = np.sort(distance, axis=1)[:, 1]
        inside = np.abs(positions[:, 2] - box[2] / 4) < 5
        assert nearest.min() > 1.2 and low < nearest[inside].min() and nearest[inside].max() < high


def test_participation_ratio_data(tmp_path):
    """The stored structures and tables fit together, and the figure is drawn from them without LAMMPS"""
    folder = EXAMPLES / 'Ex6-Participation-Ratio'
    for name, count in (('ge', 1728), ('sic', 2368)):
        atoms = (folder / 'Datafiles' / f'data.{name}-relaxed').read_text().split('# atomic\n\n')[1].splitlines()
        thz, ratio, share = np.loadtxt(folder / 'Datafiles' / f'modes.{name}.csv.gz', delimiter=',', skiprows=1).T
        assert len(atoms) == count and len(thz) == 3 * count
        assert thz[:3] == pytest.approx(np.zeros(3), abs=1e-3)  # Stable
        assert np.all((ratio >= 1 / count - 1e-5) & (ratio <= 1)) and np.all((share >= 0) & (share <= 1))
    load(folder / 'PLOT.py').main(figure=tmp_path / 'figure.png')
    assert (tmp_path / 'figure.png').exists()


def test_transmission_structure(tmp_path):
    """The lengthened structure keeps the ends of the halves and adds bulk layers"""
    load(EXAMPLES / 'Ex1-Phonon-Wavepacket' / 'STRUCTURE.py').main(1, tmp_path / 'data.structure')
    head, atoms = (tmp_path / 'data.structure').read_text().split('# atomic\n\n')
    rows = atoms.split('\n\nVelocities')[0]
    box = np.array([line.split()[:2] for line in head.splitlines() if line.endswith('hi')], dtype=float)
    tilt = np.array(next(line for line in head.splitlines() if line.endswith('yz')).split()[:3], dtype=float)
    outer = box + [[min(0, *tilt[:2], tilt[0] + tilt[1]), max(0, *tilt[:2], tilt[0] + tilt[1])],
                   [min(0, tilt[2]), max(0, tilt[2])], [0, 0]]
    bounds = '\n'.join(f'{low:.12g} {high:.12g} {t:.12g}' for (low, high), t in zip(outer, tilt))
    (tmp_path / 'data.relaxed').write_text(f'ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1600\nITEM: BOX BOUNDS xy xz yz pp '
                                           f'pp pp\n{bounds}\nITEM: ATOMS id type xu yu zu\n{rows}\n')

    long = load(EXAMPLES / 'Ex7-Transmission' / 'STRUCTURE.py').main(tmp_path / 'data.relaxed', tmp_path / 'data.long')
    short = np.array([row.split()[2:] for row in rows.splitlines()], dtype=float)
    assert len(long) == 2400
    heights = np.diff(long[::2, 2])
    assert heights[:590] == pytest.approx(heights[100], abs=0.02)
    assert heights[610:-10] == pytest.approx(heights[-100], abs=0.02)
    assert long[1000:1400] - long[1000] == pytest.approx(short[600:1000] - short[600], abs=1e-6)  # The interface
    grown = np.array(next(line for line in (tmp_path / 'data.long').read_text().splitlines()
                          if line.endswith('zhi')).split()[:2], dtype=float)
    assert np.diff(grown) - np.diff(box[2]) == pytest.approx(200 * (heights[100] + heights[-100]), abs=0.1)


def test_transmission_data(tmp_path):
    """In the stored tables, transmission and reflection add up to 1, and both directions are equal"""
    folder = EXAMPLES / 'Ex7-Transmission'
    packets, green = (np.genfromtxt(folder / 'Datafiles' / name, delimiter=',', skip_header=1,
                                    converters={0: lambda side: float(side == 'ge')}, encoding='utf-8')
                      for name in ('transmission.csv', 'green.csv'))
    assert packets[:, 4] + packets[:, 5] == pytest.approx(1, abs=5e-3)
    assert packets[:, 4] == pytest.approx(packets[:, 6], abs=6e-3)
    # One of the two transverse bands alone is not quite equal, because the interface turns the polarization
    for band, top, tolerance in ((0, 4.5, 1e-2), (2, 7.5, 1e-3)):
        thz = np.linspace(0.5, top, 20)
        curves = [green[(green[:, 0] == side) & (green[:, 1] == band)] for side in (0, 1)]
        one, other = (np.interp(thz, curve[:, 2], curve[:, 4]) for curve in curves)
        assert one == pytest.approx(other, abs=tolerance)
    load(folder / 'PLOT.py').main(figure=tmp_path / 'figure.png')
    assert (tmp_path / 'figure.png').exists()
