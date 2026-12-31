"""The example scripts run, with small settings"""

import importlib
import importlib.util
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest
from matplotlib.colors import to_hex

from interfacephonons.interface_conductance import Crystal
from interfacephonons.lammps_io import kinetic_temperature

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
    point = sweep.run(('SpecWall', 'cosine', 1.0, 2.5, 500, False, 0))
    data = {key: value[None, None, None] for key, value in point.items()} | {'time': point['time']}
    time_dip, acf_dip = sweep.dips(data)
    assert time_dip.shape == (1, 1, 1)
    assert acf_dip[0, 0, 0] < -0.2


def test_pore_suppression():
    """Diffuse pores against the published fits, where these describe the published Monte Carlo points (Kn < 2)"""
    script = load(EXAMPLES / 'Ex5-Pore-Ray-Tracing' / 'SUPPRESSION.py')
    results, default = script.main(phonons=20000, points=9, published=True), script.main(phonons=5000, points=9)
    for kn, s, s_se, fit in results.values():
        close = kn < 2
        assert np.all(np.abs(s - fit)[close] < 4 * s_se[close] + 0.01)
    # Energy that is emitted again lets less heat through dense columns of pores
    kn, s, *_ = default['aligned']
    assert np.all((s < 0.7 * results['aligned'][1])[(kn > 0.1) & (kn < 2)])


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


@pytest.fixture
def interface_scripts(monkeypatch):
    """The scripts of Example 8 import each other"""
    folder = EXAMPLES / 'Ex8-Interface-Resistance'
    monkeypatch.syspath_prepend(folder)
    return folder


@pytest.mark.parametrize('direction', ['001', '110', '111'])
def test_interface_crystals(interface_scripts, direction):
    """Every atom has four neighbors at the right distance, all of the other sublattice"""
    crystals = load(interface_scripts / 'CRYSTALS.py')
    cell, a, layers = crystals.CELLS[direction], 4.32, 6
    plane = np.array(cell['plane']) * a
    positions, types, _ = crystals.crystal(direction, 4, layers, plane, a * cell['shift'][2], (2, 1))
    box = np.zeros((3, 3))
    box[:2, :2], box[2, 2] = 4 * plane, layers * a * cell['shift'][2]
    assert len(positions) / np.linalg.det(box) == pytest.approx(8 / a ** 3)
    away = (positions[:, None] - positions) @ np.linalg.inv(box)
    distance = np.linalg.norm((away - np.round(away)) @ box, axis=2)
    bonds = np.abs(distance - np.sqrt(3) / 4 * a) < 1e-6
    assert np.all(bonds.sum(axis=1) == 4) and np.sort(distance, axis=1)[:, 1].min() > 0.43 * a
    assert not np.any(bonds & (types[:, None] == types))


def test_interface_boxes(interface_scripts, tmp_path):
    """The boxes hold 4 cells of Si on 5 of SiC, and the lengthened ones have the same interfaces and tilts"""
    crystals = load(interface_scripts / 'CRYSTALS.py')
    lengthen = load(interface_scripts / 'LENGTHEN.py')
    for direction, silicon, other in (('001', 512, 1000), ('110', 768, 1400), ('111', 480, 900)):
        positions, types, box, count = crystals.build('sic', direction)
        assert (count, len(types)) == (silicon, silicon + other)
        assert np.sum(types == 2) == other / 2
        (width, depth, height), xy, xz, yz = np.diag(box), box[1, 0], -0.3, 0.17
        bounds = (f'{xz:.10f} {width + xy:.10f} {xy:.10f}\n0 {depth + yz:.10f} {xz:.10f}\n'
                  f'0 {height:.10f} {yz:.10f}\n')
        rows = '\n'.join('{} {} {:.10f} {:.10f} {:.10f}'.format(i, t, *xyz)
                         for i, (t, xyz) in enumerate(zip(types, positions), 1))
        case = f'sic-{direction}-1'
        (tmp_path / f'dump.{case}').write_text(
            f'ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n{len(types)}\nITEM: BOX BOUNDS xy xz yz pp pp pp\n{bounds}'
            f'ITEM: ATOMS id type xu yu zu\n{rows}\n')
        layers = lengthen.main(case, (100, 120), tmp_path)
        text = (tmp_path / f'data.{case}-long').read_text()
        tilts = next(line for line in text.splitlines() if 'xy xz yz' in line).split()[:3]
        assert np.array(tilts, dtype=float) == pytest.approx([xy, xz, yz], abs=1e-6)
        text = text.split('# atomic\n\n')[1].split('\n\nVel')[0]
        long = np.array([row.split() for row in text.splitlines()], dtype=float)
        sizes = silicon // crystals.SYSTEMS['sic']['layers'][direction][0], other // crystals.SYSTEMS['sic']['layers'][
            direction][1]
        assert len(long) == layers[0] * sizes[0] + layers[1] * sizes[1]
        first = layers[0] * sizes[0]
        near = slice(first - 3 * sizes[0], first + 3 * sizes[1])
        same = slice(silicon - 3 * sizes[0], silicon + 3 * sizes[1])
        assert long[near, 2:] - long[first, 2:] == pytest.approx(positions[same] - positions[silicon], abs=1e-6)
        assert np.ptp(long[:first, 4]) > 95 and np.ptp(long[first:, 4]) > 115


def test_interface_data(interface_scripts, tmp_path):
    """In the stored tables, energy is conserved, packets agree with the Green's function and no limit is broken"""
    plot = load(interface_scripts / 'PLOT.py')
    folder = interface_scripts / 'Datafiles'
    packets, total, values = (plot.table(folder, name) for name in ('packets.csv.gz', 'total.csv.gz', 'resistance.csv'))
    for system, count, largest, typical in (('ge', 18, 0.03, 0.005), ('sic', 14, 0.05, 0.015)):
        own = packets['system'] == system
        cases = set(zip(packets['direction'][own], packets['side'][own], packets['band'][own]))
        assert len(cases) == count
        difference = packets['transmission'][own] - packets['transmission_green'][own]
        assert np.abs(difference).max() < largest and np.sqrt(np.mean(difference ** 2)) < typical
    assert np.all(total['transmission_1/nm2'] <= 1.001 * np.minimum(
        total['modes_silicon_1/nm2'], total['modes_other_1/nm2']) + 1e-3)
    # At high temperature, quantum statistics give the classical conductance
    hot = values['temperature_K'] == 1000
    assert values['h_MW/m2/K'][hot] == pytest.approx(values['h_classical'][hot], rel=0.03)
    assert np.all(values['R_interface_m2K/GW'] < values['R_m2K/GW']) and np.all(values['R_interface_m2K/GW'] > 0)
    plot.main(folder, tmp_path)
    assert len(list(tmp_path.glob('*.png'))) == 3


@pytest.mark.parametrize('system', ['ge', 'sic'])
def test_interface_legend(interface_scripts, monkeypatch, tmp_path, system):
    """In the legend, color shows only the mode, and line or symbol only the method"""
    plot = load(interface_scripts / 'PLOT.py')
    monkeypatch.setattr(plot.plt, 'close', lambda figure: None)
    plot.transmission(interface_scripts / 'Datafiles', system, tmp_path / 'figure.png')
    figure = plot.plt.gcf()
    monkeypatch.undo()
    legend, = figure.legends
    entries = dict(zip((text.get_text() for text in legend.get_texts()), legend.legend_handles))
    plot.plt.close(figure)
    assert len(entries) == 5
    for label, (_, color, _) in zip(plot.LABELS, plot.MODES['110']):
        assert not hasattr(entries[label], 'get_marker')  # A patch, neither a line nor a symbol
        assert to_hex(entries[label].get_facecolor()) == color
    colors = {color for _, color, _ in plot.MODES['110']}
    line = entries["Line: Green's function (NEGF)"]
    assert line.get_linestyle() == '-' and line.get_marker() == 'None' and line.get_color() not in colors
    assert 'Symbols: wavepackets (LAMMPS)' in entries


def test_packet_3d_modes(interface_scripts, monkeypatch):
    """Energy, direction and band of a packet from its displacements and velocities, and refraction by Snell's law"""
    script = load(EXAMPLES / 'Ex9-Wavepacket-3D' / 'PACKET.py')
    a, layers, copies, mass = 3.0, 20, 12, 28.0
    monkeypatch.setattr(script, 'INTERFACE', copies)
    # Simple cubic crystals whose three bands are the same cosines, at the speeds of sound 30 and 20 angstrom/ps
    vectors = a * np.vstack([np.zeros(3), np.eye(3), -np.eye(3)])
    crystals = []
    for speed in (30, 20):
        spring = 1e24 * (speed / a) ** 2
        crystals.append(Crystal(spring * np.array([6 * np.eye(3)] + 6 * [-np.eye(3)]), vectors, np.zeros(7)))
    corner = np.stack(np.meshgrid(range(copies), range(copies), indexing='ij'), -1).reshape(-1, 2) * a
    side = SimpleNamespace(atoms=np.arange(layers)[:, None], points=np.zeros((layers, 1, 2)), thickness=a)
    positions = np.concatenate([np.column_stack([corner, np.full(len(corner), n * a)]) for n in range(layers)])
    q = 2 * np.pi / a * np.array([2 / copies, 0, 3 / layers])
    omega = 2 * 30 / a * np.sqrt(np.sum(np.sin(q * a / 2) ** 2))
    wave = 1e-3 * np.exp(1j * positions @ q)[:, None] * [0.6, 0, 0.8]
    energy, velocity = script.mode_energy(crystals[0], side, wave.real, (-1j * omega * wave).real, mass, a * np.eye(3))
    assert energy.sum() == pytest.approx(script.EV * mass * len(wave) * omega ** 2 * 1e-6 / 2)
    mean = np.einsum('qn,qna->a', energy, velocity) / energy.sum()
    assert mean == pytest.approx(30 ** 2 / a * np.sin(q * a) / omega)

    q = np.array([0.02, 0, 0.03])
    omega = 30 * np.linalg.norm(q)
    found = script.beams(crystals[1], q, omega, a)
    sine = q[0] / np.linalg.norm(q) * 20 / 30
    assert found[0, 2] / np.linalg.norm(found[0, 2:]) == pytest.approx(sine, rel=5e-3)


def test_packet_3d_data(tmp_path):
    """In the stored tables, packets follow the harmonic motion, agree with the Green's function and keep their energy"""
    folder = EXAMPLES / 'Ex9-Wavepacket-3D'
    plot = load(folder / 'PLOT.py')
    for name in ('bulk-L', 'bulk-T111'):
        data = plot.table(folder / 'Datafiles', f'{name}.csv')
        assert data['distance'].max() < 0.03
        for axis in 'xyz':
            assert data[f'lammps_way_{axis}'] == pytest.approx(data[f'exact_way_{axis}'], abs=0.2)
            assert data[f'lammps_width_{axis}'] == pytest.approx(data[f'exact_width_{axis}'], rel=0.02)
    for name in plot.CASES:
        packet, beams = (plot.table(folder / 'Datafiles', f'{name}-{x}.csv') for x in ('packet', 'beams'))
        assert packet['kinetic_share'] == pytest.approx(packet['green'], abs=0.005)
        assert beams['energy'].sum() == pytest.approx(1, abs=0.01)
        strong = beams['energy'] > 0.1
        for axis in 'xz':
            assert beams[f'v{axis}_angstrom_per_ps'][strong] == pytest.approx(
                beams[f'refracted_v{axis}_angstrom_per_ps'][strong], abs=3)
    plot.main(folder / 'Datafiles', tmp_path)
    assert len(list(tmp_path.glob('wavepacket_3d*.png'))) == 2


def test_packet_3d_waves():
    """The stored atoms show waves with the wave vector of the packet, and its polarization"""
    plot = load(EXAMPLES / 'Ex9-Wavepacket-3D' / 'PLOT.py')
    folder, scan = EXAMPLES / 'Ex9-Wavepacket-3D' / 'Datafiles', np.linspace(-0.6, 0.6, 121)
    for name, polarization in (('ge-L0', [0, 0, 1]), ('ge-T0', [1, 0, 0]), ('ge-T35', [0, 1, 0]), ('ge-L35', None)):
        with np.load(folder / f'{name}-wave.npz') as data:
            found = data['polarization']
        center = np.array([plot.table(folder, f'{name}-packet.csv')[f'q{a}'][0] for a in 'xyz'])
        if polarization is None:  # Close to the wave vector, but not along it
            assert found @ center / np.linalg.norm(center) > 0.97
        else:
            assert found == pytest.approx(polarization, abs=1e-6)
        (z, x, y, displacement, time), = plot.atoms(folder, name, (0,))[0]
        assert time == 0 and 4.8e-4 < np.abs(displacement).max() < 5e-4 * np.sqrt(2)  # 5e-4 for each component
        for wave, other, position, away in ((center[2], center[0], z, x), (center[0], center[2], x, z)):
            strength = [np.abs(np.sum(displacement * np.exp(-1j * (q * position + other * away)))) for q in scan]
            assert abs(scan[np.argmax(strength)]) == pytest.approx(wave, abs=0.02)  # Without a phase, q and -q are equal


def test_hole_structures(monkeypatch, tmp_path):
    """The relaxed slab goes to the right atoms of the box, and the atoms are in the order of wavepacket_3d"""
    script = load(EXAMPLES / 'Ex10-Hole-Scattering' / 'SCATTER.py')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(script, 'SIZE', np.array([14, 4, 16]))
    monkeypatch.setattr(script, 'MIDDLE', 7)
    monkeypatch.setattr(script, 'HOLES', (4, 12))
    ideal, _, kept, box = script.slab('small2')
    # Move each atom by a displacement that repeats after two cells along y, and write it as LAMMPS does
    def moved(x):
        phase = 2 * np.pi * x / box
        return 0.05 * np.sin(phase + [0, 1, 2]) + 0.02 * np.cos(phase[:, [1, 2, 0]])
    rows = np.column_stack([np.arange(1, kept.sum() + 1), np.ones(kept.sum()), (ideal + moved(ideal))[kept]])
    with open('dump.small2', 'w') as file:
        file.write(f'ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n{len(rows)}\nITEM: BOX BOUNDS pp pp pp\n')
        file.writelines(f'0 {b}\n' for b in box)
        file.write('ITEM: ATOMS id type xu yu zu\n')
        np.savetxt(file, rows, fmt='%d %d %.12f %.12f %.12f')
    stay, positions = script.at_rest('small2')
    perfect, types = script.sites(script.SIZE)
    assert stay.sum() == 2 * kept.sum()
    assert positions == pytest.approx((perfect + moved(perfect))[stay], abs=1e-9)
    assert np.sum(types[stay] == 1) + np.sum(types[stay] == 2) == len(positions)

    spring = 1e27 * np.eye(6)
    vectors = script.LATTICE * np.vstack([np.zeros(3), script.FCC[1:], -script.FCC[1:],
                                          [[.5, -.5, 0], [.5, 0, -.5], [0, .5, -.5], [-.5, .5, 0], [-.5, 0, .5], [0, -.5, .5]]])
    fcc = Crystal(np.array([12 * spring + np.diag([1, 1, 1, 2, 2, 2]) * 1e26] + 12 * [-spring]), vectors, np.zeros(13))
    monkeypatch.setattr(script, 'crystal', lambda: fcc)
    with pytest.warns(RuntimeWarning):
        assert script.packet('none-T')['positions'] == pytest.approx(perfect, abs=1e-9)


def test_hole_data(tmp_path):
    """In the stored tables, all energy is accounted for, nothing comes back without a hole, and the figures draw"""
    folder = EXAMPLES / 'Ex10-Hole-Scattering'
    plot = load(folder / 'PLOT.py')
    for case in [f'{s}-{p}' for s in plot.NAMES for p in 'LT'] + [f'{s}-L-gap' for s in ('none', 'small2', 'large2')]:
        data = plot.table(folder / 'Datafiles', f'{case}')
        total = sum(data[key] for key in ('reflected', 'transmitted', 'sideways', 'inside'))
        assert total == pytest.approx(1, abs=1e-4)
        assert data['closure'][-1] == pytest.approx(1, abs=0.005)
        if case in ('none-L', 'none-T'):
            assert data['reflected'][-1] < 1e-3 and data['transmitted'][-1] > 0.995
    reflected = [plot.table(folder / 'Datafiles', f'{s}-L')['reflected'][-1] for s in ('none', 'small', 'large')]
    assert reflected == sorted(reflected)
    plot.main(folder / 'Datafiles', tmp_path)
    assert len(list(tmp_path.glob('hole_scattering*.png'))) == 3


def test_confined_conductivity(capsys):
    script = load(EXAMPLES / 'Ex11-Confined-Conductivity' / 'CONDUCTIVITY.py')
    result = script.main(sizes=np.array([1e-8, 1e-6, 1e-2]))
    bulk = script.load_silicon().kappa.sum()
    assert 100 < bulk < 160
    for values in result.values():
        assert np.all(np.diff(values) > 0)
        assert values[-1] == pytest.approx(bulk, rel=0.01)
    assert np.all(result['film, along'] > result['square wire'])
    assert 'round wire' in capsys.readouterr().out


def test_phonon_spectrum(tmp_path, capsys):
    """Stored spectrum of Stillinger-Weber silicon, the ray tracing with it, one mean free path, and the script that trims"""
    folder = EXAMPLES / 'Ex15-Phonon-Spectrum'
    script, file = load(folder / 'SPECTRUM.py'), folder / 'Datafiles' / 'sw-silicon-kappa-m313131.hdf5'
    isotopes, one_mass = (script.load_phono3py(file, 300, isotopes=choice).kappa.sum() for choice in (True, False))
    assert isotopes == pytest.approx(504.3, abs=0.5) and one_mass == pytest.approx(594, abs=1)

    results = script.main(file, classical=True, isotopes=False, phonons=500)
    printed = capsys.readouterr().out
    assert 'bulk 630.7' in printed and 'Percent of the heat' in printed
    for aligned, staggered in zip(results['aligned'], results['staggered']):
        assert 0 < aligned.kappa < staggered.kappa < 631
    one = script.main(mean_free_path=0, phonons=500)
    assert 'One mean free path' in capsys.readouterr().out
    assert all(len(run.suppression) == 1 for runs in one.values() for run in runs)

    load(folder / 'TRIM.py').main(file, tmp_path / 'again.hdf5')
    assert script.load_phono3py(tmp_path / 'again.hdf5', 300).kappa.sum() == pytest.approx(isotopes)


def test_re_emission_comparison(capsys, monkeypatch):
    """The changes let less heat through dense rows of pores and make the dip deeper"""
    script = load(EXAMPLES / 'Ex12-Re-emission' / 'COMPARE.py')
    monkeypatch.setattr(script, 'ProcessPoolExecutor', ThreadPoolExecutor)  # Other processes cannot import the script
    gray, crystal = script.main(400, 0, [('DiffCyli', 1.0, 2.5)], [('aligned', None, 1.0)], [54.3e-9])
    for lines in gray.values():
        assert np.all(lines[1:3, 0] < lines[0, 0] + 3 * np.hypot(lines[1:3, 1], lines[0, 1]))
        assert lines[3, 0] < 0.6 * lines[0, 0]
        assert lines[3, 2] < -0.15
    assert gray['DiffCyli', 1.0, 2.5][3, 0] == pytest.approx(0, abs=1e-9)  # The cylinders touch
    assert np.isnan(gray['aligned', None, 1.0][4, 0])
    assert crystal['aligned', 'all'][0, 0] < 0.7 * crystal['aligned', 'published'][0, 0]
    assert 'published' in capsys.readouterr().out


def test_normal_collisions(capsys, monkeypatch):
    """Normal collisions that conserve momentum let more heat through, but little more in silicon"""
    script = load(EXAMPLES / 'Ex13-Normal-Collisions' / 'NORMAL.py')
    monkeypatch.setattr(script, 'ProcessPoolExecutor', ThreadPoolExecutor)  # Other processes cannot import the script
    tables, runs = script.main(500, 0, [(1.0, 0.8)])
    for silicon, gray in tables.values():
        assert all(0 < run.gain < 0.06 for run in silicon.values())
        assert gray[0.1, 0.8].gain > 0.4
    assert runs['aligned', 1.0, 0.8].acf.min() < -0.15
    assert 'Silicon' in capsys.readouterr().out


def test_rough_pores(capsys, monkeypatch):
    """Smoother pores let more heat through, at every size"""
    script = load(EXAMPLES / 'Ex16-Rough-Pores' / 'ROUGHNESS.py')
    monkeypatch.setattr(script, 'ProcessPoolExecutor', ThreadPoolExecutor)
    monkeypatch.setattr(script, 'KN', np.logspace(-2, 2, 7))
    runs, dips = script.main(phonons=500)
    for run in runs.values():
        for spacing in script.SPACINGS:
            mirror, middle, diffuse = (run.scaled(spacing, script.ROUGHNESS[i]) for i in (0, 3, -1))
            assert mirror.kappa > diffuse.kappa
            assert middle.kappa < mirror.kappa + 3 * np.hypot(mirror.kappa_se, middle.kappa_se)
    assert len(dips) == len(script.ROUGHNESS)
    assert 'median 1.9 nm' in capsys.readouterr().out


@pytest.fixture
def pore_row_scripts(monkeypatch):
    monkeypatch.syspath_prepend(EXAMPLES / 'Ex14-Pore-Row')
    names = ('STRUCTURE', 'TABLE', 'PACKET', 'CONDUCTIVITY', 'PLOT')
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield SimpleNamespace(**{name: importlib.import_module(name) for name in names})
    for name in names:
        sys.modules.pop(name, None)


def test_pore_row_structure(pore_row_scripts):
    """A center of inversion, atoms with two or more bonds, and the blocked fraction near the nominal one"""
    structure = pore_row_scripts.STRUCTURE
    for case in ('small', 'narrow', 'large'):
        positions, kept, box = structure.row(case)
        pitch, diameter, _ = structure.CASES[case]
        assert structure.blocked(case) == pytest.approx(diameter / pitch, abs=0.03)
        atoms = positions[kept]
        center = np.array([pitch // 2 * structure.STEP, structure.STEP / 4, box[2] / 2 + structure.LATTICE / 8])
        mirrored = (2 * center - atoms - atoms[:, None]) / box
        mirrored = (mirrored - np.round(mirrored)) * box
        inner = np.abs(atoms[:, 2] - center[2]) < box[2] / 2 - 2 * structure.LAYER
        assert np.linalg.norm(mirrored, axis=2).min(axis=0)[inner].max() < 1e-6


def test_pore_row_data(pore_row_scripts, tmp_path):
    """The stored tables: LAMMPS and the Green's function agree, waves pass where they are long, and the figure"""
    data = EXAMPLES / 'Ex14-Pore-Row' / 'Datafiles'
    files = sorted(data.glob('packet.*.csv'))
    assert len(files) == len(pore_row_scripts.PACKET.PACKETS)
    for file in files:
        rows = np.genfromtxt(file, delimiter=',', names=True)
        assert np.abs(rows['lammps'] - rows['green']).max() < 0.01, file
    for case in ('small', 'narrow', 'large'):
        spectrum = np.genfromtxt(data / f'spectrum.{case}.csv', delimiter=',', names=True)
        assert spectrum['wave'][0] > 1.5 * spectrum['rough'][0]
        table = np.genfromtxt(data / f'conductivity.{case}.csv', delimiter=',', names=True)
        assert np.all(table['wave'] < table['mirror_isotropic'] + 3 * table['wave_se'])
        assert np.all(np.diff(table['wave']) > 0)
    omega = 2 * np.pi * np.array([0.1, 1.0, 10.0])
    tau = pore_row_scripts.CONDUCTIVITY.lifetimes(omega)
    assert np.all(np.diff(tau[:2]) < 0) and tau[1] == pytest.approx(860, rel=0.1)
    pore_row_scripts.PLOT.main(data, tmp_path / 'figure.png')
    assert (tmp_path / 'figure.png').exists()


def test_pore_stack_data(monkeypatch, tmp_path):
    """The stored tables: more rows hold heat longer, the dip needs narrow necks if waves interfere, and the figure"""
    folder = EXAMPLES / 'Ex17-Pore-Stack'
    monkeypatch.syspath_prepend(folder)
    monkeypatch.delitem(sys.modules, 'PLOT', raising=False)
    plot = importlib.import_module('PLOT')
    data = folder / 'Datafiles'
    for case in ('small', 'narrow'):
        for packet, _ in plot.WAVELENGTHS:
            for kind in ('wave', 'ray'):
                left = [plot.left(plot.packets(data, case, rows), packet, kind, 20) for rows in (2, 4, 8)]
                assert left[0] < left[1] - 0.1 < left[2] - 0.1
                wider = [plot.left(plot.packets(data, case, 2, gap), packet, kind, 20) for gap in (24, 72, 120)]
                assert np.all(np.diff(wider) > 0)
    dips = {(case, kind): plot.read(data, f'correlation.{case}.even.csv')[kind].min() / 7.04
            for case in ('small', 'narrow') for kind in ('wave', 'ray')}
    assert dips['narrow', 'wave'] < -0.08 and dips['narrow', 'ray'] < -0.12
    assert dips['small', 'wave'] > -0.01 > dips['small', 'ray']
    plot.main(data, tmp_path / 'figure.png')
    assert (tmp_path / 'figure.png').exists()
    sys.modules.pop('PLOT', None)


def test_transmission_angle_data(tmp_path):
    """The stored maps carry the conductance of Example 8, equal from both sides, and long waves are elastic"""
    folder = EXAMPLES / 'Ex18-Transmission-Angle'
    plot, other = load(folder / 'PLOT.py'), load(EXAMPLES / 'Ex8-Interface-Resistance' / 'PLOT.py')
    stored = other.table(EXAMPLES / 'Ex8-Interface-Resistance' / 'Datafiles', 'resistance.csv')
    for case in plot.CASES:
        system, direction, sample = case.split('-')
        passed = [plot.heat(folder / 'Datafiles', case, side)[1][0].sum() / 1e6 for side in (0, 1)]
        assert passed[0] == pytest.approx(passed[1], rel=0.01)
        own = other.chosen(stored, system=system, direction=direction, sample=sample, interface=0, temperature_K=300)
        assert passed[0] == pytest.approx(stored['h_MW/m2/K'][own][0], rel=0.03)
        long, lattice = (np.loadtxt(folder / 'Datafiles' / f'{name}.{case}.csv', delimiter=',', skiprows=1)
                         for name in ('elastic', 'long'))
        for side, wave, theta, angle, value in lattice:
            row = long[(long[:, 0] == side) & (long[:, 1] == wave) & (long[:, 2] == theta)][0]
            assert row[3:] == pytest.approx([angle, value], abs=0.1) and row[4] == pytest.approx(value, abs=0.005)
    plot.main(folder / 'Datafiles', tmp_path)
    assert len(list(tmp_path.glob('*.png'))) == 4


@pytest.fixture
def mixed_scripts(interface_scripts, monkeypatch):
    """The scripts of Example 19 use those of Example 8, and other examples have files with the same names"""
    folder = EXAMPLES / 'Ex19-Mixed-Interface'
    monkeypatch.syspath_prepend(folder)
    names = 'STRUCTURE', 'TABLE', 'PLOT', 'MIXED', 'MASSES'
    for name in names:
        sys.modules.pop(name, None)
    yield folder
    for name in names:
        sys.modules.pop(name, None)


@pytest.mark.parametrize('case, reach', [('mix2-001-flat', 0), ('mix4-001-d80s1', 8), ('mix4-001-a56s2', 2.8),
                                         ('mix6-001-r28l60s1', 8.4), ('mix4-001-d600s1', 60)])
def test_mixed_boxes(mixed_scripts, monkeypatch, case, reach):
    """Both interfaces have the same disorder, in the middle, and pure layers beside it on both sides"""
    structure = load(mixed_scripts / 'STRUCTURE.py')
    plane, thickness = np.eye(3) * 3.93, 2.779
    side = SimpleNamespace(thickness=thickness)
    monkeypatch.setattr(structure, 'read_box', lambda *_: (None, None, None, None, plane, (side, side)))
    positions, types, box = structure.build(case, 'flat')
    cells, layers = int(case[3]), structure.SYSTEMS[case.split('-')[0]]['layers']['001'][0]
    assert len(types) == 4 * cells ** 2 * layers and box[2, 2] == pytest.approx(2 * layers * thickness)
    assert np.mean(types == 2) == pytest.approx(0.5, abs=0.02)
    height = positions[:, 2] + thickness / 4  # Interfaces halfway between two planes of atoms
    for middle, sign in ((layers * thickness, 1), (0, -1)):
        away = height - middle
        away -= box[2, 2] * np.round(away / box[2, 2])
        near = np.abs(away) < layers * thickness / 2
        germanium = sign * away > 0
        wrong = near & ((types == 2) != germanium)
        assert wrong.any() == (reach > 0)
        assert not np.any(wrong & (np.abs(away) > reach + 1e-6))
        depth = structure.DEPTH[case.split('-')[0], '001'][0]
        assert depth * thickness > reach + 5 * thickness


def test_forces_of_almabte(mixed_scripts, tmp_path, monkeypatch):
    """Diamond lattice with springs k to the neighbors: m w^2 = 4 k (1 +- cos(q a / 4)) from Gamma to X"""
    masses = load(mixed_scripts / 'MASSES.py')
    monkeypatch.chdir(tmp_path)
    cell, spring = 5.5 * (1 - np.eye(3)) / 2, np.array([9.0, 6.0])  # [angstrom], [eV / angstrom^2]
    steps = np.array([(i, j, k) for k in range(5) for j in range(5) for i in range(5)])
    xyz = np.concatenate([steps, steps + 1 / 4]) / 5
    away = xyz[None] - xyz[:, None]
    away = (away - np.rint(away)) @ (5 * cell)
    length = np.linalg.norm(away, axis=2)
    for name, k in zip(('Si', 'Ge'), spring):
        fc2 = -k * (np.abs(length - 5.5 * np.sqrt(3) / 4) < 1e-6)
        fc2 -= np.diag(fc2.sum(axis=1))
        folder = tmp_path / name
        folder.mkdir()
        (folder / 'POSCAR').write_text('x\n 5.5\n' + '\n'.join(' '.join(map(str, row)) for row in cell / 5.5) + '\n')
        zero = '0 0 0\n'
        (folder / 'FORCE_CONSTANTS').write_text('250\n' + ''.join(
            f'{i + 1} {j + 1}\n{x} 0 0\n0 {x} 0\n0 0 {x}\n' if x else f'{i + 1} {j + 1}\n{zero * 3}'
            for i, row in enumerate(fc2) for j, x in enumerate(row)))
    masses.from_almabte('Si', 'Ge')
    crystals, basis, a = masses.both(tmp_path)
    assert a == pytest.approx(5.5) and basis[1] == pytest.approx([0, np.sqrt(2) * a / 4, a / 4])
    for crystal, k in zip(crystals, spring):
        squares = np.linalg.eigvalsh(crystal.matrix(np.zeros(3))) * masses.EV / 1e24
        folded = 4 * np.cos(np.pi / a * np.array([0, 1, 1, 2]) * a / 4)  # Gamma, twice half way, and X in a cell 2 a high
        assert squares == pytest.approx(np.sort(np.repeat(k * np.concatenate([4 + folded, 4 - folded]), 3)), abs=1e-4)
    one = masses.interface('sige', 'flat', 4, tmp_path)
    assert one.crystals[1].blocks * masses.MASSES[1] == pytest.approx(crystals[1].blocks)
    assert np.unique(one.masses) == pytest.approx(masses.MASSES)


def test_mixed_interface_data(mixed_scripts, tmp_path):
    """The stored tables: the flat interface is that of Example 8, and no other one passes more than the elastic limit"""
    data = mixed_scripts / 'Datafiles'
    plot = load(mixed_scripts / 'PLOT.py')
    room = {(r['system'], r['kind']): r for r in plot.rows(data / 'resistance.csv') if r['temperature_K'] == '300'}
    other = load(EXAMPLES / 'Ex8-Interface-Resistance' / 'PLOT.py')
    stored = other.table(EXAMPLES / 'Ex8-Interface-Resistance' / 'Datafiles', 'resistance.csv')
    own = other.chosen(stored, system='ge', direction='001', temperature_K=300)
    value = {key: float(r['R_m2K/GW']) for key, r in room.items()}
    assert value['mix2', 'flat'] == pytest.approx(stored['R_interface_m2K/GW'][own][0], rel=0.005)
    for r in plot.rows(data / 'total.csv.gz'):
        modes = min(float(r['modes_silicon_1/nm2']), float(r['modes_other_1/nm2']))
        assert float(r['transmission_1/nm2']) < modes + 0.02
    # The cell is large enough, thin mixing and roughness help, thick mixing does not
    for kind in ('d80', 'd300', 'a280'):
        assert value['mix4', kind] == pytest.approx(value['mix6', kind], rel=0.05)
    for key in (('mix6', 'd30'), ('mix6', 'd80'), ('mix6', 'a28'), ('mix6', 'r28l60')):
        assert float(room[key]['R_diffuse']) < value[key] < 0.95 * value['mix2', 'flat']
    assert value['mix6', 'd300'] > 1.5 * value['mix2', 'flat']
    # With DFT, germanium's own forces raise the resistance, and mixing over 0.8 nm brings it into the range of the experiment
    for kind in ('flat', 'd80'):
        assert value['sige6', kind] > 1.15 * value['almabte6', kind] > 1.15 * value['mix6' if kind == 'd80' else 'mix2', kind]
    assert plot.MEASURED[0] < value['sige6', 'd80'] < 0.9 * value['sige6', 'flat'] < plot.MEASURED[2]
    plot.main(data, tmp_path / 'figure.png')
    assert (tmp_path / 'figure.png').exists()


def test_membranes(capsys, monkeypatch):
    """Close to the published membranes, and pores at random places have no dip"""
    script = load(EXAMPLES / 'Ex20-Membranes' / 'MEMBRANES.py')
    points = {shape: script.POINTS[shape] for shape in
              (('aligned', 160, 42.5), ('aligned', 500, 213), ('staggered', 200, 62), ('staggered', 350, 110))}
    assert len(script.POINTS) == 112
    assert points['aligned', 500, 213] == (34.1, 1.0, 35.0)
    monkeypatch.setattr(script, 'ProcessPoolExecutor', lambda: ThreadPoolExecutor(1))  # More threads are slower here
    for name, value in {'POINTS': points, 'COLUMNS': {500: 9}, 'SAMPLES': {0.37: script.SAMPLES[0.37]}, 'SAMPLE_CELLS': 2,
                        'HOLES': 16, 'CELLS': 2, 'PORES': 24}.items():
        monkeypatch.setattr(script, name, value)
    holes, strip, samples, disorder = script.main(phonons=1300)
    plain = script.film(script.THICKNESS)
    assert plain / 123.9 == pytest.approx(script.PLAIN / script.BULK, abs=0.03)
    wide = 'aligned', 500, 213  # Lower without the rim of their membrane
    for shape in points:
        kappa, error = (strip if shape == wide else holes)[shape]
        assert kappa / plain == pytest.approx(points[shape][0] / script.PLAIN, abs=0.05 + 3 * error / plain)
    assert strip[wide][0] > holes[wide][0] + 3 * np.hypot(strip[wide][1], holes[wide][1])
    for porosity, values in samples.items():
        assert script.sample(porosity).porosity == pytest.approx(porosity)
        assert values.mean() == pytest.approx(script.RANDOM[porosity][0], rel=0.2)
    aligned, random = disorder['aligned'][0], disorder['random']
    assert all(one[0] > 2 * aligned[0] for one in random)
    assert aligned[2].min() < -0.04 < np.mean([one[2] for one in random], axis=0).min()
    assert 'root mean square' in capsys.readouterr().out


@pytest.fixture
def composite_scripts(monkeypatch):
    """The scripts of Example 21 import each other"""
    folder = EXAMPLES / 'Ex21-Composites'
    monkeypatch.syspath_prepend(folder)
    names = 'SPECTRA', 'SUPERLATTICE', 'NANOCOMPOSITE', 'PLOT'
    for name in names:
        sys.modules.pop(name, None)
    yield folder
    for name in names:
        sys.modules.pop(name, None)


def test_composites(composite_scripts, tmp_path):
    """Short runs without the table of waves agree with the stored tables, which PLOT.py draws"""
    nanocomposite, plot = load(composite_scripts / 'NANOCOMPOSITE.py'), load(composite_scripts / 'PLOT.py')
    superlattice = nanocomposite.SUPERLATTICE
    data = composite_scripts / 'Datafiles'
    stored = plot.rows(data / 'superlattice.csv')
    known = {(row['model'], float(row['period_nm'])): row for row in stored}
    superlattice.known = superlattice.contacts('', 300.0)
    assert set(superlattice.known) == {'angles', 'mean', 'diffuse'}
    for model in ('angles', 'diffuse'):
        for period in (10, 200):
            (_, _, kappa, error, along, along_se), warmth = superlattice.transport((model, period, 5000))
            row = known[model, period]
            assert kappa == pytest.approx(float(row['kappa']), abs=5 * np.hypot(error, float(row['kappa_se'])))
            assert along == pytest.approx(float(row['along']), abs=5 * np.hypot(along_se, float(row['along_se'])))
            assert len(warmth) == 2
    acf, _ = superlattice.correlation(('diffuse', 10, 200, 1))
    assert len(acf) == len(superlattice.TIME)
    own = plot.rows(data / 'nanocomposite.csv')
    for shape, order, size in (('sphere', 'cubic', 10), ('cylinder', 'cubic', 100), ('sphere', 'random1', 10)):
        job = shape, order, size, 0.2, 'angles', 2000
        assert job[:5] in {one[:5] for one in nanocomposite.jobs(1)}
        *_, kappa, error = nanocomposite.one(job)
        row = next(r for r in own if (r['shape'], r['order'], r['diameter_nm'], r['fraction'], r['model'])
                   == (shape, order, str(size), '0.2', 'angles'))
        assert kappa == pytest.approx(float(row['kappa']), abs=5 * np.hypot(error, float(row['kappa_se'])))
    # Phonons that pass one interface pass the next one too: more heat than through resistances in series
    for period in (10, 50, 100):
        assert float(known['waves', period]['kappa']) > 1.5 * float(known['series', period]['kappa'])
    plot.main(data, tmp_path / 'figure.png')
    assert (tmp_path / 'figure.png').exists()


@pytest.fixture
def warm_scripts(monkeypatch):
    folder = EXAMPLES / 'Ex22-Warm-Packet'
    monkeypatch.syspath_prepend(EXAMPLES / 'Ex14-Pore-Row')
    names = 'STRUCTURE', 'TABLE', 'PACKET', 'PLOT'
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield SimpleNamespace(WARM=load(folder / 'WARM.py'), PLOT=load(folder / 'PLOT.py'), data=folder / 'Datafiles')
    for name in names:
        sys.modules.pop(name, None)


def test_warm_packet_modes(warm_scripts):
    """The amplitudes hold the energy that interfacephonons.interface_conductance finds in each mode, and are linear in the motion"""
    script = warm_scripts.WARM
    cells, layers, rng = 3, 6, np.random.default_rng(5)
    size, step = 2 * cells, script.LATTICE / np.sqrt(2)
    spring = 1e25 * np.block([[np.eye(3), -0.5 * np.eye(3)], [-0.5 * np.eye(3), np.eye(3)]])
    vectors = np.array([[0, 0, 0], [step, 0, 0], [-step, 0, 0], [0, 0, script.LAYER], [0, 0, -script.LAYER]])
    crystal = Crystal(np.array([4 * spring + 1e25 * np.diag([1, 2, 3, 1, 2, 3])] + 4 * [-spring]), vectors, np.zeros(5))
    corners = np.array([[n * step, 0, m * script.LAYER] for m in range(2 * layers) for n in range(cells)])
    positions = np.repeat(corners, 2, axis=0)
    packet = SimpleNamespace(cells=cells, layers=layers, wide=len(positions), box=np.array([cells * step, step, 1e3]),
                             crystal=crystal, positions=positions)
    modes = script.Modes(packet)
    states = rng.normal(size=(2, len(positions), 6))
    found = modes.energy(modes.amplitudes(states[0])).reshape(2, cells, 6)
    for side in (0, 1):
        atoms = modes.atoms[side].ravel()
        for order in range(cells):
            fold = np.array([[2 * np.pi * order / packet.box[0], 0]])
            energy = script.PACKET.crystal_mode_energy(
                states[0][atoms, :3], states[0][atoms, 3:], np.full(2, script.MASS), crystal,
                positions[atoms].reshape(layers, size, 3)[:, ::2, :2], fold, script.LAYER, padding=2)[2]
            expected = energy.reshape(-1, 6).sum(axis=0)
            if order == 0:
                expected[:2] = expected[:2].sum(), 0
            assert found[side, order] == pytest.approx(expected)
    both = modes.amplitudes(states[0] - 2 * states[1])
    assert both == pytest.approx(modes.amplitudes(states[0]) - 2 * modes.amplitudes(states[1]))
    whole = script.Modes(packet, whole=True)
    assert whole.keys[-1] == (0, cells - 1, 5) and whole.atoms.size == len(positions)


def test_warm_packet_lifetimes(warm_scripts):
    """The stored lifetimes have the symmetry of the crystal, and those of the bands that are equal along [001] agree"""
    script = warm_scripts.WARM
    table = script.Lifetimes(warm_scripts.data / 'lifetimes.csv')
    wave = np.array([0.2, 0.1, 0.7])
    for same in ([-0.2, 0.1, 0.7], [0.1, 0.2, 0.7], [0.2, 0.1, -0.7], [0.2, 0.1, 0.7 + 4 * np.pi / script.LATTICE]):
        for band in range(6):
            assert table(same, band) == pytest.approx(table(wave, band), rel=1e-3)
    assert table([0, 0, 0.2], 2) > 5 * table([0, 0, 0.95], 2)  # Long waves live longer


def test_warm_packet_profile(warm_scripts, tmp_path):
    """Twice the kinetic energy of each layer, and snapshots only where all three runs are there"""
    script = warm_scripts.WARM
    (tmp_path / 'profile.row.1.1.-1').write_text('# a\n# b\n0 2 8\n1 4 0.5\n2 4 0.25\n50 2 8\n1 4 1\n2 4 0\n')
    assert script.read_profile(tmp_path / 'profile.row.1.1.-1') == pytest.approx(np.array([[4, 2], [8, 0]]))
    (tmp_path / 'energy.row.1').write_text('1 0 -5\n1 1 -3\n1 -1 -2\n2 0 -5\n2 1 -3\n')
    (tmp_path / 'energy.row.0').write_text('1 0 -5\n')
    assert list(script.snapshots('row', tmp_path)) == [('row.1.1', {0: -5, 1: -3, -1: -2})]


def test_warm_packet_data(warm_scripts, tmp_path):
    """The stored tables: 0 K agrees with the S matrix, 300 K is up to 15 % below the model, and the figure"""
    data = warm_scripts.data
    waves = np.genfromtxt(data / 'waves.row.csv', delimiter=',', names=True)
    assert np.abs(waves['lammps_0K'] - waves['green_0K']).max() < 0.003
    row = np.genfromtxt(data / 'decay.row.csv', delimiter=',', names=True)
    at = np.argmin(np.abs(row['time_ps'] - warm_scripts.WARM.TIME))
    for side, name in ((0, 'back'), (1, 'passed')):
        part = waves[waves['side'] == side]
        assert part['model_300K'].sum() == pytest.approx(row[f'model_{name}'][at], abs=2e-3)
        assert part['lammps_300K'].sum() == pytest.approx(row[f'waves_{name}'][at], abs=2e-3)
        assert np.all(row[f'waves_{name}'] < row[f'model_{name}'])
        assert np.all(row[f'waves_{name}'] > 0.85 * row[f'model_{name}'])
    assert row['all_both'] == pytest.approx(1, abs=0.02)  # Collisions keep the energy
    assert np.all(row['all_back'] > row['all_0K_back'] + 0.1)
    crystal = np.genfromtxt(data / 'decay.crystal.csv', delimiter=',', names=True)
    assert np.all(np.abs(crystal['waves'] - crystal['model']) < 0.03)
    warm_scripts.PLOT.main(data, tmp_path / 'figure.png')
    assert (tmp_path / 'figure.png').exists()


def test_warm_packet_atoms(warm_scripts, tmp_path):
    """The displacements of the pictures in 3D: the same packet at the start, less of it at 300 K, and the figure"""
    data = warm_scripts.data
    with np.load(data / 'atoms.row.npz') as pictures:
        cold, one, mean = (1e-5 * pictures[name] for name in ('cold', 'one', 'mean'))
        height, times = pictures['position'][:, 2], pictures['time']
    assert times == pytest.approx(warm_scripts.WARM.SHOWN)
    assert np.abs(cold[0]).max() == pytest.approx(warm_scripts.WARM.SIZE, rel=1e-3)
    assert mean[0] == pytest.approx(cold[0], abs=2e-5) and one[0] == pytest.approx(np.tile(cold[0], (8, 1)), abs=2e-5)
    assert np.all(height[np.abs(cold[0]) > 1e-3] < 0)  # Before the row
    passed = height > 50
    share = np.sum(mean[-1][passed] ** 2) / np.sum(cold[-1][passed] ** 2)
    assert 0.35 < share < 0.55  # 0.45 of the energy is still a wave
    # Along the pores the wave is the same in each period of the box, and what collisions made of it is not
    assert one[-1].std(axis=0).mean() > 10 * one[0].std(axis=0).mean()
    warm_scripts.PLOT.atoms(data, tmp_path / 'figure.png')
    assert (tmp_path / 'figure_atoms.png').exists()


@pytest.fixture
def green_kubo_scripts():
    """The scripts of Example 23"""
    folder = EXAMPLES / 'Ex23-Green-Kubo-MD'
    return SimpleNamespace(**{name: load(folder / f'{name}.py') for name in ('CHECK', 'COMPARE', 'PLOT')})


def test_green_kubo_comparison(green_kubo_scripts, tmp_path, capsys):
    """Everything but the LAMMPS runs: a current with a known auto-correlation goes through, next to the ray tracing"""
    script = green_kubo_scripts.COMPARE
    rng = np.random.default_rng(5)
    num, tau = 30000, 100  # Values of the current, 20 fs apart, and their correlation time
    a, volume, atoms, full = 5.44, 5e5, 21600, 24000
    size = 2000.0  # [eV angstrom/ps]
    for layout in ('none', 'aligned'):
        for seed in (1, 2):
            current = rng.normal(size=(num, 6)) * np.sqrt(1 - np.exp(-2 / tau))
            for i in range(1, num):
                current[i] += np.exp(-1 / tau) * current[i - 1]
            current[:, 3:] = 2 * current[:, :3]
            table = np.column_stack([10 * np.arange(num), size * current])
            (tmp_path / f'cell.small-{layout}.{seed}').write_text(f'{a} {volume} {atoms} {full}\n')
            np.savetxt(tmp_path / f'current.small-{layout}.{seed}.0', table[:20001])
            np.savetxt(tmp_path / f'current.small-{layout}.{seed}.200000', table[20000:])
    assert script.compare('small', tmp_path, 'staggered') is None
    kappa = (size * 1.602177e-19 * 1e2) ** 2 / (volume * atoms / full * 1e-30 * 1.380649e-23 * 300 ** 2) * 2e-12
    for layout in ('none', 'aligned'):
        table = script.compare('small', tmp_path, layout, max_time=10e-12, num_phonons=600)
        values = dict(zip(script.COLUMNS, table.T))
        assert values['kappa'][-1] == pytest.approx(kappa, abs=4 * values['kappa_se'][-1])
        assert values['usual'] == pytest.approx(4 * values['md'])
        assert values['rays'][0] == pytest.approx(8.0, rel=0.15)
    assert values['rays'][8:18].mean() < 0  # The dip of aligned pores 27 nm apart
    text = capsys.readouterr().out
    assert 'radius 2.74 nm' not in text and 'porosity 0.100' in text and '1.2 ns' in text

    plot = green_kubo_scripts.PLOT
    tables = plot.read(tmp_path, 'small')
    assert list(tables) == ['none', 'aligned']
    fig = plot.figure(tables)
    assert len(fig.axes) == 4
    fig.savefig(tmp_path / 'figure.png')


def test_green_kubo_check(green_kubo_scripts):
    """The derivative of the energy moment has no error, and a current that is 10 % too large has 10 %"""
    step = green_kubo_scripts.CHECK.STEP
    time = step * np.arange(2000)
    moment, current = np.sin(20 * time), 20 * np.cos(20 * time)
    table = np.column_stack([time / step, moment, moment, current, current, 1.1 * current, 1.1 * current])
    errors = green_kubo_scripts.CHECK.errors(table)
    assert np.all(errors['heat/current/sw'] < 1e-4)
    assert errors['heat/flux'] == pytest.approx([0.1, 0.1], rel=1e-3)
