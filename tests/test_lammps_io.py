import numpy as np
import pytest
from conftest import simple_cubic

from interfacephonons import lammps_io


def write_dump(path, frames, columns, bounds='0 1\n0 1\n0 1'):
    with open(path, 'w') as file:
        for step, rows in enumerate(frames):
            file.write(f"ITEM: TIMESTEP\n{step}\nITEM: NUMBER OF ATOMS\n{len(rows)}\n"
                       f"ITEM: BOX BOUNDS pp pp pp\n{bounds}\nITEM: ATOMS {columns}\n")
            file.writelines(' '.join(f'{x:.12g}' for x in row) + '\n' for row in rows)


def test_hessian_from_central_differences(tmp_path):
    """The even term of the force, here 1e24 1/s^2, cancels between the displacements +delta and -delta"""
    hessian, _ = simple_cubic(3)
    ids = np.arange(27, 0, -1)  # Not in order
    frames = [np.zeros((27, 3))]
    for row in hessian:
        frames += [1e24 + row.reshape(27, 3), 1e24 - row.reshape(27, 3)]
    write_dump(tmp_path / 'forces', [np.column_stack([ids, f[ids - 1]]) for f in frames], 'id v_Kx v_Ky v_Kz')
    assert lammps_io.hessian_from_force_dump(tmp_path / 'forces') == pytest.approx(hessian, abs=1e-9 * 1e27)

    write_dump(tmp_path / 'short', [np.column_stack([ids, f[ids - 1]]) for f in frames[:-1]], 'id v_Kx v_Ky v_Kz')
    with pytest.raises(ValueError, match='162 displaced frames, found 161'):
        lammps_io.hessian_from_force_dump(tmp_path / 'short')


def test_box_of_a_tilted_cell():
    """Corners of the cell with edges (4, 0, 0), (-1, 3, 0) and (2, 1, 5) and origin (10, 20, 30)"""
    edges = np.array([[4, 0, 0], [-1, 3, 0], [2, 1, 5]])
    corners = np.array([10, 20, 30]) + np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) @ edges
    bounds = np.column_stack([corners.min(axis=0), corners.max(axis=0), [-1, 2, 1]])
    limits, tilt = lammps_io.box_from_bounds(bounds)
    assert limits == pytest.approx(np.array([[10, 14], [20, 23], [30, 35]]))
    assert tilt == pytest.approx([-1, 2, 1])


def test_data_file(tmp_path):
    positions, velocities = np.random.default_rng(0).normal(size=(2, 4, 3))
    limits = np.array([[0, 4], [0, 3], [0, 5]])
    lammps_io.write_data(tmp_path / 'data', limits, [1, 2, 0], [1, 1, 2, 2], positions, velocities, [28.08, 72.61])
    head, atoms, speeds = (tmp_path / 'data').read_text().replace('Velocities', 'Atoms  # atomic').split(
        'Atoms  # atomic')
    for line in ('4 atoms', '2 atom types', '0 4 xlo xhi', '1 2 0 xy xz yz', '2 72.61'):
        assert line in head.splitlines()
    atoms, speeds = (np.array([row.split() for row in part.split('\n') if row], dtype=float)
                     for part in (atoms, speeds))
    assert atoms == pytest.approx(np.column_stack([[1, 2, 3, 4], [1, 1, 2, 2], positions]))
    assert speeds == pytest.approx(np.column_stack([[1, 2, 3, 4], velocities]))
    with pytest.raises(ValueError):
        lammps_io.write_data(tmp_path / 'data', limits, [1, 2, 0], [1, 1], positions, velocities, [28.08])


def test_equipartition():
    """Each velocity component at sqrt(kB T / m) is the temperature T. SI values, 1 angstrom/ps = 100 m/s"""
    mass = np.array([28.08, 72.61])
    speed = np.sqrt(1.380649e-23 * 300 / (mass * 1.66053907e-27)) / 100
    assert lammps_io.kinetic_temperature(np.tile(speed, (3, 1)).T, mass) == pytest.approx(300)


def test_layer_average(tmp_path):
    rows = np.column_stack([[4, 3, 2, 1], [40, 30, 20, 10]])
    write_dump(tmp_path / 'dump', [rows, 2 * rows - [[4, 0], [3, 0], [2, 0], [1, 0]]], 'id c_KE')
    steps, average = lammps_io.layer_average(tmp_path / 'dump', 'c_KE', 2)
    assert steps.tolist() == [0, 1]
    assert average == pytest.approx(np.array([[15, 35], [30, 70]]))
