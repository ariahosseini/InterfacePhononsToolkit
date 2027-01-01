"""examples/Tutorial.ipynb: its code runs, its text agrees with the results, and its links point to sections that exist"""

import json
import re
import shutil
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

matplotlib.use('Agg')
ROOT = Path(__file__).parents[1]
CELLS = [(cell['cell_type'], ''.join(cell['source']))
         for cell in json.loads((ROOT / 'examples' / 'Tutorial.ipynb').read_text(encoding='utf-8'))['cells']]
LMP = shutil.which('lmp') or shutil.which('lmp', path=Path(sys.executable).parent)


def run(monkeypatch, first=None, last=None):
    """Run the setup and the code from the cell with the heading "first" up to the one with the heading "last" """
    monkeypatch.chdir(ROOT / 'examples')
    names, on = {}, True
    for number, (kind, text) in enumerate(CELLS):
        headings = re.findall(r'^#+ (.+)$', text, re.MULTILINE) if kind == 'markdown' else []
        if any(heading.startswith('1. ') for heading in headings):
            on = first is None
        on = (on or first in headings) and (last is None or last not in headings)
        if kind == 'code' and on:
            exec(compile(text, f'cell {number} of Tutorial.ipynb', 'exec'), names)
            plt.close('all')
    return names


@pytest.mark.skipif(LMP is None, reason='needs LAMMPS: pip install lammps mpich')
def test_packet_at_the_interface(monkeypatch):
    names = run(monkeypatch, last='A packet in three dimensions')
    shutil.rmtree(names['WORK'])
    assert names['transmission'] == pytest.approx(names['expected'], abs=1e-3)  # The Green's function is exact
    assert 0.8 < names['transmission'] < 0.95


def test_packets_in_three_dimensions(monkeypatch):
    names = run(monkeypatch, 'A packet in three dimensions', '2. Green-Kubo ray tracing between pores')
    packet, velocity = names['packet'], names['velocity']
    energy = np.sum(packet['velocities'] ** 2, axis=1)
    center = np.average(packet['positions'][:, 2], weights=energy)
    assert center == pytest.approx(50 + velocity[2] * 1.6, abs=0.1)     # [angstrom], at the last time of the figure [ps]
    assert len(packet['positions']) == pytest.approx(200000, rel=0.02)  # As the text says


def test_ray_tracing(monkeypatch):
    names = run(monkeypatch, '2. Green-Kubo ray tracing between pores')
    # The path of the single phonon stays out of the pores
    pores = names['aligned']
    offset = names['path'] - np.round(names['path'] / [pores.spacing, pores.pitch]) * [pores.spacing, pores.pitch]
    assert np.linalg.norm(offset, axis=1).min() > pores.radius * (1 - 1e-6)
    # Only the aligned pores have a dip, and the integral agrees with the displacement
    bulk = names['v_g'] ** 2 / 3
    lowest = {name: result.acf[:, 0].min() / bulk for name, (result, _) in names['runs'].items()}
    assert lowest['Aligned pores'] < -0.15
    assert lowest['Staggered pores'] > -0.05
    for result, _ in names['runs'].values():
        assert result.kappa_time[-1, 0] == pytest.approx(result.kappa_cv[0], rel=0.15)
    # Pores take the heat from the low frequencies
    low, without, left = names['low'], names['without'], names['left']
    assert left[low].sum() / left.sum() < 0.5 * without[low].sum() / without.sum()


def test_links_to_the_readme():
    headings = re.findall(r'^#+ (.+)$', (ROOT / 'README.md').read_text(encoding='utf-8'), re.MULTILINE)
    anchors = {re.sub(r'[^\w\- ]', '', title.lower()).replace(' ', '-') for title in headings} | {'readme'}
    text = '\n'.join(text for kind, text in CELLS if kind == 'markdown')
    links = re.findall(r'InterfacePhononsToolkit#([\w\-]+)', text)
    assert links and set(links) <= anchors
