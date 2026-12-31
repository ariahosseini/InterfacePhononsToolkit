"""
Si/Ge [001] interfaces with atomic mixing or roughness, in the form that the scripts of Example 8 read

usage: STRUCTURE.py <case> <reference>        in the folder with dump.<reference>, the relaxed flat interface of Example 8

A case is mix<cells>-001-<kind>, with cells x cells primitive cells in the plane (3.93 angstrom each). Kinds:

flat          nothing changed
d<w>s<n>      interdiffusion, concentration from 10 to 90 % over w/100 nm
a<t>s<n>      layer of 1:1 random alloy, t/100 nm thick
r<h>l<c>s<n>  rough and not mixed, rms height h/100 nm, correlation length c/100 nm

n is the seed. The box has two interfaces, which are two samples. Writes data.<case>-start, not relaxed.
"""

import re
import sys
from pathlib import Path

import numpy as np
from CRYSTALS import SYSTEMS, box_vectors, crystal, write
from INTERFACE import COPIES, DEPTH, read_box

from interfacephonons.mixed_interface import alloy_profile, interdiffusion_profile, mix, rough_height

LAYERS = 40  # Of each crystal in the box, 0.28 nm each. More if the disorder needs it
MARGIN = 6  # Layers without mixing on each side of the region of the Green's function


def register(case):

    """Tell the scripts of Example 8 about the system of this case, and return its cells and kind"""

    system, _, kind = case.split('-')
    cells = int(system[3:])
    depth = MARGIN + int(np.ceil(reach(kind) / 2.78))
    layers = max(LAYERS, 2 * depth + 4)
    SYSTEMS[system] = dict(SYSTEMS['ge'], cells=(cells, cells), layers={'001': (layers, layers)})
    COPIES[system] = 1 if cells > 3 else 3
    DEPTH[system, '001'] = depth, depth

    return cells, kind


def numbers(kind):
    """Letters and lengths [angstrom] of a kind, and the seed"""
    found = {letter: int(value) for letter, value in re.findall(r'([a-z])(\d+)', kind)}
    seed = found.pop('s', 0)
    return {letter: value / 10 for letter, value in found.items()}, seed


def reach(kind):
    """Height [angstrom] above and below the middle that the disorder can reach"""
    if kind == 'flat':
        return 0.0
    size, _ = numbers(kind)
    return 1.0 * size['d'] if 'd' in size else size['a'] / 2 if 'a' in size else 3.0 * size['r']


def upper_sites(kind, positions, middle, plane, rng):
    """True where the upper crystal is, for sites around an interface at the height "middle" """
    height = positions[:, 2] - middle
    if kind == 'flat':
        return height > 0
    size, _ = numbers(kind)
    if 'r' in size:
        return height > rough_height(positions[:, :2], plane, size['r'], size['l'], rng)
    profile = interdiffusion_profile(height, size['d']) if 'd' in size else alloy_profile(height, size['a'])
    profile[np.abs(height) > reach(kind)] = height[np.abs(height) > reach(kind)] > 0
    return mix(profile, np.round(height / 0.1), rng)


def build(case, reference, folder=Path('.')):

    """Positions, types and box vectors in rows [angstrom]"""

    cells, kind = register(case)
    layers = SYSTEMS[case.split('-')[0]]['layers']['001'][0]
    _, _, _, _, box, sides = read_box(reference, folder)
    plane = box[:2, :2] * cells
    positions, height = [], 0.0
    for side in sides:
        xyz, _, _ = crystal('001', cells, layers, box[:2, :2], side.thickness, (1, 1), height)
        positions.append(xyz)
        height += layers * side.thickness
    positions = np.concatenate(positions)
    rng = np.random.default_rng(numbers(kind)[1])
    # Halfway between the last plane of one crystal and the first one of the other
    step = positions[len(positions) // 2, 2]
    first, second = step - sides[0].thickness / 4, -sides[0].thickness / 4
    near = np.abs(positions[:, 2] - first) < layers / 2 * sides[0].thickness
    types = np.ones(len(positions), dtype=int)
    types[near] += upper_sites(kind, positions[near], first, plane, rng)
    lifted = positions[~near]
    lifted[:, 2] -= np.where(lifted[:, 2] > first, height, 0)
    types[~near] += ~upper_sites(kind, lifted, second, plane, rng)  # Germanium is below this one

    return positions, types, box_vectors(plane, [0, 0, height])


if __name__ == '__main__':
    xyz, kinds, vectors = build(*sys.argv[1:3])
    write(f'data.{sys.argv[1]}-start', xyz, kinds, vectors, SYSTEMS['ge']['masses'])
