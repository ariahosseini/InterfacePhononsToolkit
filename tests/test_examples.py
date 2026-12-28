"""The example scripts run, with small settings"""

import importlib.util
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
EXAMPLES = Path(__file__).parents[1] / 'examples'


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_wavepacket_example():
    wave, packet = load(EXAMPLES / 'Ex1-Phonon-Wavepacket' / 'WAVEPACKET.py').main(replication=(10, 10, 2),
                                                                                   num_qpoints=50, idx_ko=4)
    assert wave['wave'].shape == packet['wavepacket'].shape == (3, 400)
    assert np.isfinite(packet['wavepacket']).all()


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
