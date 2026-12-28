# InterfacePhononsToolkit

Python 3.10+, `src/` layout. The import package is `util` (`src/util`); the distribution is `InterfacePhononsToolkit`.

```bash
pip install -e ".[dev]"      # install with pytest, ruff and matplotlib
pytest                       # all tests
pytest tests/test_dynam.py   # one file
ruff check .                 # lint
```

The two Python scripts in `examples/Ex1-Phonon-Wavepacket/Datafiles` are Python 2 and excluded from ruff.
Running `examples/Ex1-Phonon-Wavepacket/WAVEPACKET.py` in full needs about 8 GB of memory.
