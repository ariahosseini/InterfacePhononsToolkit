# InterfacePhononsToolkit

Python 3.10+, `src/` layout. The import package is `interfacephonons` (`src/interfacephonons`); the distribution is `InterfacePhononsToolkit`.

```bash
pip install -e ".[dev]"      # install with pytest, ruff and matplotlib
pytest                       # all tests
pytest tests/test_dynam.py   # one file
ruff check .                 # lint
```

`examples/Ex1-Phonon-Wavepacket/run.sh 1` runs Example 1 from start to finish and needs LAMMPS (`pip install lammps mpich` works).
The tests cover its Python steps only. Its output goes to the ignored folder `run/`; do not commit it.

## Commits

End every commit message with this trailer, in the same last paragraph as any other trailers:

```
Co-authored-by: Aria Hosseini <aria_hosseini@outlook.com>
```

GitHub then counts the commit on Aria's contribution graph once it is on the default branch.
