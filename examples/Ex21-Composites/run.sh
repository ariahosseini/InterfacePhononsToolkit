#!/bin/bash
# Heat through Si/Ge superlattices and nanocomposites, from the interatomic potential to the ray tracing, in ./run
# usage: ./run.sh [mesh]      31 wave vectors along each axis for the crystals take about 50 minutes on 4 cores, 15 about 5
# It needs LAMMPS with the MANYBODY and PHONON packages, and Python 3.11 or later: pip install lammps mpich phono3py
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
ex8="$here/../Ex8-Interface-Resistance"
export OMP_NUM_THREADS=1 PYTHONPATH="$here:$ex8${PYTHONPATH:+:$PYTHONPATH}"
mesh=${1:-31}
mkdir -p "$here/run"
cd "$here/run"
cp "$here/../Ex1-Phonon-Wavepacket/Datafiles/SiCGe.tersoff" .

# [1] The relaxed interface, its force constants and those of the crystals beside it, with the scripts of Example 8
name=ge-001-cold elements="Si(D) Ge"
python "$ex8/CRYSTALS.py" ge 001 "data.$name-start"
lmp -in "$ex8/in.relax" -var start "$name-start" -var s "$name" -var elements "$elements" -var hot 1800 -var steps 0 \
    -var seed 1 -var plane "couple xy" -log "log.$name" > /dev/null < /dev/null
python "$ex8/INTERFACE.py" "$name" 0 | while read -r part number free; do
    lmp -in "$ex8/in.hessian" -var s "$part" -var n "$number" -var free "$free" -var elements "$elements" -log "log.$part" \
        > /dev/null < /dev/null
done

# [2] Frequencies, velocities and lifetimes of both crystals with the same potential, as in Example 15
crystal() {  # symbol, element in the potential, mass, lattice constant
    mkdir -p "$1" && cd "$1"
    rm -f supercell* forces.* FORCES_FC3 fc2.hdf5 fc3.hdf5 phono3py*.yaml
    cp "$here"/in.relax "$here"/in.force ../SiCGe.tersoff .
    lmp -in in.relax -var symbol "$1" -var element "$2" -var m "$3" -var a "$4" -log none > /dev/null < /dev/null
    phono3py-init --lammps -c unitcell.lammps -d --dim 2 2 2 > supercells.log
    for cell in supercell-*; do
        lmp -in in.force -var s "$cell" -var element "$2" -log none > /dev/null < /dev/null
    done
    phono3py-init --cf3 forces.supercell-* > forces.log
    OMP_NUM_THREADS=2 phono3py --mesh "$mesh" "$mesh" "$mesh" --br --isotope --ts "100 200 300 400 500 600" > phono3py.log
    python "$here/../Ex15-Phonon-Spectrum/TRIM.py" "kappa-m$mesh$mesh$mesh.hdf5" "../${1,,}-tersoff-kappa.hdf5"
}
(crystal Si "Si(D)" 28.08 5.432) & (crystal Ge Ge 72.61 5.6567) & wait %1 && wait %2

# [3] Phonons at the interface and their S matrix
python "$here/TABLE.py"

# [4] The ray tracing. It reads the spectra and the table of angles from Datafiles: copy yours there to use them
python "$here/SUPERLATTICE.py"
python "$here/NANOCOMPOSITE.py"
