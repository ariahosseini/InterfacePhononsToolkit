#!/bin/bash
# Transmission and thermal resistance of Si/Ge [001] interfaces with atomic mixing or roughness, in ./run
# usage: ./run.sh [cases]      for example ./run.sh mix6-001-d80s1. STRUCTURE.py explains the names. JOBS cases run at the
#                              same time, 4 by default, with up to 2 GB of memory each
# LMP is the LAMMPS command. It needs the MANYBODY and PHONON packages. Without cases, it also needs phono3py 4.16 and
# access to PyPI and almabte.bitbucket.io, for the forces from density functional theory.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
export here other="$here/../Ex8-Interface-Resistance" LMP=${LMP:-lmp} OMP_NUM_THREADS=1 flat=ge-001-cold
export PYTHONPATH="$other:$here${PYTHONPATH:+:$PYTHONPATH}"
JOBS=${JOBS:-4}

mkdir -p "$here/run"
cd "$here/run"
cp "$here/../Ex1-Phonon-Wavepacket/Datafiles/SiCGe.tersoff" .

lammps() {  # script, name for the output, variables
    local script=$1 name=$2; shift 2
    $LMP -in "$script" "$@" -log "log.$name" > "out.$name" < /dev/null
}
hessian() { lammps "$other/in.hessian" "$1" -var s "$1" -var n "$2" -var free "$3" -var elements "Si(D) Ge"; }
sample() {  # One box with its two interfaces
    local which side
    python "$here/STRUCTURE.py" "$1" $flat
    lammps "$here/in.relax" "$1" -var start "$1-start" -var s "$1"
    python "$here/MIXED.py" cut "$1" | grep region > "regions.$1"
    for which in 0 1; do
        for side in lower upper; do  # The two crystals are the same in all cases
            for file in dump hessian; do ln -sf "$file.$flat-$which-$side" "$file.$1-$which-$side"; done
        done
        hessian $(sed -n "$((which + 1))p" "regions.$1")
        python "$here/MIXED.py" green "$1" $which
        rm "hessian.$1-$which-region"  # Up to 700 MB
    done
}
export -f lammps hessian sample

if [[ ! -f hessian.$flat-1-upper ]]; then  # The flat interface and both crystals, as in Example 8
    python "$other/CRYSTALS.py" ge 001 "data.$flat-start"
    lammps "$other/in.relax" $flat -var start $flat-start -var s $flat -var elements "Si(D) Ge" -var hot 1800 -var steps 0 \
        -var seed 1 -var plane "couple xy"
    for which in 0 1; do
        python "$other/INTERFACE.py" $flat $which | grep -v region | while read -r job; do hessian $job; done
    done
fi
printf '%s\n' ${@:-$(cat "$here/cases")} | xargs -P "$JOBS" -L 1 bash -c 'sample "$1"' _

if [[ $# == 0 ]]; then  # Without relaxed structures, see MASSES.py
    cp "$here/../Ex15-Phonon-Spectrum/Si.sw" .
    for name in sw tersoff; do
        python "$here/MASSES.py" data $name
        lammps "$here/in.silicon" $name -var name $name
    done
    if [[ ! -f silicon.lda.npz ]]; then
        pip download --no-deps --no-binary phono3py phono3py==4.16.0
        tar xzf phono3py-4.16.0.tar.gz phono3py-4.16.0/example/Si-LDA phono3py-4.16.0/example/Si-PBEsol
        python "$here/MASSES.py" dft phono3py-4.16.0/example/Si-LDA lda
        python "$here/MASSES.py" dft phono3py-4.16.0/example/Si-PBEsol pbesol
    fi
    if [[ ! -f germanium.almabte.npz ]]; then  # Only two files of each crystal. The others are not needed
        for name in Si Ge; do
            curl -fsSLO --retry 3 "https://almabte.bitbucket.io/database/$name.tar.xz"
            tar xJf $name.tar.xz $name/POSCAR $name/FORCE_CONSTANTS
        done
        python "$here/MASSES.py" almabte Si Ge
    fi
    xargs -P "$JOBS" -L 1 python "$here/MASSES.py" green < "$here/masses"
fi
python "$here/TABLE.py" . tables
if [[ $# == 0 ]]; then python "$here/PLOT.py" tables mixed_interface.png; fi
