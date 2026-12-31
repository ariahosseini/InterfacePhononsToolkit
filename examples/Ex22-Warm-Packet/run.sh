#!/bin/bash
# A wavepacket at a row of pores in silicon at 300 K, in ./run
# usage: ./run.sh      about an hour and a quarter on 4 cores, and 3 GB of disk
# It needs LAMMPS with the MANYBODY and PHONON packages (pip install lammps mpich). With phono3py (Python 3.11 or later) it
# computes the lifetimes, and without it takes those in Datafiles.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
row="$here/../Ex14-Pore-Row" crystals="$here/../Ex21-Composites"
export OMP_NUM_THREADS=1
mkdir -p "$here/run"
cd "$here/run"
cp "$here/in.warm" "$row/in.relax" "$here/../Ex8-Interface-Resistance/in.hessian" \
    "$here/../Ex1-Phonon-Wavepacket/Datafiles/SiCGe.tersoff" .
force_constants() {  # name, number of atoms
    lmp -in in.hessian -var s "$1" -var n "$2" -var elements "Si(D)" -log "log.hessian.$1" > /dev/null
}

# [1] The relaxed row of pores, the same box without pores, and their force constants, as in Example 14
for case in small none; do
    python "$row/STRUCTURE.py" row "$case"
    lmp -in in.relax -var s "$case" -log "log.$case" > /dev/null
    python "$row/STRUCTURE.py" copies "$case"
    [[ -f hessian.crystal ]] || force_constants crystal 192
    force_constants "$case-region" "$(awk 'NR == 3 {print $1}' "data.$case-region")"
done

# [2] Lifetimes with the same potential, for phonons with classical occupations: at 30,000 K, scaled to 300 K
if command -v phono3py > /dev/null; then
    mkdir -p crystal
    (
        cd crystal
        rm -f supercell* forces.* FORCES_FC3 fc2.hdf5 fc3.hdf5 phono3py*.yaml
        cp "$crystals"/in.relax "$crystals"/in.force ../SiCGe.tersoff .
        lmp -in in.relax -var symbol Si -var element "Si(D)" -var m 28.08 -var a 5.432 -log none > /dev/null
        phono3py-init --lammps -c unitcell.lammps -d --dim 2 2 2 > supercells.log
        for cell in supercell-*; do
            lmp -in in.force -var s "$cell" -var element "Si(D)" -log none > /dev/null < /dev/null
        done
        phono3py-init --cf3 forces.supercell-* > forces.log
        OMP_NUM_THREADS=4 phono3py --mesh 19 19 19 --br --ts 30000 > phono3py.log
    )
    python "$here/WARM.py" lifetimes crystal/kappa-m191919.hdf5
else
    cp "$here/Datafiles/lifetimes.csv" .
fi

# [3] The packet: at 0 K, then in 16 snapshots at 300 K, and in 16 of the crystal without pores
python "$here/WARM.py" write row
python "$here/WARM.py" write crystal
rm -f energy.* odd.* green.*
mpirun -n 4 lmp -in in.warm -var p row -var seed 0 -var temperature 0 -var snapshots 1 -log log.row.0 > /dev/null
warm() {  # packet, number of crystals, snapshots of each
    seq 1 "$2" | xargs -P 4 -I SEED lmp -in in.warm -var p "$1" -var seed SEED -var snapshots "$3" -log "log.$1.SEED" > /dev/null
}
warm row 4 4
warm crystal 8 2

# [4] What is left of the packet, against the S matrix at 0 K and the lifetimes
python "$here/WARM.py" analyse crystal
python "$here/WARM.py" analyse row
python "$here/PLOT.py" . warm_packet.png
