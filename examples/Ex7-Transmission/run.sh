#!/bin/bash
# Transmission spectra of the Si/Ge interface, in ./run. About 5 minutes on one core
# LMP is the LAMMPS command, for example LMP="mpirun -np 4 lmp". It needs the MANYBODY and PHONON packages.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
one="$here/../Ex1-Phonon-Wavepacket"
LMP=${LMP:-lmp}

mkdir -p "$here/run"
cd "$here/run"
cp "$here"/in.* "$one"/Datafiles/{in.relax,SiCGe.tersoff} .

python "$one/STRUCTURE.py" 1
$LMP -in in.relax > relax.out
python "$here/STRUCTURE.py" data.relaxed data.long
$LMP -in in.hessian -var first 1161 -var last 1240 > hessian.out  # 20 layers of 2 atoms on each side
python "$here/PACKETS.py"
while read -r s nrun; do  # Times as in PACKETS.py, with 500 steps for each ps
    $LMP -in in.packet -var s "$s" -var nrun "$nrun" -log "log.$s" > /dev/null < /dev/null
done << END
si-0 17000
si-2 11500
ge-0 17000
ge-2 11500
END
python "$here/TRANSMISSION.py"
python "$here/PLOT.py" . transmission.png
