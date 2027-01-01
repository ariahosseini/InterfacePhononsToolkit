# USER GUIDE

<div align="justify">
  
<p>
  
Following examples show how to use *InterfacePhononsToolkit* librarier to model (Ex1)  wavepacket (Ex2) anticorrelation effect in materials containing nanoscale porosity.
</p>

New here? Start with [Tutorial.ipynb](Tutorial.ipynb), which explains a wavepacket at an interface and the ray tracing between pores step by step, also in Colab.

## Ex1-Phonon-Wavepacket
  
  ### Roadmap
<p>  
  `./run.sh` runs all the steps below in the folder `run/`. It needs LAMMPS with the MANYBODY package (`pip install lammps mpich` works) and matplotlib. The full 10 x 10 cross section has 160,000 atoms and 80,000 time steps, which is about 4 hours on one core, so use several: `LMP="mpirun -np 8 lmp" ./run.sh`. A wave along z does not depend on the cross section, so `./run.sh 2` gives the same picture with 6,400 atoms in about 10 minutes on one core.
  
  [1] Run in.Si-hessian. in.hessian, SiCGe.tersoff, data.Si and forcedump2hessian.py should be in the directory where LAMMPS runs. This generates Si-hessian-mass-weighted-hessian.d and data.Si-unwrapped, the two input files of WAVEPACKET.py. Both are also in Datafiles, and WAVEPACKET.py reads them from there. Datafiles also has the hessian of Ge (compressed) and data.Ge-unwrapped, for the diffuse mismatch model. They come from the same scripts with the element Ge of SiCGe.tersoff, the mass 72.61 and a relaxed lattice constant of 5.6567 angstrom.
  
  [2] Run STRUCTURE.py, which writes the Si/Ge structure as data.structure, and relax it with in.relax. This writes data.relaxed.
  
  [3] Run `python WAVEPACKET.py data.relaxed data.wp`. It adds the displacements and velocities of the wavepacket and writes the LAMMPS data file data.wp.
  
  [4] Run in.Si. It reads data.wp and generates pad.d, which includes the kinetic energy of the atoms during the run.
  
  [5] Run KINETIC_ENERGY.py to plot the mean kinetic energy of the atoms in layers along z.
  
  The packet starts in the middle of the Si half and travels towards +z. The box is periodic, so what the interface reflects enters the Ge half from the other side after about 20 ps.
  
  Here I plotted the mean kinetic energy of atoms in layes along z
  
  <p align="center">
<img src="../figs/KE-08.png" align="center" alt="drawing" width="700px"> 
</p>

If the python code  is run for different qpoints (`q_center` in WAVEPACKET.py), it can be used to compute the spectral transmission coefficient.

<p align="center">
<img src="../figs/Transmission_si_ge.png" align="center" alt="drawing" width="700px"> 
</p>


</p>

## Ex2-Ray-Tracing
  
  ### Roadmap
  Simply run RAY_TRACING.py, a load of plots will be generated and output files containing thermal conductivity and anticorrelations will be dumped. For more information see 
  
  - de Sousa Oliveira, L., Hosseini, S. A., Greaney, A., \& Neophytou, N. (2020). Heat current anticorrelation effects leading to thermal conductivity reduction in nanoporous Si. Physical Review B, 102(20), 205405. https://journals.aps.org/prb/abstract/10.1103/PhysRevB.102.205405

## Ex4-Scattering-Models

Run `python SWEEP.py sweep.npz --published` to sweep the four pore scattering models over the pore fraction and the Knudsen number, as in Figs. 5 to 7 of Hosseini et al., Materials Today Physics 27, 100719 (2022). Without `--published` the energy of phonons that scatter inside the crystal is emitted again, and a phonon can strike several cylinders of a row. It takes about 40 minutes on 4 cores, and about 70 minutes without `--published`; add `--phonons 1000` for a quick look. The script prints the dip of the auto-correlation, the exponents of Eq. 15 and the scattering strength, and saves the curves. Do not commit the output file.

## Ex5-Pore-Ray-Tracing

Run `python SUPPRESSION.py` to compute the suppression of the conductivity by aligned and staggered pores and compare it with the fits of Greaney et al., Nanomaterials 14, 795 (2024). It takes less than a minute. With `--published` this is the calculation of the parallel notebook in Ex3 and of the paper, without Google Drive. By default the pores emit by the cosine law and the energy of phonons that scatter inside the crystal is emitted again, which gives lower values. `--specularity` and `--thermalization` change what happens at the pores.

## Ex6-Participation-Ratio

Run `./run.sh` to compute all vibrational modes of a Si/Ge and a Si/SiC interface in the folder `run/`. It needs LAMMPS with the MANYBODY and PHONON packages (`pip install lammps mpich` works), about 7 minutes on one core and 700 MB of disk.

[1] `./run.sh relax` first builds the structures with STRUCTURE.py and relaxes them with in.relax, about 20 minutes in total. Without `relax` the relaxed structures in Datafiles are used. The Si/SiC structure is annealed, so a new one differs in its details with the LAMMPS version and the number of processes.

[2] in.hessian writes the mass weighted hessians. They are 600 MB, do not commit them.

[3] PARTICIPATION.py prints the interface modes and writes the tables modes.\*.csv.gz and local.\*.csv.gz. Its docstring describes the columns.

[4] PLOT.py draws the figure. `python PLOT.py` alone draws figs/participation_ratio.png from the tables in Datafiles, without LAMMPS.

## Ex7-Transmission

Run `./run.sh` to compute the transmission of the Si/Ge interface against frequency in the folder `run/`, for transverse and longitudinal waves from both sides. It needs LAMMPS with the MANYBODY and PHONON packages (`pip install lammps mpich` works) and takes about 5 minutes on one core.

[1] STRUCTURE.py and in.relax of Example 1 give the relaxed interface, one primitive cell wide. STRUCTURE.py of this example lengthens both halves to 600 layers.

[2] in.hessian relaxes this structure and writes the mass weighted hessian of the 40 layers around the interface.

[3] PACKETS.py takes the bands of both sides from the hessian and writes one data file for each packet, and in.packet propagates them.

[4] TRANSMISSION.py projects the last frame on the bands and writes transmission.csv, and green.csv with the Green's function. Its docstring describes the columns.

[5] PLOT.py draws the figure. `python PLOT.py` alone draws figs/Transmission_si_ge.png from the tables in Datafiles, without LAMMPS.

## Ex8-Interface-Resistance

Run `./run.sh` to compute the transmission and the thermal resistance of Si/Ge and Si/3C-SiC interfaces along [001], [110] and [111] in the folder `run/`. It needs LAMMPS with the MANYBODY and PHONON packages (`pip install lammps mpich` works). `./run.sh ge 001` does one case. Everything takes about a day on one core; `JOBS` cases run at the same time, 4 by default.

[1] CRYSTALS.py builds a box with half of each crystal, and in.relax relaxes it. For Si/SiC, 4 cells of Si lie on 5 of SiC, and in.relax first anneals the box at 1800 K and cools it down. This is done for three samples with different random velocities, and once without annealing ("cold").

[2] INTERFACE.py cuts out the region around an interface and a piece of each crystal, and in.hessian writes their mass weighted hessians. The box is periodic, so it has two interfaces: 0 with silicon below, 1 with silicon above.

[3] GREEN.py computes the transmission of all modes on a mesh of wave vectors, and of single bands at a right angle to the interface. Its docstring describes the tables. RESISTANCE.py makes the thermal resistance of them.

[4] LENGTHEN.py makes both crystals 70 to 160 nm thick and in.long relaxes this structure. PACKETS.py writes one data file for each packet and in.packet propagates them without a thermostat. For Si/SiC, small forces of 1e-7 eV/Å are left, so in.rest also propagates the structure without a packet, and SPECTRA.py takes this motion off. SPECTRA.py takes the last frame apart into modes, and prints how well the energy is conserved. For Si/SiC, the first annealed sample is used.

[5] COLLECT.py puts the tables together and PLOT.py draws the figures. `python PLOT.py` alone draws them in figs/ from the tables in Datafiles, without LAMMPS. `python PLOT.py Datafiles . pdf` writes PDFs.

BONDS.py counts the bonds across the interface.

## Ex9-Wavepacket-3D

Run `./run.sh` to send packets that are localized in all three directions through silicon and at a Si/Ge [001] interface, in the folder `run/`. It needs LAMMPS with the MANYBODY and PHONON packages (`pip install lammps mpich` works), and takes about 40 minutes on 4 cores for boxes of 213,000 and 246,000 atoms. `./run.sh ge-L35` does one packet.

[1] The scripts of Example 8 relax the interface and write its force constants.

[2] PACKET.py lists the packets in CASES. It puts 32 x 32 copies of the relaxed box side by side, adds the packet in the middle of the silicon and writes the data file. in.packet propagates it without a thermostat.

[3] PACKET.py with a second argument analyses the run: center, width and distance from the exact harmonic motion in silicon, and at the interface the energy that passes, the energy and direction of the outgoing longitudinal and transverse waves, maps of the kinetic energy, and the displacements of the atoms for 3D pictures. Its docstrings describe the tables.

[4] PLOT.py draws the figures. `python PLOT.py` alone draws figs/wavepacket_3d.png and figs/wavepacket_3d_atoms.png from the tables in Datafiles, without LAMMPS.

## Ex10-Hole-Scattering

Run `./run.sh` to send packets that are localized in all three directions at one or two cylindrical holes in 3C-SiC, in the folder `run/`. It needs LAMMPS with the MANYBODY and PHONON packages (`pip install lammps mpich` works), and takes about two hours on 4 cores for 13 runs with 525,000 atoms. `./run.sh large2-L` does one case: two large holes and a longitudinal packet. `T` stands for a transverse packet, and `-gap` at the end starts the packet between the holes.

[1] SCATTER.py writes a small box of the crystal, and in.hessian of Example 8 its force constants. SCATTER.py holds all sizes: box, holes, packet and absorbing layers.

[2] SCATTER.py cuts the holes into a slab of two cells and in.relax relaxes it at a fixed box, after small random displacements of the surface atoms. Two holes start from the relaxed single one.

[3] SCATTER.py puts nine slabs side by side, adds the packet and the damping rate of each atom, and in.packet propagates it. The absorbing layers at the sides and ends take up the waves that leave.

[4] SCATTER.py with `analyse` adds up where the energy went. Its docstrings describe the tables: shares over time, maps of the kinetic energy, and the displacements of the atoms for 3D pictures.

[5] PLOT.py draws the figures. `python PLOT.py` alone draws figs/hole_scattering.png, figs/hole_scattering_maps.png and figs/hole_scattering_atoms.png from the tables in Datafiles, without LAMMPS.

## Ex11-Confined-Conductivity

Run `python CONDUCTIVITY.py` to compute the thermal conductivity of silicon films and wires between 10 nm and 10 µm at 300 K, in a few seconds. `--specularity 0.5` makes half of the reflections at the surfaces mirror-like, and `--file` reads the spectrum of another crystal from phono3py.

The spectrum of silicon is the one that comes with the toolkit, `interfacephonons.phonon_spectrum.load_silicon`. See Ex15 for its origin.

## Ex12-Re-emission

Run `python COMPARE.py` to compare the published ray tracing model with the default of the toolkit. It runs the published model, each change alone (the cosine law, energy that is emitted again, and for rows of cylinders the second collision), and all of them, for the four models of the 2022 paper, the resolved pores of the 2024 paper (Fig. 7) and silicon with its phonon spectrum between those pores. The tables have the conductivity across the pores and the dip of the autocorrelation. It takes about 4 minutes on 4 cores; `--phonons 1000` gives a quick look.

## Ex13-Normal-Collisions

Run `python NORMAL.py` to see how much more heat passes if normal collisions conserve momentum: silicon at 100 and 300 K and a gray gas between the resolved pores of the 2024 paper (Fig. 7), with the dip of the autocorrelation. It takes about a minute on 4 cores; `--phonons 1000` gives a quick look.

Datafiles/silicon-100K-normal.csv.gz and silicon-300K-normal.csv.gz come from the example Si-PBEsol of phono3py 4.16, as in Ex11: `phono3py-load --mesh 31 31 31 --br --nu --isotope --ts 100 300`, then the columns of `load_phono3py_normal`, for modes with a lifetime. The primitive cell has the vectors (0, 1, 1), (1, 0, 1) and (1, 1, 0) times 2.71678 angstrom.

## Ex14-Pore-Row

Run `./run.sh` to compute how a row of cylindrical pores in silicon scatters every phonon, and to let phonons follow this table in the ray tracing, in the folder `run/`. It needs LAMMPS with the MANYBODY and PHONON packages (`pip install lammps mpich` works), about 6 GB of memory and about an hour and a half on 4 cores. `./run.sh small` does one row: pores 1.9 nm wide and 3.8 nm apart. `narrow` has pores of 2.7 nm at the same distance, `large` pores of 3.8 nm, 7.7 nm apart.

[1] STRUCTURE.py cuts the pores into silicon and in.relax relaxes the atoms, after small random displacements. in.hessian of Example 8 writes the force constants. The box is one lattice period thick along the pores.

[2] TABLE.py computes the S matrix on a grid of frequencies and wave vectors with the Green's function, and writes `table.<case>.npz` (up to 24 MB, not in the repository).

[3] CONDUCTIVITY.py follows phonons between such rows, with the lifetimes of silicon at 300 K, and compares with rays that meet cylinders. It writes three small tables: conductivity against the distance of the rows, transmission against the frequency, and the autocorrelation.

[4] PACKET.py sends seven wavepackets at the rows with LAMMPS, and compares the energy of each outgoing wave with the S matrix. The stored run of the slowest and largest one, T-pore, ended after 13 ps instead of 16 (`-var time 13`).

[5] PLOT.py draws the figure. `python PLOT.py` alone draws figs/pore_row.png from the tables in Datafiles, without LAMMPS.

Datafiles/silicon-lifetimes.csv comes from the example Si-PBEsol of phono3py 4.16 (in its source package on PyPI, BSD license): `phono3py-load --mesh 19 19 19 --br --ts 300 --isotope`. Each line is the mean over the modes in 0.5 THz, weighted with C v².

## Ex15-Phonon-Spectrum

Run `./run.sh` to go from an interatomic potential to the heat between pores in the folder `run/`: Stillinger-Weber silicon, the potential of the 2024 paper. It needs LAMMPS with the MANYBODY package and phono3py, which needs Python 3.11 (`pip install lammps mpich phono3py`), and takes about 20 minutes on 4 cores. `./run.sh 11` uses a coarse grid of wave vectors and takes about a minute.

[1] in.relax relaxes the crystal and writes it as unitcell.lammps. phono3py makes 111 supercells from it, with one or two displaced atoms.

[2] in.force writes the forces in each supercell, and phono3py collects them.

[3] phono3py computes the frequencies, group velocities, heat capacities and lifetimes, and writes them to kappa-m313131.hdf5. For another crystal, only steps 1 and 2 change. phono3py also takes the forces from first-principles codes.

[4] SPECTRUM.py traces the phonons between the pores of the 2024 paper (Fig. 7) and prints the conductivity and which frequencies carry the heat, for pores from 54 nm to 5 µm apart.

`python SPECTRUM.py` alone uses first-principles silicon at 300 K. It takes about a minute and needs neither LAMMPS nor phono3py. `--temperature` takes 100 to 600 in steps of 100. `--mean-free-path 100` replaces the spectrum by one mean free path of 100 nm, and `--mean-free-path 0` by that of kinetic theory. `--published` uses the ray tracing model of the paper.

Datafiles:

- sw-silicon-kappa-m313131.hdf5 is the result of step 3 with a grid of 31 x 31 x 31, cut down to what the toolkit reads with TRIM.py. In the relaxation time approximation at 300 K it gives 504 W/(m K) with isotopes and 594 without, or 533 and 631 with classical heat capacities. The paper quotes about 250 W/(m K) from molecular dynamics.
- p3-fig7a.csv has the curves of Fig. 7(a) of the 2024 paper, read off the figure to about 0.02: `md` is molecular dynamics and `mc` the ray tracing. Places where curves cover each other are empty. `python figs/make_figures.py paper` draws the comparison.
- silicon-kappa-m313131.hdf5 in src/interfacephonons/data, which `load_silicon` reads, comes from the example Si-PBEsol of phono3py 4.16 (in its source package on PyPI, BSD license), with `phono3py-load --mesh 31 31 31 --br --isotope --ts "100 200 300 400 500 600"` and TRIM.py. It has the lifetimes with natural isotopes in the relaxation time approximation and gives 123.9 W/(m K) at 300 K. The measured value is about 148 W/(m K).

## Ex16-Rough-Pores

Run `python ROUGHNESS.py` to see how the roughness of the pores changes the heat between them, in silicon at 300 K. Long waves see a smooth pore and short ones a rough one (Ziman's formula, `interfacephonons.rough_surface`). The tables have the share of mirror reflections, the conductivity and the share of the heat below 4 THz for five values of the roughness, a mirror and diffuse pores, at three sizes of the pores of the 2024 paper (Fig. 7), and the dip of the autocorrelation. It takes about 3 minutes on 4 cores; `--phonons 2000` gives a quick look.

## Ex17-Pore-Stack

Run `./run.sh` to follow packets between rows of pores in silicon, in the folder `run/`. It needs LAMMPS with the MANYBODY and PHONON packages (`pip install lammps mpich` works), about 6 GB of memory and about an hour on 4 cores. The rows are `small` (pores 1.9 nm wide, 3.8 nm apart) and `narrow` (2.7 nm wide) of Example 14, whose scripts relax them, compute their force constants and the table of their S matrix.

[1] STACK.py `write` puts a packet between four rows for LAMMPS, and `compare` compares every atom with harmonic motion. All other runs use harmonic forces and no LAMMPS.

[2] STACK.py `packets` starts four packets in the middle of two, four and eight rows and writes the energy that is left in the gap and in the stack, and the heat current, for waves and for particles that follow the S matrix of each row. `maps` writes the energy by layer and time.

[3] STACK.py `correlation` computes the heat current autocorrelation of crystals with rows without end, with equal and with uneven gaps, and for particles.

[4] PLOT.py draws the figure. `python PLOT.py` alone draws figs/pore_stack.png from the tables in Datafiles, without LAMMPS.

## Ex18-Transmission-Angle

Run `./run.sh` to compute the transmission of every phonon against its angle at Si/Ge [001] and annealed Si/3C-SiC [001] and [111] interfaces, in the folder `run/`. It needs LAMMPS with the MANYBODY and PHONON packages (`pip install lammps mpich` works), and takes about 40 minutes on 4 cores. `./run.sh ge-001-cold` does Si/Ge alone. A case is a system, a direction, and `cold` or the seed of the annealing.

[1] The scripts of Example 8 relax or anneal the box and write the force constants of its interface.

[2] MAP.py follows phonons through the Green's function and writes four tables: transmission by frequency and angle, maps over the in-plane wave vectors at five frequencies, and long waves from elasticity and from the Green's function. Its docstring describes the columns. SETUP holds the meshes.

[3] PLOT.py draws the figures. `python PLOT.py` alone draws figs/transmission_angle.png, figs/transmission_plane_ge.png, figs/transmission_plane_sic.png and figs/transmission_angle_heat.png from the tables in Datafiles, without LAMMPS.

## Ex19-Mixed-Interface

Run `./run.sh` to compute the thermal resistance of Si/Ge [001] interfaces with atomic mixing or roughness in the folder `run/`. It needs LAMMPS with the MANYBODY and PHONON packages (`pip install lammps mpich` works), and phono3py 4.16 and access to PyPI and almabte.bitbucket.io for the forces from density functional theory. Everything takes about three hours on 4 cores. `./run.sh mix4-001-d80s1` does one structure, without those forces.

[1] The scripts of Example 8 relax the flat interface and write the force constants of both crystals.

[2] STRUCTURE.py chooses the element of each atom. Its docstring explains the names of the cases, which are listed in the file `cases`. in.relax relaxes the atoms and the height of the box, with the plane of the flat interface. The box has two interfaces, which are two random samples.

[3] MIXED.py cuts out both interfaces and computes the transmission of all modes from their force constants.

[4] MASSES.py does the same without relaxed structures. With the forces of silicon and germanium from the database of almaBTE, each crystal has its own force constants (`sige`). With the Stillinger-Weber and Tersoff potentials (in.silicon), two examples of phono3py and the silicon of almaBTE, all atoms have those of silicon and only the masses differ. The file `masses` lists the cases.

[5] TABLE.py puts the tables together and PLOT.py draws the figure. `python PLOT.py` alone draws figs/mixed_interface.png from the tables in Datafiles, without LAMMPS.

## Ex20-Membranes

Run `python MEMBRANES.py` to compute the conductivity of silicon membranes with holes, and that between pores at random places, at 300 K. It takes about 4 minutes on 4 cores.

[1] The first table has membranes of 145 nm with aligned and staggered holes at the 112 points of Lacroix et al., J. Appl. Phys. 134, 025101 (2023), next to their Monte Carlo and to measured values. Datafiles/lacroix-2023.csv has these points, read from the figures of the paper. For two pitches the table also has the strip of 5 µm that they use.

[2] The second table has membranes of 100 nm with random holes of many sizes, next to the Monte Carlo and the measurements of Sledzinska et al., Nanotechnology 30, 265401 (2019).

[3] The third table has the pores of the 2024 paper on its two lattices, at random places, and at random places with mixed radii: conductivity and the lowest point of the heat current autocorrelation.

[4] `python PLOT.py` computes the same and draws figs/membranes.png.

## Ex21-Composites

Run `./run.sh` to compute the conductivity of Si/Ge superlattices and of silicon with germanium spheres or wires, from the Tersoff potential to the ray tracing, in the folder `run/`. It needs LAMMPS with the MANYBODY and PHONON packages and phono3py, which needs Python 3.11 (`pip install lammps mpich phono3py`), and takes about 50 minutes on 4 cores. `./run.sh 15` uses a coarse grid of wave vectors for the crystals and takes about 5 minutes.

[1] The scripts of Example 8 relax the flat Si/Ge [001] interface and write its force constants.

[2] in.relax, in.force and phono3py give the frequencies, velocities and lifetimes of both crystals with the same potential, as in Example 15.

[3] TABLE.py finds the phonons on both sides of the interface, 30 x 30 in-plane wave vectors at 68 frequencies, and their S matrix. This takes a minute. `waves.npz` (6 MB) has all of it, and `angles.ge-001.csv.gz` the transmission by side, band, frequency and angle.

[4] SUPERLATTICE.py and NANOCOMPOSITE.py trace the phonons for periods and diameters from 5 nm to 2 µm. They take about 2 minutes each and print and write tables. They read the spectra and `angles.ge-001.csv.gz` from Datafiles. NANOCOMPOSITE.py needs nothing else, and SUPERLATTICE.py leaves out the model `waves` if there is no `waves.npz` in the folder.

PLOT.py draws figs/composites.png from the tables in Datafiles.

## Ex22-Warm-Packet

Run `./run.sh` to send a wavepacket at a row of pores in silicon at 300 K, in the folder `run/`. It needs LAMMPS with the MANYBODY and PHONON packages (`pip install lammps mpich` works), about an hour and a quarter on 4 cores and 3 GB of disk. With phono3py, which needs Python 3.11, it also computes the lifetimes, a few minutes more. Without it, it reads them from Datafiles.

[1] The scripts of Example 14 relax the row of pores and write its force constants, and those of the same box without pores.

[2] in.relax and in.force of Example 21 and phono3py give the lifetimes of silicon with the same potential. LAMMPS moves atoms by the laws of classical mechanics, so the lifetimes have to be those of classical phonons: phono3py computes them at 30,000 K, and `classical_lifetime` scales them to 300 K. `lifetimes.csv` has one line for each wave vector: its three components [1/angstrom], six frequencies [THz] and six lifetimes [ps].

[3] WARM.py writes the crystal with the packet, 28,960 atoms. in.warm heats it to 300 K and takes a snapshot every 6 ps. It runs each snapshot three times for 6 ps: as it is, with the packet added, and with the packet subtracted. There are four crystals with 4 snapshots each, and eight without pores with 2 snapshots each. One run at 0 K comes first.

[4] WARM.py averages the difference of the runs, finds the energy of each outgoing wave, and compares it with the S matrix at 0 K and the lifetimes. It writes `waves.row.csv` (each outgoing wave after 5 ps), `decay.row.csv` and `decay.crystal.csv` (against time) `map.row.npz` (energy by layer and time) and `atoms.row.npz` (displacement of the atoms for the pictures in 3D).

[5] PLOT.py draws the figures. `python PLOT.py` alone draws figs/warm_packet.png and, in 3D, figs/warm_packet_atoms.png from the tables in Datafiles, without LAMMPS.

For another packet change `WAVE` in WARM.py, and check with the run at 0 K that all waves have left the row by the time `TIME`.

## Ex23-Green-Kubo-MD

Run `./run.sh small` to test the ray tracing against Green-Kubo molecular dynamics of the same pores, in the folder `run/`: the whole autocorrelation (HCACF) with its dip, and the conductivity. The potential is that of Stillinger and Weber at 300 K, as in the 2024 paper. **These runs take days on a few cores.** Try `./run.sh test` first. It does every step with tiny cells in a few minutes, but its numbers mean nothing.

It needs LAMMPS with the MANYBODY and PLUGIN packages and a C++ compiler: `pip install lammps mpich` works. For a LAMMPS of your own, set `LMP` to the command and `LAMMPS_HEADERS` to its folder `src`.

| | `small` | `paper` |
| --- | --- | --- |
| Distance of the pores, of the rows, radius | 27.2, 6.5, 2.7 nm | 54.3, 13.0, 5.4 nm (2024 paper, Fig. 7) |
| Atoms with pores | 25,000 | 167,000 |
| One run of 10 ns | about 40 core hours | about 260 core hours |

Core hours are for a 2.3 GHz Xeon, from the measured 0.9 million atoms times steps per second and core. All 15 runs take 600 or 3,900 of them. A run is one crystal of `none`, `aligned` or `staggered` with one seed. `run.sh` does five of each, first one of each kind, so the first comparison is there after three runs.

- `CORES=8 ./run.sh small` sets the processes of each run (default 4) and `TOTAL=20000` its length in ps.
- Stop it at any time and start it again. A run goes on from its last complete 500 ps.
- `./run.sh small aligned 3` does only the third run of the aligned pores. `sbatch cluster.slurm` sends all 15 to a cluster with Slurm. Adapt its first lines. After that, `python COMPARE.py small` and `python PLOT.py small` compare what is there, also while other runs go on.

[1] run.sh builds heat_current_sw.cpp, a plugin for LAMMPS with the exact energy current of the potential, and in.check with CHECK.py tests it: in a free nanocrystal the current has to be the time derivative of the sum of energy times position.

[2] in.equilibrate cuts the pore out of the crystal and brings it to 300 K and zero pressure. The cell has one pore. For staggered pores the cell is tilted, so that every row is shifted by half the distance.

[3] in.current runs at constant energy with a time step of 2 fs and writes the current every 20 fs, once exact and once as LAMMPS computes it (`compute heat/flux` with `stress/atom`), which the papers use.

[4] COMPARE.py computes the HCACF and the conductivity per volume of solid, and the ray tracing for pores of the same volume with the phonons of the same potential from Example 15. Nothing is fitted. It writes a table for each case, `run/small-aligned.csv`: time, HCACF and conductivity from both currents, and the HCACF of the default model, of pores that reflect like mirrors, and of the published model. PLOT.py draws them.
