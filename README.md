# InterfacePhononsToolkit

Python tools for phonons that meet an interface or a pore. The toolkit has four parts:

| Part | What it computes | Modules in `interfacephonons` |
| --- | --- | --- |
| [Ray tracing](#ray-tracing) | Heat current autocorrelation (HCACF) and thermal conductivity between rows of pores, and which phonons still carry the heat. Uses the full phonon spectrum from [phono3py](https://phonopy.github.io/phono3py/), or one mean free path as an option. Also superlattices and nanocomposites, with the transmission of their interfaces from the atoms. Monte Carlo sampling at equilibrium | `phonon_transport`, `phonon_spectrum`, `phonon_ensemble`, `pore_ray_tracing`, `pore_cell`, `endless_paths`, `temperature_field`, `normal_scattering`, `palisade`, `pore_row`, `rough_surface`, `composite_ray_tracing`, `interface_crossing`, `wave_crossing`, `ray_tracing`, `scattering_limits`, `hcacf_analysis`, `autocorrelation_func` |
| [Films, wires and spheres](#films-wires-and-spheres) | Thermal conductivity of nanostructures in closed form, for one mean free path or a phonon spectrum | `confined_conductivity` |
| [Phonon wavepackets](#phonon-wavepackets) | Vibrational modes from a hessian, their participation ratio, Gaussian wavepackets in one or three dimensions with positions and velocities for LAMMPS, transmission spectra, scattering by holes, packets in a warm crystal, and the thermal resistance of an interface | `dynam`, `wavepacket_3d`, `hole_scattering`, `warm_packets`, `transmission`, `interface_conductance`, `transmission_angle`, `mixed_interface`, `participation_ratio`, `lammps_io` |
| [Interface mismatch models](#interface-mismatch-models) | Transmission across a planar interface, acoustic and diffuse | `mismatch_models` |

![How pores redistribute the heat over the phonon spectrum of silicon](figs/redistribution.png)

*Pores take the heat from the low frequencies. Silicon at 300 K with its phonon spectrum from phono3py, without pores and between aligned diffuse pores of the shape in [[3](#references)], Fig. 7, with all lengths scaled together. (a) Conductivity per volume of solid at each frequency. (b) The same, with each curve divided by its total. (c) Conductivity at each bulk mean free path. (d) What is left at each frequency when the pores are a distance d apart. [Details below](#phonon-spectrum).*

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [Ray tracing](#ray-tracing)
  - [Phonon spectrum](#phonon-spectrum)
  - [Against the 2024 paper](#against-the-2024-paper)
  - [Heat current fluctuations in a bulk crystal](#heat-current-fluctuations-in-a-bulk-crystal)
  - [Correlated scattering](#correlated-scattering)
  - [Energy emitted again](#energy-emitted-again)
  - [Pore scattering models](#pore-scattering-models)
  - [Anticorrelated heat current](#anticorrelated-heat-current)
  - [Thermal conductivity](#thermal-conductivity)
  - [Super-suppression of the mean free path](#super-suppression-of-the-mean-free-path)
  - [Resolved pores](#resolved-pores)
  - [Random pores and membranes](#random-pores-and-membranes)
  - [Rough surfaces](#rough-surfaces)
  - [Normal and Umklapp collisions](#normal-and-umklapp-collisions)
  - [Rows that scatter waves](#rows-that-scatter-waves)
  - [Superlattices and nanocomposites](#superlattices-and-nanocomposites)
  - [Changes from the published model](#changes-from-the-published-model)
- [Films, wires and spheres](#films-wires-and-spheres)
  - [Heat flow along the surfaces](#heat-flow-along-the-surfaces)
  - [Heat flow through the surfaces](#heat-flow-through-the-surfaces)
  - [Conductivity of a real crystal](#conductivity-of-a-real-crystal)
- [Phonon wavepackets](#phonon-wavepackets)
  - [Modes from the hessian](#modes-from-the-hessian)
  - [Bands that cross](#bands-that-cross)
  - [Gaussian wavepacket](#gaussian-wavepacket)
  - [A wavepacket at a Si/Ge interface](#a-wavepacket-at-a-sige-interface)
  - [Transmission spectra](#transmission-spectra)
  - [Green's function method (NEGF)](#greens-function-method-negf)
  - [Thermal resistance of an interface](#thermal-resistance-of-an-interface)
  - [Transmission against angle](#transmission-against-angle)
  - [Mixed and rough interfaces](#mixed-and-rough-interfaces)
  - [Packets localized in all three directions](#packets-localized-in-all-three-directions)
  - [Packets at holes](#packets-at-holes)
  - [Packets between rows of pores](#packets-between-rows-of-pores)
  - [Packets in a warm crystal](#packets-in-a-warm-crystal)
  - [Participation ratio](#participation-ratio)
- [Interface mismatch models](#interface-mismatch-models)
- [Examples](#examples)
- [Repository layout](#repository-layout)
- [Tests and figures](#tests-and-figures)
- [References](#references)
- [License](#license)

## Installation

Python 3.10 or later.

```bash
git clone https://github.com/ariahosseini/InterfacePhononsToolkit.git
cd InterfacePhononsToolkit
pip install ".[plot]"      # without [plot], matplotlib is left out
```

The modules are imported from the package `interfacephonons`. A phonon spectrum of silicon comes with it. To compute that of another crystal, install [phono3py](https://phonopy.github.io/phono3py/) with `pip install ".[phono3py]"`, which needs Python 3.11 or later. Reading its files works without it. The wavepacket simulations also need [LAMMPS](https://www.lammps.org) with the MANYBODY package; `pip install lammps mpich` is enough.

## Quick start

New here? The [tutorial notebook](examples/Tutorial.ipynb) sends a wavepacket at an interface and traces phonons between pores, step by step. It runs [in Colab](https://colab.research.google.com/github/ariahosseini/InterfacePhononsToolkit/blob/main/examples/Tutorial.ipynb), with nothing to install on your computer.

**Heat between pores.** Silicon at 300 K, with columns of pores 54 nm apart:

```python
from interfacephonons.phonon_spectrum import load_silicon
from interfacephonons.phonon_transport import transport
from interfacephonons.pore_ray_tracing import PoreLattice

silicon = load_silicon(300)  # comes with the toolkit. load_phono3py("kappa-m313131.hdf5", 300) reads another crystal
pores = PoreLattice(spacing=54.3e-9, pitch=13.03e-9, radius=5.43e-9, layout="aligned")  # m
run = transport(pores, silicon, num_phonons=4000, rng=1)
print(run.kappa_bulk, run.kappa, run.kappa_se)  # 123.9, 6.4, 0.1 W/(m K): bulk, between the pores, standard error

edges, bulk, left = run.redistribution("frequency")  # THz, and W/(m K) in each bin without and with the pores
low = edges[1:] <= 4
print(bulk[low].sum()/bulk.sum(), left[low].sum()/left.sum())  # 0.69, 0.25: share of the heat below 4 THz
```

**The same with one mean free path**, if you do not need the spectrum:

```python
from interfacephonons.phonon_spectrum import load_silicon
from interfacephonons.phonon_transport import transport
from interfacephonons.pore_ray_tracing import PoreLattice

one = load_silicon(300).gray()  # gray(300e-9) sets the mean free path to 300 nm
pores = PoreLattice(spacing=54.3e-9, pitch=13.03e-9, radius=5.43e-9, layout="aligned")
print(one.mean_free_path, transport(pores, one, rng=1).kappa)  # 8.7e-08 m, 8.6 W/(m K)
```

**Dispersion of silicon** from the hessian that comes with Example 1:

```python
import numpy as np
from interfacephonons.dynam import acoustic_phonon

data = "examples/Ex1-Phonon-Wavepacket/Datafiles/"
omega, vectors, q = acoustic_phonon(data + "Si-hessian-mass-weighted-hessian.d", data + "data.Si-unwrapped",
                                    num_atoms=54, num_atoms_unit_cell=2, central_unit_cell=14,
                                    lattice_parameter=5.432, skip_lines=9)
speed = np.gradient(omega, q[2], axis=1)*1e-10  # rad/s times angstrom -> m/s
print("speeds at q = 0.93 1/nm (two transverse, longitudinal):", speed[:, 80])  # 5400, 5400, 7800 m/s
```

**Transmission across an interface** with the acoustic mismatch model:

```python
import numpy as np
from interfacephonons.mismatch_models import acoustic_mismatch

speed, density = np.array([8433.0, 5400.0]), np.array([2329.0, 5323.0])  # m/s and kg/m^3
result = acoustic_mismatch(speed, density)
print(result["angle_independent_transmission_coeff"])  # 0.856
```

## Ray tracing

In molecular dynamics (MD) simulations of silicon with closely spaced pores, the heat current becomes *anticorrelated*: heat that has moved forward comes back [[1](#references), [2](#references)]. The shape of the HCACF alone does not tell which kind of scattering causes this. The ray tracing model answers the reverse question: given a scattering rule at the pores, what does the HCACF look like?

The model does not impose a temperature gradient. It follows phonons in a system at equilibrium, builds the HCACF from their flux, and gets the conductivity from the Green-Kubo relation, as an equilibrium MD simulation does. Equation numbers below refer to the arXiv version of [[2](#references)], unless they say otherwise.

**Three changes from the papers.** Diffuse surfaces emit by the cosine law, the energy of a phonon that scatters inside the crystal is [emitted again](#energy-emitted-again) at the same place, and a phonon can strike [several cylinders of a row](#pore-scattering-models). In the papers diffuse surfaces emit uniformly over the half-sphere, that energy is dropped, and a phonon leaves the row after one collision. The setting `PUBLISHED` restores the model of the papers:

```python
from interfacephonons.phonon_ensemble import simulate_ensemble
from interfacephonons.ray_tracing import PUBLISHED

default = simulate_ensemble("DiffCyli", v_g=6.0, tau_mean=50.0, L=120.0, alpha=0.8, num_phonons=2000, rng=1)
papers = simulate_ensemble("DiffCyli", v_g=6.0, tau_mean=50.0, L=120.0, alpha=0.8, num_phonons=2000, rng=1,
                           **PUBLISHED)
```

`transport`, `simulate_pores`, `suppression_table` and `pore_suppression_table` take it in the same way. [The last section](#changes-from-the-published-model) lists what changes and by how much.

### Phonon spectrum

In a real crystal the mean free paths span several orders of magnitude, and pores stop the long ones first. The ray tracing therefore follows all phonons of the crystal by default. [phono3py](https://phonopy.github.io/phono3py/) provides them: for each mode $`i`$ the heat capacity $`C_i`$, the group velocity $`v_i`$, the mean lifetime $`\bar\theta_i`$ and the frequency.

![Mean free paths in silicon, and one mean free path against all phonons](figs/spectrum.png)

*Silicon. (a) Mean free path of every phonon at 300 K, in the bulk and between aligned pores. (b) Share of the bulk conductivity from phonons with a shorter mean free path. (c) Conductivity against the size of the pores, with all phonons and with one mean free path: that of kinetic theory (87 nm) and the median of (b) (386 nm). Solid lines: aligned pores. (d) The HCACF of the aligned pores, over the bulk value at time 0.*

**What the pores do to the spectrum.** Without pores, phonons below 4 THz carry 69 % of the heat in silicon at 300 K. Between aligned pores they are the ones that lose most (figure at the [top of this page](#interfacephononstoolkit)):

| Aligned pores | Conductivity, W/(m K) | Heat below 4 THz | Heat above 8 THz |
| --- | --- | --- | --- |
| No pores | 123.9 | 69 % | 6 % |
| 5 µm apart | 55.1 ± 0.1 | 58 % | 9 % |
| 1 µm apart | 34.6 ± 0.1 | 45 % | 12 % |
| 200 nm apart | 15.8 ± 0.1 | 31 % | 19 % |
| 54 nm apart | 6.4 ± 0.1 | 24 % | 27 % |

`run.redistribution` returns these spectra over the frequency or the mean free path, `run.suppression` the factor for each mode, and `run.scaled(200e-9)` the same pores with another size, without tracing again. This is the spectrum of the *heat flow*, not of the number of phonons: at equilibrium pores do not change how many phonons there are at each frequency in this model.

**One mean free path** is an option, `spectrum.gray()`. It keeps the bulk conductivity and the mean speed, and is enough to see trends with the Knudsen number, which is why most of the sections below use it. For the size of the pores no single value works: with the 87 nm of kinetic theory the conductivity of silicon between aligned pores is up to 1.7 times that with all phonons, and with the median of 386 nm it is between 0.34 and 1.18 times that.

**The model.** Each mode sees the pores with its own Knudsen number $`\mathrm{Kn}_i=v_i\bar\theta_i/d`$, where $`d`$ is the distance between the rows. If the path of a phonon ended when it scatters inside the crystal, each mode would be a gray gas of its own. This is the multi-gray model of [[3](#references)]:

```math
\kappa_x = \frac{1}{3}\sum_i C_i v_i^2\bar\theta_i\,S(\mathrm{Kn}_i)
```

$`S=\kappa_x/\kappa_\mathrm{bulk}`$ is the suppression of a gray gas. By default the energy is [emitted again](#energy-emitted-again) instead, and it does not stay in its mode: it goes to the mode $`i`$ with the probability [[20](#references)]

```math
P_i = \frac{C_i/\bar\theta_i}{\sum_j C_j/\bar\theta_j}
```

All modes then share one temperature field $`g(\mathbf{r})`$, and the conductivity of the spectrum is no longer a sum of gray conductivities. The averages over flights in [Energy emitted again](#energy-emitted-again) still are sums over the modes, each with the weight $`P_i`$. So the ray tracing runs once per Knudsen number, each mode is looked up in that table, and $`g`$ follows from the sums. One table serves all crystals, temperatures and sizes of the same geometry.

`transport` does all of this for [resolved pores](#resolved-pores), and for the [mean-field models](#pore-scattering-models) with `PoreRows`. The steps are also available one by one:

```python
import numpy as np
from interfacephonons.phonon_spectrum import load_silicon, multigray_conductivity, suppression_table
from interfacephonons.phonon_transport import PoreRows, transport

silicon = load_silicon(300)
time = np.linspace(0, 40e-12, 101)
run = transport(PoreRows("DiffCyli", alpha=0.8, spacing=120e-9), silicon, time, num_phonons=2000, acf_phonons=1000, rng=1)
print(run.kappa, run.kappa_se, run.acf.min()/run.acf[0])  # W/(m K), and the depth of the dip of the HCACF

table = suppression_table("DiffCyli", alpha=0.8, kn=[0.1, 0.3, 1, 3, 10], num_phonons=2000, rng=1)
for temperature in 100, 300, 600:
    print(temperature, multigray_conductivity(load_silicon(temperature), table, spacing=120e-9))
```

- **Another crystal.** `load_phono3py("kappa-m313131.hdf5", 300)` reads what `phono3py --mesh 31 31 31 --br --isotope --ts 300` writes. The forces can come from first principles, or from any potential in LAMMPS as in [Example 15](examples/Ex15-Phonon-Spectrum). Without phono3py, pass arrays to `PhononSpectrum`.
- **Silicon** at 100, 200, 300, 400, 500 and 600 K comes with the toolkit, `load_silicon`. The forces are those of the example Si-PBEsol of phono3py, on a grid of 31³ wave vectors and with natural isotopes. The bulk value at 300 K is 123.9 W/(m K); measured is about 148.
- **To compare with MD** use `classical=True`, which gives every mode the heat capacity $`k_B`$, and `isotopes=False` if every element has one mass.
- With `**PUBLISHED` a table can hold the HCACF too, and `multigray_acf` adds it up (Eq. 9 of [[3](#references)]).
- `cumulative_conductivity` gives the conductivity against the mean free path, and `fit_matthiessen` the fits of Eqs. 11 and 12 of [[3](#references)].

**Limits.** The modes keep their frequencies, speeds and lifetimes of the bulk, and each flies in all directions with the same probability. Phonon-phonon scattering enters only through the lifetimes (relaxation time approximation): each event forgets the direction and the mode. Normal scattering then resists the heat flow as much as Umklapp scattering does, which makes the conductivity somewhat too low. [Normal and Umklapp collisions](#normal-and-umklapp-collisions) treats the two apart. The volume of the pores is not included: for pores with the volume fraction $`\phi`$, multiply by $`1-\phi`$. Eq. 10 of [[3](#references)] prints $`\phi`$ there, but Eq. 11 and Fig. 7 need $`1-\phi`$.

### Against the 2024 paper

Fig. 7 of [[3](#references)] has the HCACF of silicon with the Stillinger-Weber potential between these pores, from ray tracing with an almaBTE spectrum and from MD. [Example 15](examples/Ex15-Phonon-Spectrum) computes the spectrum of the same potential with LAMMPS and phono3py.

![Ray tracing with a phono3py spectrum against the 2024 paper](figs/paper.png)

*HCACF at 300 K with classical heat capacities, each over its own value at time 0. Lines: this toolkit. Points: read off Fig. 7(a) of [[3](#references)], to about 0.02. (a) The published ray tracing model, with isotopes. (b) The default model against MD, without isotopes, because all atoms have the same mass in MD. Bands: standard error.*

- **The published ray tracing is reproduced** (a), with a root mean square difference of 0.02 or less. This needs scattering by isotopes in the spectrum, which almaBTE includes by default, although the atoms in the MD runs all have one mass.
- **Staggered pores:** the default model follows MD more closely than the published one (root mean square 0.034 against 0.056), above all at long times.
- **Aligned pores:** the dip of the default is too deep. It reaches −0.163 ± 0.003 at 14 ps, MD about −0.09 at 16 to 18 ps, and the published model −0.087. The published model leaves out energy that comes back, which makes the dip shallower.
- **No pores:** the correlation decays faster in MD than with phono3py, so the lifetimes in MD are shorter. The paper points to scattering of four and more phonons, which MD includes and these spectra do not. This affects the curves with pores too, and was not separated from the other differences.
- **Not reproduced:** Fig. 7(d), the conductivity against the mean free path. There about 60 % of the bulk conductivity comes from mean free paths below 200 nm, with phono3py about 20 %. The cause is not known.


### Against molecular dynamics of the same pores

Fig. 7(a) leaves open why the default model has a deeper dip for aligned pores than MD. [Example 23](examples/Ex23-Green-Kubo-MD) has the LAMMPS files to run MD of the pores that the ray tracing sees, and [`interfacephonons.green_kubo`](src/interfacephonons/green_kubo.py) turns the heat current into an HCACF in W/(m K ps), the unit of the ray tracing. **The full runs are not done yet.** They take days on a few cores. Short runs with aligned pores 27 nm apart already show three things:

- **Do not divide by the start of the MD curve.** The current of atoms also has fast oscillations that carry no heat. The raw HCACF starts at 5.4 times $`\sum_i C_i v_i^2/3`$, where that of the phonons starts. Averaged over 0.5 ps it starts at 1.11 ± 0.05 times that. The depth of a normalized dip therefore depends on the smoothing. The example compares absolute values.
- **The heat current of LAMMPS is close enough.** For the Stillinger-Weber potential `compute heat/flux` with `stress/atom` is not the exact energy current: in a free nanocrystal with a hole, it differs by 40 to 50 % from what energy conservation gives. The plugin of the example has the exact one, which agrees within 0.4 %. But most of the difference oscillates fast. Averaged over 0.5 ps the two have a correlation of 0.98, and the one of LAMMPS has 7 % less power. Its dip is 10 % shallower, which does not explain −0.09 against −0.16. For the crystal without pores, others find nearly the same conductivity from both [[39](#references)].

- **MD has at least as deep a dip as the default model here.** In absolute terms, over $`\sum_i C_i v_i^2/3`$, it reaches −0.29 ± 0.06 at 7 ps in 1.0 ns of the example's cell `small`, and −0.32 ± 0.04 at 8 ps in a thinner cell. The default model has −0.18 at 7 ps, mirror pores −0.13 and the published model −0.08. This is the other way round than in Fig. 7(a), and only the full runs can settle it.

The first two are from a cell of 1.1 nm along the pores and 1.9 ns in total.

### Heat current fluctuations in a bulk crystal

**Green-Kubo.** The thermal conductivity tensor is the time integral of the HCACF (Eq. 4):

```math
\boldsymbol{\kappa} = \frac{V}{k_B T^2}\int_0^\infty d\tau\,\langle \mathbf{J}(t)\otimes\mathbf{J}(t+\tau)\rangle
```

Here $`\mathbf{J}`$ is the heat flux in the volume $`V`$ at temperature $`T`$. Three times must be kept apart: the clock time $`t`$, the correlation time $`\tau`$, and the lifetime $`\theta`$ of one phonon, whose mean is $`\bar\theta`$.

**Sum over modes.** A mode with wave vector $`\mathbf{k}`$, polarization $`p`$, angular frequency $`\omega`$ and group velocity $`\mathbf{v}`$ carries heat in proportion to its occupancy $`n(t)`$. The mean fluxes of opposite wave vectors cancel, so only the deviations from the mean count (Eq. 5):

```math
\mathbf{J}(t) = \sum_{\mathbf{k}p}\left(n_{\mathbf{k}p}(t)-\langle n_{\mathbf{k}p}\rangle\right)\frac{\hbar\omega_{\mathbf{k}p}\mathbf{v}_{\mathbf{k}p}}{V},
\qquad
\langle n_{\mathbf{k}p}\rangle = \frac{1}{e^{\tilde\omega_{\mathbf{k}p}}-1},
\qquad
\tilde\omega_{\mathbf{k}p} = \frac{\hbar\omega_{\mathbf{k}p}}{k_B T}
```

If the fluctuations of different modes are independent, the cross terms vanish and the HCACF is a sum of the autocorrelations of single modes (Eq. 6):

```math
\langle \mathbf{J}(t)\otimes\mathbf{J}(t+\tau)\rangle = \sum_{\mathbf{k}p}\left(\frac{\hbar\omega_{\mathbf{k}p}}{V}\right)^2 \mathbf{v}_{\mathbf{k}p}\otimes\mathbf{v}_{\mathbf{k}p}\,\left\langle\left(n_{\mathbf{k}p}(t)-\langle n_{\mathbf{k}p}\rangle\right)\left(n_{\mathbf{k}p}(t+\tau)-\langle n_{\mathbf{k}p}\rangle\right)\right\rangle
```

**One fluctuation.** The occupancy is a random step function (panel a below). It keeps a value for a time $`\theta`$, until anharmonic scattering resets it. One such step is a boxcar of duration $`\theta`$ (panel b), with this autocorrelation and running integral (panel c; Eqs. 26 to 28):

```math
A(\tau,\theta) = (\theta-\tau)\,H(\theta-\tau),
\qquad
C(\tau,\theta) = \int_0^\tau d\tau' A(\tau',\theta) =
\begin{cases} \theta\tau-\tau^2/2 & \tau<\theta \\ \theta^2/2 & \tau\ge\theta \end{cases}
```

$`H`$ is the Heaviside step function. The contribution to the conductivity therefore grows with the *square* of the lifetime.

**Average over fluctuations.** The occupancies follow the canonical distribution, and random scattering at a constant rate gives exponentially distributed lifetimes (Eqs. 7 and 29):

```math
P_n = e^{-n\tilde\omega}\left(1-e^{-\tilde\omega}\right),
\qquad
P_{\bar\theta}(\theta) = \frac{1}{\bar\theta}\,e^{-\theta/\bar\theta}
```

The average over both (Eqs. 25, 32 and 33) is

```math
\left\langle\left(n(t)-\langle n\rangle\right)\left(n(t+\tau)-\langle n\rangle\right)\right\rangle
= \sum_{n=0}^{\infty}\frac{P_n}{\bar\theta}\left(n-\langle n\rangle\right)^2\int_0^\infty d\theta\,P_{\bar\theta}(\theta)\,A(\tau,\theta)
= \frac{e^{\tilde\omega}}{\left(e^{\tilde\omega}-1\right)^2}\,e^{-\tau/\bar\theta}
```

and the conductivity accumulated up to the correlation time $`\tau`$ follows (Eq. 8):

```math
\boldsymbol{\kappa}(\tau) = \sum_{\mathbf{k}p}\left(\frac{\hbar\omega_{\mathbf{k}p}}{V}\frac{d\langle n_{\mathbf{k}p}\rangle}{dT}\right)\mathbf{v}_{\mathbf{k}p}\otimes\mathbf{v}_{\mathbf{k}p}\,\bar\theta_{\mathbf{k}p}\left(1-e^{-\tau/\bar\theta_{\mathbf{k}p}}\right)
```

The first bracket is the volumetric heat capacity of the mode. With one group velocity and one lifetime for all modes, and cubic symmetry, this is the kinetic theory result (Eq. 9), with the mean free path $`\lambda=v_g\bar\theta`$:

```math
\kappa_{xx}(\infty) = \tfrac{1}{3}\,C_v\,v_g\,\lambda
```

**Who carries the heat.** Three cumulative distributions answer this for phonons that all have the same mean lifetime. Over the correlation time (Eq. 10), over the lifetime (Eq. 11), and over the fraction $`f`$ of fluctuations, ranked from the shortest to the longest (Eq. 12):

```math
\frac{\kappa(\tau)}{\kappa_\infty} = 1-e^{-\tau/\bar\theta}
```

```math
\frac{\kappa(\theta)}{\kappa_\infty} = \frac{\int_0^\theta d\theta'\,\theta'^2 P_{\bar\theta}(\theta')}{\int_0^\infty d\theta'\,\theta'^2 P_{\bar\theta}(\theta')} = 1-\frac{1}{2}\left[2+\frac{\theta}{\bar\theta}\left(2+\frac{\theta}{\bar\theta}\right)\right]e^{-\theta/\bar\theta}
```

```math
\frac{\kappa(f)}{\kappa_\infty} = f+(1-f)\ln(1-f)\left[1-\tfrac{1}{2}\ln(1-f)\right]
```

![Fluctuations of one mode and the cumulative conductivity distributions](figs/fluctuations.png)

*(a) Random occupancy of a mode. (b, c) One fluctuation, its autocorrelation and the integral of it. (d) Cumulative conductivity over correlation time and over lifetime. (e) Cumulative conductivity over the fraction of fluctuations. (f) Cumulative conductivity over the occupancy.*

- Short-lived fluctuations contribute very little, although $`\kappa(\tau)`$ rises fast: every fluctuation with $`\theta\gt \tau`$ contributes at the correlation time $`\tau`$ (panel d).
- The longest-lived 7 % of the phonons, which survive for more than about 2.7 mean lifetimes, carry half of the heat. The longest-lived 20 % carry 78 % (panel e).
- So phonons that fly much farther than the mean free path matter, and pores spaced more widely than the mean free path still affect the conductivity. A deterministic Boltzmann transport calculation has to include this spread of lifetimes around each mean.
- The same average can be split by occupancy (panel f):

```math
\frac{\kappa(n)}{\kappa_\infty} = \frac{\sum_{n'=0}^{n}P_{n'}\left(n'-\langle n\rangle\right)^2}{\sum_{n'=0}^{\infty}P_{n'}\left(n'-\langle n\rangle\right)^2}
```

  At $`\tilde\omega=1`$ the mean occupancy is only 0.58, yet occupancies of two and more account for 72 % of the conductivity.

### Correlated scattering

A pore scatters a phonon elastically from one mode into another. The flux before and after the event is then correlated, and the modes can no longer be treated one by one. Instead, the model of the papers follows the *energy packet* from its birth, through all elastic collisions, to the phonon-phonon scattering event that annihilates it. Even a diffuse collision reverses the velocity component normal to the surface, so it also produces anticorrelation.

For a gray population with $`D`$ modes per unit volume, the HCACF along x is an average over unit packets (Eq. 13):

```math
\langle J_x(t)J_x(t+\tau)\rangle = \frac{D}{V\bar\theta}\,\frac{e^{\tilde\omega}}{\left(e^{\tilde\omega}-1\right)^2}\left(\hbar\omega v_g\right)^2\left\langle A_{xx}(\tau,\theta,\mathbf{r},\hat\Omega)\right\rangle
```

and the conductivity relative to the bulk is (Eq. 14)

```math
\frac{\kappa(\tau)}{\kappa_\mathrm{bulk}} = \frac{3}{\bar\theta^2}\int_0^\tau d\tau'\left\langle A_{xx}(\tau',\theta,\mathbf{r},\hat\Omega)\right\rangle = \frac{3}{\bar\theta^2}\left\langle C_{xx}(\tau,\theta,\mathbf{r},\hat\Omega)\right\rangle
```

$`A_{xx}`$ is the autocorrelation of $`v_x(t)/v_g`$ of one packet, born at $`\mathbf{r}`$ in the direction $`\hat\Omega`$ with lifetime $`\theta`$. The average also runs over the possible outcomes of every collision. The code takes it by Monte Carlo sampling, with 20,000 packets by default.

![Path of one phonon between walls, its flux and its autocorrelation](figs/trajectory.png)

*One phonon between specular walls at Kn = 2.5. Each reflection reverses its flux, which makes its autocorrelation negative and undoes part of the integral.*

The integral over all correlation times is half the squared displacement $`\Delta x`$ between birth and annihilation. With `re_emission=False`, `simulate_ensemble` uses this for the final conductivity, which therefore has no time-step error:

```math
\frac{\kappa_x}{\kappa_\mathrm{bulk}} = \frac{3}{2}\,\frac{\langle\Delta x^2\rangle}{\left(v_g\bar\theta\right)^2}
```

### Energy emitted again

A phonon that scatters inside the crystal passes on its energy, and that energy is still at the same place. In front of an obstacle more of it turns back than goes on. Paths that end there miss this and let too much heat across: even walls that reflect everything seem to conduct. By default the energy therefore leaves the same place in a new random direction, and the path goes on. This is the Boltzmann equation in the relaxation time approximation, with a local temperature that conserves energy.

The conductivity is half the growth rate of the squared displacement at long times,

```math
\kappa_x = \frac{C}{2}\,\frac{\langle\Delta x^2(2t_w)\rangle-\langle\Delta x^2(t_w)\rangle}{t_w}
```

with a window $`t_w`$ of six estimated relaxation times. $`C`$ is the volumetric heat capacity. The result `kappa_half` uses half the window, to check that it has converged.

**Without long paths.** For short mean free paths a phonon scatters many times between two rows, and long paths take a long time to compute. `interfacephonons.temperature_field` needs only the flights from one scattering event to the next. A flight from $`\mathbf{r}_0`$ to $`\mathbf{r}_1`$ has the displacement $`d_x`$ along x. Let $`g(\mathbf{r})`$ be the mean displacement still to come for energy that is emitted at $`\mathbf{r}`$. Energy conservation fixes it, and the conductivity follows:

```math
g(\mathbf{r}_0) = \left\langle d_x+g(\mathbf{r}_1)\right\rangle,
\qquad
\kappa_x = \frac{C}{2\bar\theta}\left\langle\left(d_x+g(\mathbf{r}_1)-g(\mathbf{r}_0)\right)^2\right\rangle
```

$`x+g(\mathbf{r})`$ is the shape of the temperature field in a unit gradient. With $`g=0`$ this is the model with paths that end. The tables of the [phonon spectrum](#phonon-spectrum) section use this form. It agrees with long paths and, between walls, with a direct solution of the Boltzmann equation, `interfacephonons.scattering_limits.wall_conductivity`.

### Pore scattering models

Rows of scatterers lie normal to x at a distance $`d`$. Two numbers describe the geometry: the Knudsen number and the blocked fraction $`\alpha`$.

```math
\mathrm{Kn} = \frac{v_g\bar\theta}{d}
```

| `mode` | Row of scatterers | Meaning of $`\alpha`$ | After a collision |
| --- | --- | --- | --- |
| `SpecWall` | Permeable plane | Probability of reflection | $`v_x`$ changes sign |
| `DiffWall` | Permeable plane | Probability of reflection | New random direction on the side the phonon came from |
| `SpecCyli` | Palisade of cylindrical pores along y | Pore diameter over pore spacing, $`2r/L`$ | Mirror reflection at the point of impact |
| `DiffCyli` | Palisade of cylindrical pores along y | Pore diameter over pore spacing, $`2r/L`$ | New random direction about the normal at the point of impact |

**Palisades.** Let $`\chi`$ be the angle of the path to the x axis in the x-z plane, $`\tan\chi=v_z/v_x`$. The gaps that such a phonon sees let it pass with the probability (Eq. 36)

```math
T(\chi) = 1-\frac{\alpha}{|\cos\chi|}
```

At grazing angles $`T(\chi)\lt 0`$: the cylinders shadow each other and nothing passes. A phonon that is not transmitted strikes a cylinder at an angle $`\beta`$ to the surface normal, drawn from

```math
P(\beta) = \frac{\cos\beta}{\sin\beta_\mathrm{max}-\sin\beta_\mathrm{min}}
```

Without shadowing, $`\beta_\mathrm{min}=-\pi/2`$ and $`\beta_\mathrm{max}=\pi/2`$. With shadowing (Eqs. 37 and 38, written with $`|\cos\chi|`$ so that they also hold for phonons that move towards −x):

```math
\beta_\mathrm{min} = \begin{cases}\arcsin\left(1-\dfrac{2|\cos\chi|}{\alpha}\right) & \cos\chi\sin\chi>0 \\ -\dfrac{\pi}{2} & \text{otherwise}\end{cases}
\qquad
\beta_\mathrm{max} = \begin{cases}-\arcsin\left(1-\dfrac{2|\cos\chi|}{\alpha}\right) & \cos\chi\sin\chi<0 \\ \dfrac{\pi}{2} & \text{otherwise}\end{cases}
```

A specular cylinder turns the path to a new angle and leaves $`v_y`$ unchanged (Eq. 39):

```math
\chi' = \chi+\pi-2\beta
```

A diffuse cylinder has its surface normal at the angle $`\chi+\pi-\beta`$ in the x-z plane. The phonon leaves in a random three-dimensional direction about that normal, so $`v_y`$ changes too.

**Second collision.** After that the next cylinder of the row can be in the way. The papers neglect this, so in their model a phonon gets through a row even at α = 1, where the cylinders touch. Here the point that was struck and the new direction fix the path to the next cylinder. If the path meets it, the phonon is scattered there as well, until it leaves the row (`interfacephonons.palisade`). This needs no new parameter. `second_collision=False` restores the single collision.

![Second collision within a row of cylinders](figs/palisade.png)

*(a) A phonon between two mirror cylinders at α = 0.84. (b) Share of an isotropic phonon gas that gets through one row. (c) Conductivity across the rows at Kn = 1, with energy that is emitted again. Lines: palisade models. Markers: [resolved pores](#resolved-pores) that are 33 times closer to each other than the rows. Nothing is fitted.*

Three exact results, derived for the tests of this toolkit, hold for specular cylinders and for diffuse ones with the cosine law, unless noted:

- An isotropic phonon gas stays isotropic. With a single collision it does not: at α = 1 and Kn = 2.5 the HCACF at time 0 was about a quarter (specular) or a fifth (diffuse) lower than in the bulk.
- A phonon of an isotropic gas that meets a row strikes $`\pi\alpha/2`$ cylinders on average, the surface of the cylinders over that of the two sides of the row.
- Specular cylinders let the share $`1-\alpha`$ of the gas through, as a wall with the same $`\alpha`$ does. Diffuse ones let less through.

**Emission law of diffuse surfaces.** "A random direction in the half-space" does not fix how the directions are distributed. The argument `emission` selects the law, in terms of the cosine $`\mu_n`$ to the surface normal:

```math
p_\mathrm{uniform}(\mu_n) = 1,
\qquad
p_\mathrm{cosine}(\mu_n) = 2\mu_n
```

- `"cosine"` (default) is Lambert's law. It keeps an isotropic phonon gas isotropic at a diffuse wall, as equilibrium requires.
- `"uniform"` is uniform over the solid angle, as in the papers. It does not keep the gas isotropic: a wall sends out more phonons at grazing angles than arrive there.

![Transmission of a palisade, angle of incidence and emission laws](figs/emission.png)

*(a) Transmission of a palisade. (b) Density of the angle of incidence, without and with shadowing. (c) The two emission laws: sampled by the code (bars) and exact (lines).*

**Limits of the palisade models.** They are mean-field models: a row has no thickness, and a phonon meets each row at a random place along z. They stand for pores that are much closer to each other than the rows, and whose places in different rows are unrelated. At Kn = 1 they agree with the [resolved pores](#resolved-pores) within 3 %. In a periodic lattice some straight corridors lead through many rows. Long mean free paths use them, so at Kn = 10 resolved pores conduct more: by 26 % (diffuse) and 32 % (specular) at α = 0.5, and by less than 10 % at α = 0.9.

### Anticorrelated heat current

Pores that send phonons back make the heat current anticorrelated: the HCACF drops below zero, and part of the conductivity that has already accumulated is undone.

![Autocorrelation and cumulative conductivity of the four scattering models](figs/hcacf.png)

*HCACF (top) and accumulated conductivity (bottom) of the four models at Kn = 2.5, relative to the bulk.*

At $`\alpha=1`$ (20,000 phonons, ± one standard error):

| Model | Depth of the dip | Time of the dip $`\tau/\bar\theta`$ | $`\kappa_x/\kappa_\mathrm{bulk}`$ |
| --- | --- | --- | --- |
| Specular wall | −0.473 ± 0.003 | 0.47 | 0 |
| Diffuse wall | −0.447 ± 0.002 | 0.49 | 0 |
| Specular palisade | −0.457 ± 0.002 | 0.48 | 0 |
| Diffuse palisade | −0.452 ± 0.002 | 0.49 | 0 |

Walls that reflect everything and cylinders that touch let no heat through, so the negative part of the HCACF cancels the positive part completely.

Rows that let nothing through ring, with several dips one after the other: the second one is −0.066 ± 0.003 for specular walls and −0.04 to −0.05 for the other three. At $`\alpha=0.8`$ the second dip is below 0.01 in all models, and one dip dominates. The published model rings only between specular walls ([[2](#references)], Fig. 5). For specular palisades that comes from the missing second collision: with it alone, and nothing else changed, the second dip at $`\alpha=1`$ grows from −0.003 ± 0.001 to −0.027 ± 0.003.

MD simulations of porous silicon also show a single dip [[2](#references)]. There, the loss after the peak of the cumulative conductivity reaches about 80 % when the necks between pores are narrow [[1](#references)].

The HCACF of the specular wall is known exactly for paths that end. This and the next formula were derived for the tests of this toolkit and are not in the papers. A phonon with direction cosine $`\mu`$ crosses $`u=\mu\,\mathrm{Kn}\,\tau/\bar\theta`$ wall spacings in the time $`\tau`$, and each wall multiplies its mean velocity by $`1-2\alpha`$:

```math
\frac{A_{xx}(\tau)}{A_\mathrm{bulk}(0)} = 3\,e^{-\tau/\bar\theta}\int_0^1 d\mu\,\mu^2\,(1-2\alpha)^{\lfloor u\rfloor}\left[1-2\alpha\left(u-\lfloor u\rfloor\right)\right]
```

### Thermal conductivity

The integral of that HCACF gives the conductivity across specular walls for paths that end:

```math
\frac{\kappa_x}{\kappa_\mathrm{bulk}} = 3\int_0^1 d\mu\,\mu^2\left[1-\frac{2\alpha\,\mu\,\mathrm{Kn}\left(1-e^{-1/(\mu\,\mathrm{Kn})}\right)}{1-(1-2\alpha)\,e^{-1/(\mu\,\mathrm{Kn})}}\right]
\;\xrightarrow{\;\mathrm{Kn}\to\infty\;}\;
\frac{3}{4\,\mathrm{Kn}}\left(\frac{1}{\alpha}-1\right)
```

With energy that is emitted again the conductivity is lower, except at large Kn, where both have the same limit. `wall_conductivity` in `interfacephonons.scattering_limits` solves the Boltzmann equation for that case. The module also has the diffuse walls and the palisades in the dilute limit $`\alpha\to0`$.

![Conductivity against the Knudsen number](figs/conductivity.png)

*Conductivity at α = 0.5, across (top) and along (bottom) the scatterers. Points: Monte Carlo, 20,000 phonons each, with standard errors that are mostly smaller than the markers. Lines: exact, for specular walls and for diffuse walls with the cosine law.*

- Specular scatterers leave the transport along y unchanged. Diffuse ones reduce it.
- Specular and diffuse walls conduct nearly the same across the walls. Only with the uniform emission law do diffuse walls suppress $`\kappa_x`$ clearly more.

### Super-suppression of the mean free path

A phonon that starts at a random place between two rows travels, on average, this far along x before a row stops it (Eq. 2):

```math
\Lambda_\mathrm{eff} = \sum_{n=0}^{\infty} d\left(\tfrac{1}{2}+n\right)(1-\alpha)^n\alpha = d\left(\frac{1}{\alpha}-\frac{1}{2}\right)
```

If the scattering is uncorrelated, this distance is also the mean free path that limits the conductivity. If the phonon is sent back, it undoes part of its own transport, and the effective length is shorter than the geometry suggests (Eq. 3):

```math
\Lambda_\mathrm{eff} = \sum_{n=0}^{\infty} d\,n\,(1-\alpha)^n\alpha = d\left(\frac{1}{\alpha}-1\right)
```

This is *super-suppression*. The scattering strength $`C=d/\Lambda_\mathrm{eff}`$ measures it, through Matthiessen's rule for phonons with the mean free path $`\lambda`$ (Eq. 1):

```math
\frac{1}{\kappa(\lambda)} = \frac{1}{\kappa_\mathrm{bulk}(\lambda)}\left(1+\lambda\,\frac{C}{d}\right)
```

![Exact and sampled autocorrelation, and the scattering strength](figs/super_suppression.png)

*(a) HCACF between specular walls in the published model, where paths end: the ray tracing agrees with the exact result. (b) Inverse scattering strength at Kn = 10 from `scattering_strength`. All four models lie below the uncorrelated line.*

The dotted line, $`\tfrac{3}{4}(1/\alpha-1)`$, is the large-Kn limit of the specular wall from the previous section.

The descriptors of the dip and the power law of Eq. 15 are in `interfacephonons.hcacf_analysis`. [Phonon spectrum](#phonon-spectrum) applies the suppression to all modes of a crystal.

### Resolved pores

`interfacephonons.pore_ray_tracing` drops the mean-field assumption: phonons fly through a periodic lattice of cylinders and scatter at the point of impact (Section 3.2.4). The pores are **along z** here, and along y in the palisade models above. In both, x is the direction across the pores.

- `"aligned"`: the pores of all rows are at the same x, in dense columns a distance $`d`$ apart.
- `"staggered"`: every other row is shifted by $`d/2`$.
- `specularity` is the probability of a mirror reflection, the same for all phonons. The rest is diffuse, with the two emission laws above. [Rough surfaces](#rough-surfaces) let it depend on the wavelength and the angle.
- `thermalization` is the probability that a phonon is absorbed and its energy emitted again at the same place, in any mode. In a gray gas this is the same as diffuse scattering. In a [phonon spectrum](#phonon-spectrum) it is not, because the mean free path changes. With `re_emission=False` the energy that is emitted counts as uncorrelated, which removes the backscattering.

```python
from interfacephonons.pore_ray_tracing import PoreLattice, simulate_pores

lattice = PoreLattice(spacing=54.3, pitch=13.03, radius=5.43, layout="aligned")  # nm
run = simulate_pores(lattice, v_g=6.0, tau_mean=9.05, num_phonons=2000, rng=0)  # nm/ps and ps, so Kn = 1
bulk = 6.0**2*9.05/3
print((1 - lattice.porosity)*run.kappa_cv/bulk, run.kappa_cv_se/bulk)  # x, y, z over the bulk, and standard error
```

Results are per volume of solid. The factor 1 − porosity turns them into the suppression $`S`$ of [[3](#references)], Eq. 11.

![Suppression and autocorrelation for resolved pores](figs/pores.png)

*(a, b) Suppression for the geometry of [[3](#references)], Fig. 7, with diffuse pores: the default and the published model. The lines are the fits published there, not fitted here. (c) At Kn = 1 the HCACF of the aligned pores turns negative, and more so in the default model. That of the staggered pores does not.*

The published model agrees with the Monte Carlo points of that figure. For staggered pores those points lie above the published fit from Kn of about 3, by a factor of 4 at Kn = 100. The default model conducts less, about half as much for aligned pores at Kn from 0.1 to 1, so those points and fits do not describe it. That it meets the fit for aligned pores above Kn of about 20 is a coincidence: the fit is below the published points there.

The L = 26 nm in that figure spans two rows of pores, so `pitch` is 13 nm. For mean free paths much shorter than the pores the default model turns into Fourier's law, with the heat that flows around the pores: $`\kappa_x`$ per volume of solid is 0.713 ± 0.009 (aligned) and 0.881 ± 0.003 (staggered) of the bulk value for Kn from 0.0003 to 0.003, and Laplace's equation gives 0.70 and 0.88. The published model does not contain that resistance and gives 1.

### Random pores and membranes

`PoreLattice` has pores of one size on a regular lattice, without an end along z. A `PoreCell` from `interfacephonons.pore_cell` takes pores of any size at any place, and can be a **membrane** with two surfaces and holes through it. It goes wherever a `PoreLattice` goes: `transport`, `simulate_pores`, `pore_suppression_table` and `pore_spectrum_acf`.

```python
import numpy as np
from interfacephonons.phonon_spectrum import load_silicon
from interfacephonons.phonon_transport import transport
from interfacephonons.pore_cell import PoreCell, random_pores

rng = np.random.default_rng(0)
radii = 20e-9*rng.lognormal(0, 0.3, 24)  # m. 24 pores of mixed sizes, from any distribution
pores = random_pores(radii, porosity=0.2, thickness=100e-9, gap=5e-9, rng=rng)  # holes in a membrane of 100 nm
run = transport(pores, load_silicon(300), num_phonons=2000, rng=1)
print(run.kappa, run.kappa_se, (1 - pores.porosity)*run.kappa)  # W/(m K), per volume of solid and of the whole membrane

film = PoreCell(1e-6, 1e-6, thickness=100e-9)                                             # without holes
square = PoreCell(300e-9, 300e-9, [(0, 0, 100e-9)], thickness=145e-9)                     # x, y and radius of each pore
polished = PoreCell(300e-9, 300e-9, [(0, 0, 100e-9)], 145e-9, surface_specularity=0.5)    # smoother than the holes
```

- **Cell.** A rectangle `length` × `width` that repeats along x and y. The pores are along z, the heat flows along x, in the plane of the membrane. `cell.turned()` swaps x and y. `PoreCell.from_lattice` turns a `PoreLattice` into a membrane.
- **Random pores.** `random_pores` places them one after the other where they fit, without overlap. This works up to a porosity of about 0.5. One cell is one sample: average over several.
- **Surfaces** are diffuse like the pores. `specularity`, `thermalization` and `roughness` act on both, and `surface_specularity` sets the membrane surfaces apart.

![Membranes with holes against published Monte Carlo results, and random pores](figs/membranes.png)

*Silicon at 300 K with diffuse surfaces, per volume of solid. (a, b) Membranes of 145 nm with holes: conductivity over that without holes. Lines: this toolkit, not fitted. Points: the Monte Carlo of Lacroix et al. [[29](#references)], read from their figures. (c) One random cell with the hole sizes of [[30](#references)]. (d) HCACF between pores of the radius and porosity of [[3](#references)], Fig. 7, on the two lattices of that paper and at random places (average of 6 cells of 48 pores). The legend has the conductivity.*

**Membranes against Lacroix et al.** They compute the same kind of membrane with phonon Monte Carlo and the Green-Kubo formula [[29](#references)]. The table compares the conductivity over that without holes at all 112 of their points, and the conductivity itself with the measured values in their figures.

| Holes, pitch | Points | Mean difference to [[29](#references)] | Root mean square | Ours over measured | Theirs over measured |
| --- | --- | --- | --- | --- | --- |
| Aligned, 160 nm | 12 | +0.014 | 0.021 | 1.05 | 1.10 |
| Aligned, 200 nm | 12 | −0.002 | 0.021 | 0.86 | 0.93 |
| Aligned, 300 nm | 10 | −0.043 | 0.051 | 0.83 | 1.00 |
| Aligned, 350 nm | 14 | −0.034 | 0.047 | 0.85 | 0.99 |
| Aligned, 500 nm | 13 | −0.045 | 0.060 | 0.75 | 0.90 |
| Staggered, 160 nm | 12 | +0.001 | 0.006 | 1.12 | 1.20 |
| Staggered, 200 nm | 12 | −0.002 | 0.015 | 0.85 | 0.93 |
| Staggered, 350 nm | 14 | −0.028 | 0.032 | 0.83 | 0.95 |
| Staggered, 500 nm | 13 | −0.033 | 0.041 | 0.73 | 0.85 |
| All | 112 | −0.020 | 0.037 | | |

- **Large pitch.** We are lower there, by up to 0.117. Their membrane is 5 µm wide, and the 9 columns of holes 500 nm apart leave a rim without holes at both sides, where heat flows easily. With this rim (dashed line) the root mean square difference for aligned holes falls from 0.060 to 0.019. At 160 nm, where the rim is narrow, it rises from 0.021 to 0.039. The strips repeat here, while the sides of their membrane are diffuse surfaces.
- **Without holes** the membrane conducts 58.6 W/(m K) here (0.473 of the bulk value), 63.2 there (0.494), and 75 in the measurement. That is why our conductivities are mostly below the measured ones. For holes 160 nm apart the measured conductivity falls more than either calculation.
- **Lifetimes** differ too. Theirs follow formulas of the Callaway type, those here come from phono3py. With the constants printed in their paper we get 75 W/(m K) for bulk silicon and not their 128, so their phonons could not be used here.

**Random holes of many sizes.** Sledzinska et al. [[30](#references)] etched such membranes of 100 nm, measured them, and computed them with Monte Carlo. With hole sizes drawn from their distribution (its line in the insets of their Fig. 1), without overlap, in 8 cells of 40 holes:

| Porosity | This toolkit, W/(m K) | Their Monte Carlo | Measured |
| --- | --- | --- | --- |
| 0 % | 52.3 | 59.3 ± 1.3 | 60 ± 3 |
| 25 % | 33.0 ± 0.2 | 35.6 ± 0.1 | 19 ± 3 |
| 37 % | 28.6 ± 0.2 | 30.0 ± 0.1 | 11 ± 3 |

The two calculations agree within 5 to 12 %, and both are far above the measured values. The authors name disordered silicon at the hole walls and small, partly etched holes as likely reasons. Neither is in the model. They do not say if their conductivity is per volume of solid, as here. The comparison takes it that way.

**Order matters more than size.** The pores of [[3](#references)], Fig. 7, with a porosity of 13 %:

| Pores | Conductivity, W/(m K) | Lowest point of the HCACF over its start |
| --- | --- | --- |
| Lattice, aligned | 6.5 ± 0.1 | −0.081 ± 0.005 at 15 ps |
| Lattice, staggered | 20.6 ± 0.1 | none |
| Random places | 19.7 ± 0.2 | −0.004 ± 0.002 at 38 ps |
| Random places, mixed sizes | 22.6 ± 0.4 | none |

The anticorrelation comes from the dense columns of the aligned lattice. At random places nearly nothing is left of it, and three times as much heat gets through. Mixed sizes (standard deviation 0.4 of the logarithm of the radius) have less surface at the same porosity, which explains that they conduct a little more.

**Checks.** Without holes the result is Fuchs's formula for a film, also for [rough surfaces](#rough-surfaces). A lattice gives the same as a `PoreCell` and as a `PoreLattice`. For short mean free paths a square lattice of holes follows Laplace's equation, the mean free path between surfaces is 4 V/S, and mirrors as surfaces change nothing.

**Limits**

- Phonons are particles here. Holes a few wavelengths apart, or a membrane a few nanometers thick, change the phonons themselves.
- The pores are straight cylinders along z and do not overlap. Heat across the membrane, from one surface to the other, is not covered: see [Heat flow through the surfaces](#heat-flow-through-the-surfaces).
- The temperature field that `transport` uses is constant through the thickness. Against the paths of `simulate_pores`, which do not need it, this made no difference beyond the errors of 1 to 2 %.
- [Collisions that conserve momentum](#normal-and-umklapp-collisions) need a `PoreLattice`.

[Example 20](examples/Ex20-Membranes) computes the figure and the tables.

### Rough surfaces

So far every phonon scatters at a pore in the same way. In reality a surface is a mirror for waves much longer than its bumps and rough for short ones. Ziman's formula [[25](#references)] combines the two. It gives the probability of a mirror reflection for a phonon with the wave number $`k=2\pi/\text{wavelength}`$ that arrives at the angle $`\theta`$ from the surface normal:

```math
p = \exp\left(-4k^2\eta^2\cos^2\theta\right)
```

$`\eta`$ is the root mean square (rms) roughness of the surface. Ziman's book prints the formula without the angle and with an extra $`\pi`$ in the exponent; this is the corrected form [[26](#references), [27](#references)]. Set `roughness` to use it. Without it, pores are diffuse as before.

```python
from interfacephonons.phonon_spectrum import load_silicon
from interfacephonons.phonon_transport import transport
from interfacephonons.pore_ray_tracing import PoreLattice

pores = PoreLattice(spacing=54.3e-9, pitch=13.03e-9, radius=5.43e-9, layout="aligned")  # m
run = transport(pores, load_silicon(300), roughness=0.3e-9, rng=1,
                num_phonons=1000, kn=[0.03, 0.1, 0.3, 1, 3, 10, 30])  # coarse, leave out this line for good statistics
print(run.kappa, run.kappa_se)  # W/(m K)
for roughness in 0, 0.1e-9, 1e-9:  # m. The same table serves every roughness and size
    print(roughness, run.scaled(roughness=roughness).kappa)
```

![Mirror reflections, conductivity and spectrum of silicon between rough pores](figs/roughness.png)

*Silicon at 300 K between the pores of [[3](#references)], Fig. 7. (a) Share of the phonons that a surface reflects like a mirror, averaged over all angles, for three values of the roughness, and share of the heat in the bulk that longer waves carry. (b) Conductivity over that between diffuse pores. All lengths are scaled together, except the roughness. (c) Heat at each frequency between aligned pores 54 nm apart. (d) The same over that between diffuse pores.*

| $`\kappa_x`$, W/(m K) | Spacing | Mirror | 0.1 nm | 0.2 nm | 0.3 nm | 0.5 nm | 1 nm | Diffuse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Aligned pores | 54 nm | 9.3 ± 0.1 | 8.18 ± 0.05 | 7.42 ± 0.05 | 7.05 ± 0.06 | 6.63 ± 0.05 | 6.40 ± 0.04 | 6.34 ± 0.06 |
|  | 200 nm | 20.9 ± 0.3 | 19.4 ± 0.1 | 17.6 ± 0.1 | 17.0 ± 0.1 | 16.2 ± 0.2 | 15.9 ± 0.2 | 15.8 ± 0.3 |
|  | 1000 nm | 40.7 ± 0.8 | 40.4 ± 0.4 | 37.7 ± 0.4 | 36.7 ± 0.5 | 36.1 ± 0.5 | 35.3 ± 0.5 | 35.1 ± 0.8 |
| Staggered pores | 54 nm | 24.7 ± 0.2 | 23.3 ± 0.1 | 22.3 ± 0.1 | 21.7 ± 0.1 | 21.3 ± 0.1 | 20.8 ± 0.1 | 20.6 ± 0.2 |
|  | 200 nm | 43.0 ± 0.3 | 41.9 ± 0.2 | 40.5 ± 0.2 | 39.9 ± 0.1 | 39.2 ± 0.2 | 38.6 ± 0.2 | 38.1 ± 0.3 |
|  | 1000 nm | 67.2 ± 0.4 | 67.0 ± 0.1 | 65.7 ± 0.3 | 64.8 ± 0.3 | 63.9 ± 0.2 | 63.5 ± 0.2 | 62.9 ± 0.3 |

- **Diffuse pores are a good approximation above about 0.5 nm.** Half of the heat in bulk silicon at 300 K is carried by waves shorter than 1.9 nm, and for those even a roughness of 0.3 nm, about half the lattice constant, is a rough surface. From 0.5 nm on the conductivity is within 5 % of that with diffuse pores.
- **Low frequencies gain most, but carry too little to matter.** At 0.3 nm phonons below 2 THz carry 1.4 to 1.6 times as much heat as between diffuse pores, and those above 4 THz at most 1.1 times. The share of the heat below 4 THz hardly changes, from 25 to 26 % for aligned pores 54 nm apart.
- **Even perfect mirrors stop most of the heat.** Aligned pores 54 nm apart leave 8 % of the bulk value with mirrors and 5 % with diffuse surfaces. The way around the pores matters more than their surface.
- **The dip stays.** For aligned pores 54 nm apart its depth is −0.054 ± 0.003 with mirrors, −0.068 ± 0.003 at 0.1 nm, and between −0.073 and −0.080 for 0.2 nm and more and for diffuse pores.

**The diffuse part.** The surface sends more phonons from steep than from grazing directions into the diffuse part. In equilibrium it must return as many in each direction as it takes, so they leave with a density in proportion to $`(1-p(\theta'))\cos\theta'`$ and not to $`\cos\theta'`$. With the plain cosine law an isotropic phonon gas would not stay isotropic, and a film with Kn = 5 and $`k\eta=0.3`$ would conduct 0.94 of the bulk value along its surfaces instead of the exact 0.86. For films the ray tracing agrees with the exact result, Fuchs's formula with a $`p`$ that depends on the angle (`interfacephonons.rough_surface.rough_film_conductivity`).

**How it works.** A mode sees the surface only through $`k\eta`$. `transport` therefore makes one table for each of 12 values of $`k\eta`$ from a mirror to a diffuse surface, which takes 12 times as long, and looks each mode up between them. With 23 values the results agree within their errors. For one mean free path, `simulate_pores` and `simulate_ensemble` take the number $`k\eta`$ as `k_eta`. Another crystal needs the vectors of its primitive cell for the wave numbers: `load_phono3py(file, 300, cell=...)`.

**Limits**

- The roughness is an input. Take it from a measurement of the sample; the values above are examples, and nothing is fitted.
- The formula holds if the surface height varies slowly, over lengths much longer than the wavelength. For shorter ones it gives too much diffuse scattering [[27](#references)].
- It is a rule for a flat surface that is large against the wavelength. For pores a few nanometers wide, use the [S matrix of the row](#rows-that-scatter-waves).
- A phonon keeps its mode at the surface, so longitudinal waves do not turn into transverse ones. The angle is that of the velocity, not of the wave vector.
- The longest wave on the grid of the silicon spectrum is 9.7 nm. Longer ones are missing, and they would see the smoothest pores.

[Example 16](examples/Ex16-Rough-Pores) computes the table.

### Normal and Umklapp collisions

An Umklapp collision destroys crystal momentum, and so does an isotope. A normal collision conserves it: the phonons drift along together, and the heat flow goes on. Everything above lets both kinds forget the direction. `interfacephonons.normal_scattering` follows Callaway [[21](#references)] instead, as an option:

```math
\frac{\partial\theta_i}{\partial t}+v_i\hat\Omega\cdot\nabla\theta_i = \frac{T-\theta_i}{\bar\theta_i}+\frac{p_i\,\hat\Omega\cdot\mathbf{w}}{\tau_{N,i}},
\qquad
\frac{1}{\bar\theta_i} = \frac{1}{\tau_{N,i}}+\frac{1}{\tau_{U,i}}
```

$`\theta_i(\mathbf{r},\hat\Omega)`$ is the temperature of the phonons of the mode $`i`$ that fly along $`\hat\Omega`$, and $`p_i=q_i/\omega_i`$ their momentum over their energy. Energy conservation fixes the temperature $`T(\mathbf{r})`$, and momentum conservation in normal collisions the drift $`\mathbf{w}(\mathbf{r})`$. Without pores this gives Callaway's formula:

```math
\kappa = \frac{1}{3}\sum_i C_i v_i^2\bar\theta_i+\frac{\left(\sum_i C_i v_i p_i\,\bar\theta_i/\tau_{N,i}\right)^2}{3\sum_i C_i p_i^2\,\bar\theta_i/(\tau_{N,i}\tau_{U,i})}
```

```python
import numpy as np
from interfacephonons.normal_scattering import NormalSpectrum, callaway_conductivity, drift_conductivity, pore_drift_acf, pore_drift_table
from interfacephonons.pore_ray_tracing import PoreLattice

# One mode with Kn = 1, half of its collisions normal. Any consistent units
gray = NormalSpectrum(heat_capacity=[3.0], speed=[1.0], lifetime=[1.0], normal=[0.5], momentum=[1.0])
lattice = PoreLattice(spacing=1.0, pitch=0.24, radius=0.1, layout="staggered")
table = pore_drift_table(lattice, kn=[0.3, 1, 3], num_phonons=2000, rng=1)
result = drift_conductivity(gray, table, spacing=1.0)
print(gray.kappa.sum(), callaway_conductivity(gray))  # bulk: 1 if all collisions resist, 2 with drift
print(result.without, result.kappa, result.gain, result.gain_se)  # the same between the pores
run = pore_drift_acf(gray, lattice, np.linspace(0, 4, 101), num_phonons=200, rng=1)  # run.acf and run.without
```

`load_phono3py_normal` reads the two rates from phono3py, if it was run with `--nu`. `drift_table` and `drift_acf` do the same for rows of scatterers.

**How it works.** The conductivity still follows from single flights. The drift is a second field next to the temperature: with $`a_i=p_i\bar\theta_i/\tau_{N,i}`$, the conductivity is the value of

```math
\sum_i\frac{C_i}{\bar\theta_i}\left[\tfrac{1}{2}\left\langle\left(d_x+g(\mathbf{r}_1)-g(\mathbf{r}_0)-a_i\hat\Omega_0\cdot\mathbf{w}(\mathbf{r}_0)-a_i\hat\Omega_1\cdot\mathbf{w}(\mathbf{r}_1)\right)^2\right\rangle-\tfrac{1}{3}\left(a_i^2+a_ip_i\right)\left\langle\mathbf{w}^2\right\rangle\right]
```

where it is stationary, a minimum in $`g`$ and a maximum in $`\mathbf{w}`$. $`\hat\Omega_0`$ and $`\hat\Omega_1`$ are the first and the last direction of a flight. The HCACF follows from paths without drift by a renewal equation, so no phonon needs a negative weight. Both were derived for this toolkit. The tests compare them with Callaway's formula, with a direct solution of the Boltzmann equation between walls, and with paths that carry the momentum themselves.

![Normal collisions between pores](figs/normal_collisions.png)

*(a) Conductivity across the diffuse pores of [[3](#references)], Fig. 7, for one mean free path and three shares of normal collisions. (b) HCACF of the aligned pores at Kn = 1. (c) Silicon with its phonon spectrum: how much more heat passes if normal collisions conserve momentum. All lengths are scaled together.*

**Silicon.** Little changes, in W/(m K) per volume of solid. About 40 % of the collisions are normal at 300 K, averaged over the modes with the weights $`C_i/\bar\theta_i`$.

| Pores | Spacing | 300 K, all resist | 300 K, drift | Gain | 100 K, all resist | 100 K, drift | Gain |
| --- | --- | --- | --- | --- | --- | --- | --- |
| None (bulk) | | 123.9 | 128.0 | 3.3 % | 731 | 747 | 2.2 % |
| Aligned | 54 nm | 6.48 ± 0.06 | 6.54 ± 0.07 | 1.0 % | 4.41 ± 0.06 | 4.43 ± 0.06 | 0.3 % |
| | 200 nm | 15.8 ± 0.2 | 16.1 ± 0.2 | 2.2 % | 13.4 ± 0.1 | 13.5 ± 0.1 | 0.8 % |
| | 1000 nm | 33.9 ± 0.6 | 35.2 ± 0.6 | 3.7 % | 46.5 ± 0.4 | 47.4 ± 0.4 | 1.9 % |
| Staggered | 54 nm | 20.7 ± 0.1 | 21.2 ± 0.1 | 2.2 % | 21.6 ± 0.2 | 21.8 ± 0.2 | 0.9 % |
| | 200 nm | 38.1 ± 0.1 | 39.4 ± 0.1 | 3.5 % | 53.3 ± 0.3 | 54.2 ± 0.3 | 1.7 % |
| | 1000 nm | 62.7 ± 0.2 | 65.3 ± 0.2 | 4.2 % | 132.1 ± 0.5 | 135.9 ± 0.5 | 2.9 % |

The error of each gain is below 0.1 %, because both conductivities come from the same flights. The dip of the HCACF does not change either: −0.076 ± 0.006 against −0.077 ± 0.006 for aligned pores 54 nm apart at 300 K.

**One mean free path.** If most collisions are normal, much changes at small Kn, where phonons collide with each other more often than with pores. Pores that are close stop the drift. With 80 % normal collisions the bulk gains 400 %. Aligned pores gain 110 ± 6 % at Kn = 0.1, 12 ± 1 % at Kn = 1 and 1.8 ± 0.2 % at Kn = 10. Staggered pores gain 262 ± 4 %, 49 ± 2 % and 7.3 ± 0.5 %.

The drift makes the anticorrelation stronger. For aligned pores at Kn = 1 the dip goes from −0.233 ± 0.006 to −0.352 ± 0.010 with 80 % normal collisions. Staggered pores still show none. [Example 13](examples/Ex13-Normal-Collisions) computes these numbers.

**Limits.** Callaway's model replaces the true collision operator by one with the right rates and the right conserved quantities. In bulk silicon it is close to phono3py's full solution of the Boltzmann equation:

| Gain over the relaxation time approximation, 15³ grid | 100 K | 200 K | 300 K | 500 K |
| --- | --- | --- | --- | --- |
| Full solution (phono3py) | 1.8 % | 2.1 % | 3.3 % | 4.4 % |
| Callaway's formula | 2.6 % | 3.7 % | 3.8 % | 3.7 % |
| With the condition of Allen [[22](#references)] | 9.5 % | 13.4 % | 13.3 % | 12.8 % |

Allen fixes the drift by the total momentum of the phonons instead of its rate of change in normal collisions. That is not used here, because it is far from the full solution. Modes are isotropic, and one temperature serves normal and Umklapp collisions, as in Callaway's paper.

### Rows that scatter waves

All models so far treat a phonon at a pore as a particle: it is reflected like light by a mirror, or leaves in a random direction. That needs wavelengths much shorter than the pores and the gaps between them. In silicon with pores a few nanometers apart they are not, and the waves from neighboring pores interfere. [`interfacephonons.pore_row`](src/interfacephonons/pore_row.py) replaces the rule by a table that comes from the atoms.

**The table.** A row of pores is an "interface" with silicon on both sides, so the harmonic [Green's function](#greens-function-method-negf) gives its S matrix (`Interface.scattering`): for a phonon that arrives in the mode $`m`$, the share $`P_{nm}`$ of its energy that leaves in each mode $`n`$, passed or reflected, in any direction and polarization [[11](#references), [23](#references)]. A periodic row conserves the frequency, the wave vector along the pores, and the wave vector along the row up to multiples of $`2\pi/L`$, where $`L`$ is the distance of the pores. The S matrix is unitary, so

```math
P_{nm}=|S_{nm}|^2,\qquad \sum_n P_{nm}=1,\qquad \sum_m P_{nm}=1
```

The first sum is the conservation of energy. The second one keeps a gas in equilibrium in equilibrium.

**The ray tracing.** A phonon has a mode of the real crystal and flies at its group velocity. When it meets a row it draws its next mode from $`P_{nm}`$. Where it scatters inside the crystal, its energy is [emitted again](#energy-emitted-again) in a random mode $`i`$, with a probability in proportion to $`C_i/\bar\theta_i`$. `row_conductivity` gives the conductivity and `row_acf` the HCACF. `RayRow` sends the same phonons at rough cylinders, to compare with. For rows that act as simple walls, the code agrees with the direct solution of the Boltzmann equation.

![Transmission of a row, packets, conductivity and autocorrelation](figs/pore_row.png)

*Silicon, Tersoff potential, pores 1.9 nm wide and 3.8 nm apart unless noted. (a) Share of a phonon gas in equilibrium that passes one row. The pores that are 7.7 nm apart are 3.8 nm wide. (b) Seven wavepackets in LAMMPS against the S matrix: each point is one outgoing wave. (c) Conductivity across the rows with the lifetimes of silicon at 300 K. (d) HCACF. Nothing is fitted.*

- **Packets agree.** [Example 14](examples/Ex14-Pore-Row) sends seven packets at the rows with LAMMPS, longitudinal and transverse, straight and at an angle. For all 204 outgoing waves together, the share of the energy differs from the S matrix by at most 0.003 for six packets and by 0.006 for the seventh, a slow one with 5 % of its energy still at the row when the run ends.
- **Long waves pass, some shorter ones do not.** Below 0.25 THz, 83 % of the energy passes the row, and near 4 THz 27 %. Rough cylinders let 42 % through at all frequencies.
- **For the conductivity these errors nearly cancel.** With waves it is within 12 % of that with rough cylinders in all cases below. This is no more than the uncertainty of the ray model: atoms do not define the diameter of such a pore better than that. Changing α from 0.52 to 0.50 or 0.54 changes $`\kappa_x`$ of the ray model by 8 to 10 % at 20 nm. Mirror cylinders conduct 29 to 42 % more than the waves for rows 10 to 50 nm apart.
- **The dip stays.** For rows 20 nm apart its depth is −0.027 ± 0.002 with waves and −0.026 ± 0.002 with rough cylinders (pores 1.9 nm wide), −0.096 and −0.098 (2.7 nm wide), and −0.015 and −0.025, all ± 0.002 (7.7 nm apart). With waves it comes up to 2 ps earlier.

| $`\kappa_x/\kappa_\mathrm{bulk}`$ | Distance of the rows | Waves | Rays, rough | Rays, mirror |
| --- | --- | --- | --- | --- |
| 1.9 nm wide, 3.8 nm apart (α = 0.52) | 10 nm | 0.0433 ± 0.0007 | 0.0478 ± 0.0006 | 0.0615 ± 0.0004 |
|  | 20 nm | 0.0727 ± 0.0014 | 0.0829 ± 0.0014 | 0.103 ± 0.001 |
|  | 100 nm | 0.220 ± 0.004 | 0.238 ± 0.004 | 0.272 ± 0.002 |
|  | 1000 nm | 0.560 ± 0.006 | 0.549 ± 0.007 | 0.590 ± 0.003 |
| 2.7 nm wide, 3.8 nm apart (α = 0.69) | 10 nm | 0.0248 ± 0.0005 | 0.0240 ± 0.0003 | 0.0331 ± 0.0002 |
|  | 20 nm | 0.0453 ± 0.0006 | 0.0430 ± 0.0010 | 0.0586 ± 0.0005 |
|  | 100 nm | 0.147 ± 0.003 | 0.152 ± 0.003 | 0.184 ± 0.002 |
|  | 1000 nm | 0.503 ± 0.010 | 0.456 ± 0.009 | 0.499 ± 0.003 |
| 3.8 nm wide, 7.7 nm apart (α = 0.50) | 10 nm | 0.0476 ± 0.0008 | 0.0496 ± 0.0007 | 0.0658 ± 0.0005 |
|  | 20 nm | 0.0802 ± 0.0014 | 0.0906 ± 0.0013 | 0.110 ± 0.001 |
|  | 100 nm | 0.235 ± 0.006 | 0.245 ± 0.007 | 0.284 ± 0.003 |
|  | 1000 nm | 0.561 ± 0.008 | 0.553 ± 0.008 | 0.604 ± 0.003 |

α is the blocked fraction from the volume of the missing atoms. "Rough" uses the modes of the crystal. "Mirror" is `SpecCyli` with a phonon spectrum of the same modes, but with the same speed in all directions. For rough cylinders the two ways agree within 5 %.

**What the model leaves out**

- *Interference between different rows.* A phonon arrives at each row as a particle. This holds if the waves lose their phase on the way, not for perfectly periodic rows that are very close to each other. [Packets between rows of pores](#packets-between-rows-of-pores) shows what it changes.
- *Drift.* Every collision inside the crystal forgets the direction, also the [normal ones](#normal-and-umklapp-collisions).
- *Anharmonic forces at the pores.* The table does not depend on the temperature. [A packet in a crystal at 300 K](#packets-in-a-warm-crystal) loses about 5 % more of its wave at a row than this gives.
- *Real surfaces.* The pores are smooth and as regular as the crystal, with one lattice period along the pores. Reconstruction, oxide and roughness are missing.
- *The width of the row.* As in the [palisade models](#pore-scattering-models) a row has no thickness, so the rows should be farther apart than the pores are wide.
- The frequencies come from the Tersoff potential and the lifetimes from first principles. The conductivity of the bulk is 145 W/(m K) across the rows with this mix, and 137 and 155 W/(m K) in the other two directions, where it should be the same. This is the error of the grid of wave vectors, so only the ratios to the bulk are given.

A table takes about 3 minutes on 4 cores, and the force constants of the row that takes 7.7 nm about 5 minutes more. Monte Carlo ray tracing with transmissions from a Green's function has been done before for grain boundaries in silicon [[24](#references)].

### Superlattices and nanocomposites

So far one crystal had pores. Here heat crosses from one crystal into another one: layers by turns (`Layers`), or spheres and wires of one crystal in the other one, on a cubic lattice or at random places (`Inclusions`). [`interfacephonons.composite_ray_tracing`](src/interfacephonons/composite_ray_tracing.py) follows the phonons, and the transmission of the [interface](#transmission-against-angle) from the atoms decides what they do there. It returns the Green-Kubo conductivity of the whole material. No temperature jump and no resistance is put in.

**At the interface.** A phonon passes with the probability of its frequency, band and angle, and keeps its frequency. In equilibrium as much heat has to cross in both directions at every frequency:

```math
\sum_{i\in 1}C_iv_i\int_0^1t_i(s)\,ds=\sum_{j\in 2}C_jv_j\int_0^1t_j(s)\,ds,\qquad s=\sin^2\theta
```

The Green's function obeys this for its own phonons. The spectra of the ray tracing describe the same crystals with one speed for each mode in all directions, so both sides differ by a few percent. [`interfacephonons.interface_crossing`](src/interfacephonons/interface_crossing.py) sets them to their geometric mean. A phonon that passes without diffraction keeps its wave vector in the plane, which for two simple crystals is Snell's law. The others leave in a random mode and direction, with probabilities that keep the balance.

```python
import numpy as np

from interfacephonons.composite_ray_tracing import Inclusions, Layers, composite_transport
from interfacephonons.interface_crossing import Crossing
from interfacephonons.phonon_spectrum import load_phono3py

folder = "examples/Ex21-Composites/Datafiles/"
silicon, germanium = (load_phono3py(f"{folder}{name}-tersoff-kappa.hdf5", 300, cell=a/2*(np.ones((3, 3)) - np.eye(3)))
                      for name, a in (("si", 5.432), ("ge", 5.6567)))
contact = Crossing.from_table(silicon, germanium, folder + "angles.ge-001.csv.gz")

layers = composite_transport(Layers(5e-9, 5e-9), contact, num_phonons=10000, rng=1)              # 10 nm period
spheres = composite_transport(Inclusions.cubic(30e-9, 5e-9), contact, num_phonons=10000, rng=1)  # germanium in silicon
for run in (layers, spheres):
    print(f"{run.kappa:.1f} +- {run.kappa_se:.1f} W/(m K)")
```

`Crossing.diffuse` takes the diffuse mismatch model instead of a table, `Crossing.constant` one probability, and `composite_acf` gives the HCACF.

**Every phonon.** Two phonons with the same frequency, band and angle can have quite different transmissions, by their wave vector. A phonon that passes one interface easily also passes the next one, so in thin layers the mean transmission is not enough. [`interfacephonons.wave_crossing`](src/interfacephonons/wave_crossing.py) keeps every phonon of both crystals with its wave vector and group velocity and draws the next one from the S matrix, as for [rows of pores](#rows-that-scatter-waves). This works for flat layers. The table for other shapes keeps a part of it: five values of the transmission for each frequency, band and angle, and a phonon keeps its fifth until it is scattered or passes.

![Si/Ge superlattices, germanium spheres and wires in silicon, temperature and autocorrelation](figs/composites.png)

*Si/Ge at 300 K, transmission of the flat [001] interface, everything from the Tersoff potential. (a) Conductivity across layers of equal thickness. (b) Silicon with germanium spheres or wires, heat across the wires, and the superlattices of (a), all with the table of angles. (c) Temperature through one period in a gradient, over its drop in the period. The small waves are noise. (d) HCACF across the layers over its first value. Nothing is fitted.*

| Period | S matrix, W/(m K) | Table of angles | Its mean only | Diffuse mismatch | Resistances in series |
| --- | --- | --- | --- | --- | --- |
| 5 nm | 4.42 ± 0.06 | 3.68 ± 0.07 | 2.52 ± 0.04 | 1.76 ± 0.01 | 1.12 |
| 10 nm | 8.07 ± 0.10 | 6.56 ± 0.12 | 4.65 ± 0.09 | 3.31 ± 0.03 | 2.23 |
| 20 nm | 13.3 ± 0.2 | 11.1 ± 0.1 | 8.68 ± 0.15 | 6.18 ± 0.05 | 4.37 |
| 50 nm | 24.6 ± 0.2 | 21.2 ± 0.3 | 17.4 ± 0.2 | 13.0 ± 0.1 | 10.3 |
| 100 nm | 34.6 ± 0.4 | 30.9 ± 0.4 | 27.1 ± 0.5 | 21.6 ± 0.3 | 18.9 |
| 200 nm | 48.2 ± 0.5 | 42.1 ± 0.6 | 40.4 ± 0.5 | 33.2 ± 0.3 | 32.5 |
| 500 nm | 67.3 ± 0.9 | 60.3 ± 0.7 | 61.1 ± 0.6 | 53.4 ± 0.5 | 57.1 |
| 1000 nm | 81.2 ± 0.8 | 75.8 ± 1.2 | 75.5 ± 0.7 | 67.4 ± 0.6 | 76.3 |
| 2000 nm | 94.0 ± 0.8 | 86.5 ± 1.0 | 86.7 ± 0.8 | 80.7 ± 0.5 | 91.7 |

- **Interfaces in thin layers do not add like resistances.** With the conductivity of both crystals and twice the resistance of the interface ($`R`$ = 2.20 m² K/GW) in each period one gets 2.2 W/(m K) at 10 nm. The phonons give 3.6 times as much: those that pass one interface pass many. From a period of 1 µm on both agree within 6 %.
- **The mean transmission is not enough.** At a period of 10 nm it gives 42 % too little, the table with five values 19 %, and the diffuse mismatch model, which other Monte Carlo work on Si/Ge used [[32](#references)], 59 %, although its interface alone resists less ($`R`$ = 1.67).
- **Spheres and wires hold back less heat than layers.** 20 % germanium in particles of 10 nm brings silicon from 275 to 38 W/(m K), and at 100 nm to 118. The interface area per volume, proposed in [[31](#references)] as the measure for composites, orders the results: spheres with 5 to 40 % and wires follow one curve within about 25 %. Superlattices with the same area conduct 2 to 4 times less, because all heat has to cross their interfaces.
- **Order matters little.** Eight spheres of 10 nm at random places in a box give 34.6 to 35.6 W/(m K) in three samples, a cubic lattice 37.9 ± 0.4. At 100 nm there is no difference.
- **The dip of the HCACF is not there.** Phonons that are reflected bring it down fast, but those that pass keep it positive. At a period of 10 nm it falls to 0.09 of its first value at 2 ps and rises again to 0.16. With the diffuse mismatch model it reaches −0.003 ± 0.001 at 10 nm and −0.028 ± 0.001 at 100 nm, where [rows of pores](#anticorrelated-heat-current) give much deeper dips.

**What it was checked against.** Equal crystals with a transmission of 1 give the bulk. Mirror-like planes agree with the exact result, 0.0762 of the bulk for a reflection of 90 % at Kn = 1. Thick layers give resistances in series, and spheres and wires much larger than the mean free path Rayleigh's result for a cubic lattice. In the superlattices a separate script with the full S matrix agrees within its errors of 2 to 4 %. Long paths, which need no temperature field, agree with single flights, also for spheres on a lattice and at random places.

**What the model leaves out**

- *Interference between interfaces.* Phonons are particles between them. In perfect superlattices with periods of a few nanometers they are waves of the whole superlattice, and the results there are only those of incoherent phonons.
- *Real interfaces and crystals.* The interface is flat and the crystals perfect. In a calculation with the same potential, planar superlattices conducted 3 to 4 times as much relative to silicon as measured ones, which the authors put down to roughness and defects [[33](#references)]. [Mixed interfaces](#mixed-and-rough-interfaces) are not in the table.
- *The potential.* Tersoff gives 275 W/(m K) for silicon and 73 for germanium in the relaxation time approximation at 300 K. Measured are about 148 and 60. Its transmission at Si/Ge is [too high as well](#mixed-and-rough-interfaces). The numbers are not a prediction for experiments.
- *Curved interfaces.* On spheres and wires the transmission is that of the flat [001] interface, at the angle to the local normal, and all crystal directions are the same.
- *The mesh of the wave vectors.* The phonons on both sides of the interface give 249 and 79 W/(m K) for bulk silicon and germanium across the layers, and phono3py 275 and 73.
- *Directions.* The S matrix is computed for one side of a layer and mirrored for the other one. This needs crystals with a mirror plane parallel to the interface, up to a shift: [001] and [110], not [111]. It also takes a wave and the one with the opposite wave vector in the plane as equal, which needs a twofold axis along the normal.

[Example 21](examples/Ex21-Composites) computes everything.

### Changes from the published model

The papers [[2](#references), [3](#references)] use uniform emission and paths that end. The default of the toolkit differs in three points:

- **Cosine law.** In equilibrium as many phonons must leave a surface in each direction as arrive from it, and the flux that arrives follows the cosine law. Uniform emission breaks this balance.
- **Energy emitted again.** Scattering inside the crystal conserves energy. Without it even walls that let nothing through conduct 0.57 of the bulk value at Kn = 0.3.
- **Second collision.** Only for the palisades, see [Pore scattering models](#pore-scattering-models). The resolved pores have all collisions, also in the papers.

![What each change does to the aligned pores, and silicon](figs/re_emission.png)

*(a) Conductivity across the aligned diffuse pores of [[3](#references)], Fig. 7, over that of the published model. (b) Their HCACF at Kn = 1. (c) Silicon at 300 K with its phonon spectrum between these pores, with all lengths scaled together, for the published model and the default.*

| $`\kappa_x/\kappa_\mathrm{bulk}`$ | Kn | Published | Cosine law only | Emitted again only | Both (default) | Change |
| --- | --- | --- | --- | --- | --- | --- |
| Aligned pores | 0.1 | 0.870 ± 0.004 | 0.866 ± 0.004 | 0.507 ± 0.007 | 0.454 ± 0.009 | −48 % |
|  | 0.32 | 0.581 ± 0.004 | 0.575 ± 0.004 | 0.292 ± 0.005 | 0.243 ± 0.003 | −58 % |
|  | 1 | 0.222 ± 0.002 | 0.206 ± 0.002 | 0.125 ± 0.002 | 0.102 ± 0.002 | −54 % |
|  | 10 | 0.0220 ± 0.0005 | 0.0155 ± 0.0003 | 0.0197 ± 0.0005 | 0.0140 ± 0.0002 | −37 % |
|  | 100 | 0.0043 ± 0.0002 | 0.0017 ± 0.0001 | 0.0043 ± 0.0002 | 0.0017 ± 0.0001 | −62 % |
| Staggered pores | 0.1 | 0.866 ± 0.004 | 0.864 ± 0.004 | 0.775 ± 0.008 | 0.779 ± 0.004 | −10 % |
|  | 1 | 0.371 ± 0.003 | 0.360 ± 0.003 | 0.358 ± 0.005 | 0.338 ± 0.003 | −9 % |
|  | 10 | 0.0961 ± 0.0015 | 0.0744 ± 0.0011 | 0.0943 ± 0.0017 | 0.0736 ± 0.0010 | −23 % |
|  | 100 | 0.0240 ± 0.0005 | 0.0117 ± 0.0003 | 0.0247 ± 0.0006 | 0.0116 ± 0.0003 | −52 % |
| Diffuse walls, α = 0.85 | 0.1 | 0.868 ± 0.004 | 0.878 ± 0.004 | 0.590 ± 0.009 | 0.581 ± 0.013 | −33 % |
|  | 1 | 0.234 ± 0.002 | 0.241 ± 0.002 | 0.110 ± 0.001 | 0.116 ± 0.001 | −50 % |
|  | 10 | 0.0106 ± 0.0001 | 0.0154 ± 0.0001 | 0.0081 ± 0.0001 | 0.0130 ± 0.0001 | +22 % |

For the palisades there is a third change, the second collision:

| $`\kappa_x/\kappa_\mathrm{bulk}`$ | Kn | Published | Cosine law only | Emitted again only | Second collision only | All (default) | Change |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Diffuse palisade, α = 0.85 | 0.1 | 0.872 ± 0.004 | 0.881 ± 0.004 | 0.685 ± 0.007 | 0.877 ± 0.004 | 0.470 ± 0.013 | −46 % |
|  | 1 | 0.249 ± 0.002 | 0.231 ± 0.002 | 0.161 ± 0.002 | 0.231 ± 0.002 | 0.081 ± 0.002 | −68 % |
|  | 10 | 0.0141 ± 0.0001 | 0.0121 ± 0.0001 | 0.0126 ± 0.0001 | 0.0122 ± 0.0001 | 0.0087 ± 0.0001 | −38 % |
| Diffuse palisade, α = 1 | 1 | 0.204 ± 0.001 | 0.186 ± 0.001 | 0.115 ± 0.001 | 0.159 ± 0.001 | 0 | −100 % |
| Specular palisade, α = 0.85 | 0.1 | 0.889 ± 0.004 | | 0.737 ± 0.007 | 0.879 ± 0.004 | 0.574 ± 0.011 | −35 % |
|  | 1 | 0.266 ± 0.002 | | 0.189 ± 0.002 | 0.254 ± 0.002 | 0.126 ± 0.002 | −53 % |
|  | 10 | 0.0155 ± 0.0001 | | 0.0137 ± 0.0001 | 0.0174 ± 0.0001 | 0.0152 ± 0.0001 | −2 % |
| Specular palisade, α = 1 | 1 | 0.212 ± 0.001 | | 0.116 ± 0.001 | 0.156 ± 0.001 | 0 | −100 % |

For silicon at 300 K, in W/(m K) per volume of solid (bulk: 124):

| Pores | Spacing | Published | Cosine law only | Both (default) | Change |
| --- | --- | --- | --- | --- | --- |
| Aligned pores | 54 nm | 13.5 ± 0.1 | 12.6 ± 0.1 | 6.5 ± 0.1 | −52 % |
|  | 200 nm | 32.5 ± 0.1 | 31.6 ± 0.1 | 16.0 ± 0.2 | −51 % |
|  | 1000 nm | 61.1 ± 0.2 | 60.4 ± 0.1 | 35.2 ± 0.5 | −42 % |
| Staggered pores | 54 nm | 23.3 ± 0.1 | 21.4 ± 0.1 | 20.7 ± 0.1 | −11 % |
|  | 200 nm | 42.4 ± 0.2 | 40.6 ± 0.1 | 38.2 ± 0.1 | −10 % |
|  | 1000 nm | 69.3 ± 0.2 | 68.0 ± 0.2 | 62.5 ± 0.2 | −10 % |

Depth of the dip, over the HCACF of the bulk at time 0:

| Scatterers | Kn | Published | Cosine law only | Emitted again only | All (default) |
| --- | --- | --- | --- | --- | --- |
| Aligned pores | 0.1 | none | none | none | −0.023 ± 0.004 |
|  | 0.32 | none | −0.012 ± 0.003 | −0.079 ± 0.003 | −0.096 ± 0.003 |
|  | 1 | −0.085 ± 0.005 | −0.108 ± 0.005 | −0.165 ± 0.003 | −0.226 ± 0.003 |
|  | 10 | −0.183 ± 0.004 | −0.336 ± 0.005 | −0.197 ± 0.003 | −0.358 ± 0.004 |
|  | 100 | −0.170 ± 0.002 | −0.370 ± 0.004 | −0.173 ± 0.004 | −0.366 ± 0.004 |
| Diffuse palisade, α = 0.85 | 1 | −0.053 ± 0.004 | −0.084 ± 0.005 | −0.104 ± 0.002 | −0.232 ± 0.003 |
|  | 10 | −0.087 ± 0.002 | −0.184 ± 0.003 | −0.106 ± 0.002 | −0.405 ± 0.004 |
| Diffuse walls, α = 0.85 | 1 | −0.046 ± 0.004 | −0.116 ± 0.006 | −0.136 ± 0.002 | −0.210 ± 0.003 |
|  | 10 | −0.105 ± 0.002 | −0.335 ± 0.005 | −0.119 ± 0.002 | −0.353 ± 0.004 |
| Specular walls, α = 0.85 | 1 | −0.127 ± 0.007 | −0.132 ± 0.007 | −0.215 ± 0.003 | −0.222 ± 0.003 |
|  | 10 | −0.354 ± 0.009 | −0.362 ± 0.009 | −0.372 ± 0.006 | −0.375 ± 0.006 |

- Emitting the energy again matters most where a dense row of pores lies across the heat flow and Kn is about 1 or less. The cosine law matters most at large Kn.
- For silicon the conductivity across aligned pores 54 nm apart drops by half. The exchange of energy between modes plays a small part in this: a plain sum of gray conductivities from the same table is 1 to 4 % lower.
- The second collision matters where the pores of a row nearly touch, and most together with energy that is emitted again: rows that let through less then hold up the heat for longer. At α = 0.5 it changes nothing up to Kn of about 1. At Kn = 10 it raises the conductivity, by 34 % for specular and 28 % for diffuse cylinders, because a single collision leaves too few phonons that move along x.
- The anticorrelation gets stronger, not weaker. The aligned pores show a dip at every Kn from 0.1 to 100, and the staggered ones still show none.
- Along walls and resolved pores only the cosine law makes a difference. Along the pores of the palisades (y) the second collision does too, if they are diffuse.
- `Ex2`, `Ex3` and `interfacephonons.ray_tracing`, which step one phonon along a time grid, still follow paths that end. `interfacephonons.ray_tracing` has the other two changes.

[Example 12](examples/Ex12-Re-emission) computes all numbers.

## Films, wires and spheres

For simple shapes the conductivity needs no simulation. `interfacephonons.confined_conductivity` has it in closed form, for phonons with the bulk mean free path $`\Lambda`$, as the suppression $`S=\kappa/\kappa_\mathrm{bulk}`$. The starting point is the manuscript [[15](#references)].

| Function | Shape and heat flow | $`S`$ for short $`\Lambda`$ | $`S`$ for long $`\Lambda`$ | Accuracy |
| --- | --- | --- | --- | --- |
| `film_in_plane` | Film of thickness $`w`$, along | $`1-\frac{3}{8}\frac{\Lambda}{w}`$ | $`\frac{3w}{4\Lambda}\left(\ln\frac{\Lambda}{w}+0.42\right)`$ | exact |
| `wire_circular` | Wire of diameter $`D`$, along | $`1-\frac{3}{4}\frac{\Lambda}{D}`$ | $`\frac{D}{\Lambda}`$ | exact |
| `wire_rectangular` | Wire of $`w\times h`$, along | $`1-\frac{3}{8}\left(\frac{\Lambda}{w}+\frac{\Lambda}{h}\right)`$ | $`\frac{L}{\Lambda}`$, $`L`$ from `casimir_length` | exact, integrated numerically |
| `film_cross_plane` | Film between two contacts, through | $`1-1.42\frac{\Lambda}{w}`$ | $`\frac{3w}{4\Lambda}`$ | 0.3 % |
| `stack_cross_plane` | Planes a distance $`d`$ apart that reflect the fraction $`R`$, through | $`1-\frac{4}{3}\frac{R}{1-R}\frac{\Lambda}{d}`$ | $`\frac{3d}{4\Lambda}\frac{1-R}{R}`$ | 5 % |
| `sphere` | Grain of diameter $`D`$, free flights only | $`1-\frac{3}{2}\frac{\Lambda}{D}`$ | $`\frac{3D}{8\Lambda}`$ | exact |

"Exact" means exact for the model: a gray, isotropic phonon gas in the relaxation time approximation, with diffuse surfaces that emit by the cosine law. The limits of `film_cross_plane` are for contacts that let all phonons through.

```python
from interfacephonons.confined_conductivity import film_cross_plane, film_in_plane, wire_circular, wire_rectangular

mfp = 100.0  # nm, and so are the sizes
print(film_in_plane(mfp, 50), film_cross_plane(mfp, 50))                  # 0.52, 0.26
print(wire_circular(mfp, 50), wire_rectangular(mfp, 50, 50))              # 0.32, 0.34
print(film_in_plane(mfp, 50, specularity=0.5), film_cross_plane(mfp, 50, transmission=0.5))  # 0.71, 0.11
```

![Closed forms against the ray tracing, and silicon films and wires](figs/confined.png)

*(a) The closed forms, and the ray tracing for a film with closed diffuse walls. (b) Mirror planes: the closed form and the exact result of the ray tracing model, which differ, see below. (c) Silicon from a first-principles spectrum, and measured films. Nothing is fitted.*

### Heat flow along the surfaces

A phonon at a distance $`\ell`$ from the surface, along its path, flies $`\Lambda(1-e^{-\ell/\Lambda})`$ on average before it scatters inside or at the surface. A diffuse surface parallel to the heat flow sends it on with zero mean velocity along the flow. So nothing that happens later counts, and the conductivity is an average over random points and directions, with $`\theta`$ measured from the heat flow:

```math
S = 3\left\langle\cos^2\theta\left(1-e^{-\ell/\Lambda}\right)\right\rangle
```

**Film.** With $`K=\Lambda/w`$ and the exponential integrals $`E_n`$ this is the Fuchs-Sondheimer result:

```math
S = 1-\frac{3K}{8}+\frac{3K}{2}\left[E_3\left(\tfrac{1}{K}\right)-E_5\left(\tfrac{1}{K}\right)\right]
```

**Round wire.** The average is usually left as an integral (Dingle's; [[16](#references)], Eq. 6). It can be done. With $`x=D/(2\Lambda)`$ and the modified Bessel functions $`I_n(x)`$ and $`K_n(x)`$:

```math
S = 1+2x-\frac{16x^3}{15}+\frac{4x^2}{15}\left(4x^2-9\right)I_0K_0+\frac{2}{15}\left(8x^4-14x^2-3\right)I_1K_1+\frac{4x}{15}\left(2x^2-3\right)\left(I_0K_1-I_1K_0\right)
```

**Rectangular wire.** A phonon that has flown $`s`$ mean free paths in the direction $`(o_x,o_y,o_z)`$ is still inside with the probability $`(1-as)_+`$ in x and, independently, $`(1-bs)_+`$ in y, where $`a=|o_x|\Lambda/w`$, $`b=|o_y|\Lambda/h`$, and the index + means that a negative value counts as zero:

```math
S = 3\int_0^\infty ds\,e^{-s}\,\langle o_z^2\,(1-as)_+\,(1-bs)_+\rangle
```

The average $`\langle\ldots\rangle`$ runs over all directions. The code integrates over $`s`$ by hand and over the directions numerically. The mean free path that the surfaces alone would allow has a closed form (`casimir_length`):

```math
L = \frac{3}{8wh}\left\{2wh\left[w\,\sinh^{-1}\left(\frac{h}{w}\right)+h\,\sinh^{-1}\left(\frac{w}{h}\right)\right]+\frac{2}{3}\left[w^3+h^3-\left(w^2+h^2\right)^{3/2}\right]\right\}
```

A round wire of diameter $`L`$ then replaces the rectangular one in closed form, with an error below 1.1 % for a square and 2.4 % up to $`h=2w`$. Matthiessen's rule, $`1/(1+\Lambda/L)`$, is off by up to 5 % for a round or square wire.

**Mirror reflections.** If a surface reflects like a mirror with the probability $`p`$ (`specularity`), $`n-1`$ reflections make a film or a round wire $`n`$ times as thick:

```math
S_p(\Lambda) = (1-p)^2\sum_{n=1}^{\infty}n\,p^{n-1}\,S_0\left(\frac{\Lambda}{n}\right)
```

**Short mean free paths.** For any shape, only the surface counts. With the volume $`V`$ and the component $`n_z`$ of the surface normal along the heat flow,

```math
S\to 1-\frac{3\Lambda}{16V}\oint dA\left(1+n_z^2\right)
```

**Autocorrelation.** Surfaces along the heat flow shorten the HCACF but never make it negative. For a film (`film_in_plane_acf`), with $`u=(\tau/\bar\theta)\,\Lambda/w`$ and $`m=\min(1,1/u)`$:

```math
\frac{A(\tau)}{A(0)} = \frac{3}{2}\,e^{-\tau/\bar\theta}\left[m-\frac{m^3}{3}-u\left(\frac{m^2}{2}-\frac{m^4}{4}\right)\right]
```

### Heat flow through the surfaces

Here free flights are not enough. A phonon that scatters inside the film passes on its energy, which starts again from the same place in a random direction. Close to a surface, part of it goes straight back. The formula with free flights only, $`1-\frac{3}{4}K+3K\,E_5(1/K)`$ ([[15](#references)], Eq. 26, and [[17](#references)], Eq. 29), is therefore up to 12 % too high for a film between two contacts.

**Film between contacts.** The contacts have a fixed temperature, and let the fraction $`T`$ of the phonons pass (`transmission`). The film and the contacts are resistances in series:

```math
\frac{1}{S} = 1+\frac{4}{3}K\left(\frac{2}{T}-1\right)+\frac{cK}{1+3cK},
\qquad
c = 2\times0.71045-\frac{4}{3} = 0.0876
```

The common formula $`1/(1+\frac{4}{3}K)`$ is this one for $`T=1`$ without the last term, and up to 3.4 % too high. The last term gives $`1/S`$ its exact slope at small $`K`$ (Milne's problem) and its exact value, $`\frac{4}{3}K+\frac{4}{3}`$, at large $`K`$. A film with closed surfaces conducts nothing: $`S=0`$ for $`T=0`$.

**Planes in a crystal**, a distance $`d`$ apart, that reflect the fraction $`R`$:

```math
S = \left(1+\frac{4}{3}\frac{\Lambda}{d}\frac{R}{1-R}\right)^{-1}
```

**Comparison with the ray tracing.** The default [ray tracing](#ray-tracing) agrees with these closed forms. In the published model a phonon that scatters inside the crystal is gone, and the energy that it passes on is taken as uncorrelated. Along the surfaces this makes no difference, but across them too much heat passes:

| Mirror planes | $`\Lambda/d`$ | Published ray tracing | Default ray tracing | Closed form |
| --- | --- | --- | --- | --- |
| $`R=0.5`$ | 1 | 0.461 | 0.415 ± 0.003 | 0.429 |
| $`R=0.9`$ | 0.3 | 0.608 | 0.217 ± 0.002 | 0.217 |
| $`R=0.9`$ | 1 | 0.202 | 0.078 ± 0.001 | 0.077 |
| $`R=0.9`$ | 3 | 0.048 | 0.027 ± 0.0002 | 0.027 |
| $`R=1`$ | 0.3 | 0.566 | 0 | 0 |

The published model agrees when the mean free path is much longer than the distance. Walls that let nothing through must have $`\kappa_x=0`$.

### Conductivity of a real crystal

Along the surfaces each mode is a gray gas of its own, and $`\kappa=\sum_i\kappa_i\,S(\Lambda_i)`$:

```python
import numpy as np
from interfacephonons.confined_conductivity import film_in_plane, wire_circular
from interfacephonons.phonon_spectrum import load_silicon

silicon = load_silicon(300)  # or load_phono3py(...)
for shape in film_in_plane, wire_circular:
    print(shape.__name__, np.sum(silicon.kappa*shape(silicon.mean_free_path, 100e-9)))  # 52.3 and 37.4 W/(m K)
```

[Example 11](examples/Ex11-Confined-Conductivity) prints silicon at 300 K for sizes from 10 nm to 10 µm. The spectrum is from first principles (phono3py) and gives 124 W/(m K) for the bulk. For films, along the film and relative to the bulk:

| Thickness | Closed form | Measured |
| --- | --- | --- |
| 1518 nm | 0.77 | 0.74 [[19](#references)] |
| 15 nm | 0.19 | 0.13 [[19](#references)] |
| 9 nm | 0.14 | 0.06 ± 0.01 [[18](#references)] |

The closed form is close for thick films and too high for the thinnest ones, by a factor of 2.3 at 9 nm. The surfaces are already fully diffuse here, so less mirror-like reflection cannot explain this. The model keeps the bulk spectrum and lifetimes, takes the crystal as isotropic, and does not include an oxide layer; which of these matters most was not tested.

For one characteristic mean free path instead of a spectrum, and for porous films, see the reduced-order model [[16](#references)] in [Universal-Effective-Medium-Theory](https://github.com/ariahosseini/Universal-Effective-Medium-Theory).

## Phonon wavepackets

A wavepacket is a group of plane waves of one phonon branch that is localized in space. Sent at an interface in an MD simulation, it shows directly how much energy is transmitted and reflected at one wave vector.

### Modes from the hessian

The input is the mass-weighted hessian of a small supercell, $`H=\partial F/\partial x/m`$ in 1/s². Example 1 has the LAMMPS scripts that compute it. The dynamical matrix is a sum over the unit cells $`l`$ at the lattice points $`\mathbf{r}_l`$:

```math
D(\mathbf{q}) = \sum_l H_{l0}\,e^{-i\mathbf{q}\cdot\mathbf{r}_l},
\qquad
-D(\mathbf{q})\,\mathbf{e}_\gamma(\mathbf{q}) = \omega_\gamma^2(\mathbf{q})\,\mathbf{e}_\gamma(\mathbf{q})
```

`phonon_bands` returns the modes along a path with one index $`\gamma`$ for each band: 0 and 1 are transverse acoustic, 2 is longitudinal acoustic, and the optical bands follow. `acoustic_phonon` returns the first three. `vibrational_density_state` returns the density of states in modes per rad/s, with a Gaussian of width $`\varepsilon`$ (`eps_o`) for each of the $`3N`$ modes:

```math
g(\omega) = \sum_{i=1}^{3N}\frac{1}{\varepsilon\sqrt{\pi}}\,e^{-(\omega-\omega_i)^2/\varepsilon^2}
```

### Bands that cross

`eigh` returns the modes at each wave vector in order of frequency. Where two bands cross, the same position in that order is a different band on each side, with another polarization and another group velocity. A packet built from it splits. `phonon_bands` follows the eigenvectors instead, so nothing has to be reordered by hand:

- **Overlap.** Band $`\gamma`$ at $`q`$ continues in the mode $`\gamma'`$ at $`q+\delta q`$ with the largest $`|\mathbf{e}_{\gamma}^{\dagger}(q)\,\mathbf{e}_{\gamma'}(q+\delta q)|^2`$. The step $`\delta q`$ is halved until this is clear, so the result does not depend on the sampling of the path.
- **Crossing or gap.** Eigenvalues and eigenvectors of $`D`$ can be chosen analytic along a line in $`\mathbf{q}`$, also through a degeneracy [[10](#references)]. At a true crossing each band keeps its eigenvector and goes straight on. Where a gap stays open (an avoided crossing), each band stays on its side of the gap and the eigenvectors change into each other.
- **Degenerate bands.** Bands that coincide on the whole path, such as the transverse ones along [001], are separated by their polarization.
- **Phase.** The phase of $`\mathbf{e}_\gamma(q)`$ is continuous in $`q`$, which the sum over $`q`$ in a packet needs.
- **Tolerance.** Bands closer in $`\omega^2`$ than `tolerance`, by default $`10^{-6}`$ of the largest $`\omega^2`$, count as degenerate. It has to be larger than the noise of the hessian, which opens tiny gaps at true crossings.

![Silicon bands sorted by frequency and followed through crossings](figs/band_crossing.png)

*Silicon in the cubic cell of 8 atoms (Tersoff potential). The larger cell folds the bands, so the longitudinal acoustic band crosses a transverse one at q = 4.51 nm⁻¹, with group velocities of 7.22 and −3.65 nm/ps. (a) The third mode in order of frequency changes band there. (b) The longitudinal band from `phonon_bands`. (c) Kinetic energy of packets at the crossing (σ = 0.05 nm⁻¹) from the harmonic solution. The one from (a) splits, and 55 % of its energy is at z < 0 after 10 ps. The one from (b) stays whole.*

```python
import numpy as np
from interfacephonons.dynam import phonon_bands

data = "examples/Ex1-Phonon-Wavepacket/Datafiles/"
frequency, vectors, points = phonon_bands(
    data + "Si-hessian-mass-weighted-hessian.d", data + "data.Si-unwrapped", num_atoms=54, num_atoms_unit_cell=2,
    central_unit_cell=14, lattice_parameter=5.432, BZ_path=[1, 1, 0], skip_lines=9, num_qpoints=401)
q = np.linalg.norm(points, axis=0)                          # 1/angstrom
velocity = np.gradient(frequency, q, axis=1) * 1e-10        # Group velocity of each band, m/s
```

### Gaussian wavepacket

The displacement of atom $`j`$ in cell $`l`$ along the direction $`\mu`$ is

```math
u_{lj\mu\gamma}(t) = \mathrm{Re}\sum_q \frac{A_o}{\sigma\sqrt{2\pi}}\,\exp\left[-\left(\frac{q-q_o}{\sigma\sqrt{2}}\right)^2\right]\epsilon_{j\mu}(q)\,e^{i\left(\mathbf{q}\cdot\mathbf{r}_l-\omega_\gamma(q)t\right)}
```

with the central wave vector $`q_o`$, the width $`\sigma`$ in reciprocal space and the amplitude $`A_o`$. The initial velocities are the time derivative, $`v_{lj\mu\gamma}=du_{lj\mu\gamma}/dt`$. This is Eq. 2 of [[1](#references)] with two signs changed: the Gaussian decays away from $`q_o`$, and the packet travels towards $`+q`$.

- With `box_length`, the sum runs over the wave vectors that fit the periodic box, $`q=2\pi n/L_\mathrm{box}`$.
- The crystal is at 0 K at the start. The amplitude is chosen so that the packet raises its temperature by about 5 K. One quantum $`\hbar\omega`$ would be lost in numerical noise near the zone center and would heat the crystal by hundreds of kelvin near the zone edge [[1](#references)].
- All atoms of the unit cell must have the same mass.

![Dispersion of Si and a wavepacket at two times](figs/silicon_packet.png)

*(a) Acoustic branches of Si along [001] from the hessian of Example 1 (Tersoff potential). The gray band marks the packet. (b) A longitudinal packet with q = 0.925 nm⁻¹ and σ = 0.05 nm⁻¹ from the equation above. Its center moves 78.0 nm in 10 ps, which is the group velocity of 7.80 nm/ps from panel (a).*

### A wavepacket at a Si/Ge interface

Example 1 relaxes a Si/Ge structure, starts the packet in the silicon half and lets LAMMPS propagate it:

![Kinetic energy of the layers against time](figs/kinetic_energy.png)

*Kinetic energy of the atoms in layers along z, from `run.sh 2` (6,400 atoms, 40 ps). The packet reaches the interface at 111 nm after about 7 ps. Most of it continues into Ge, more slowly. A weak reflected part returns through Si.*

Between 12 and 18 ps, 92 to 93 % of the kinetic energy is in the Ge half. Two limits apply. The box is periodic, so the reflected part enters the Ge half from the far side after about 20 ps, and the transmitted part has to be read before that. And the silicon is strained to fit germanium, while the hessian is that of unstrained silicon.

### Transmission spectra

The share of the kinetic energy that has passed the interface is the transmission, once both packets have left it. During the collision it is not, because energy moves between kinetic and potential. This gives one number for each run, averaged over the width of the packet.

A packet that is short in space holds a whole spectrum, and the modes tell its parts apart. With the mass-weighted displacements $`\mathbf{w}_l=\sqrt{m}\,\mathbf{u}_l`$ of the layers $`l`$ on one side of the interface, the amplitude and the energy of band $`\gamma`$ at the wave vector $`q`$ are

```math
A_\gamma(q) = \frac{1}{2}\,\mathbf{e}_\gamma^\dagger(q)\sum_l\left(\mathbf{w}_l+\frac{i}{\omega_\gamma(q)}\,\dot{\mathbf{w}}_l\right)e^{-iqz_l},
\qquad
E_\gamma(q) \propto 2\,\omega_\gamma^2(q)\,|A_\gamma(q)|^2
```

The sign of the group velocity separates incoming, reflected and transmitted waves. The transmission is the ratio of the energies per frequency, $`E_\gamma(q)/|d\omega_\gamma/dq|`$, of the transmitted waves after the collision and the incoming ones before it. In [`interfacephonons.transmission`](src/interfacephonons/transmission.py):

- `layer_bands` finds the bands of the crystal on each side from one hessian of the interface, `layer_packet` builds the packet, and `mode_energy` and `energy_spectrum` take it apart again, by band.
- `green_transmission` is the reference without MD: the exact harmonic transmission of each mode through a flat interface, from its Green's function ([NEGF](#greens-function-method-negf)) [[11](#references)].
- Transmission and reflection must add up to 1. Waves that are too slow to leave the interface within the run show up there first.
- The amplitude has to be small. In a test with a largest displacement of 0.02 Å, anharmonic forces moved energy between frequencies and the spectrum was wrong, although the total transmission was right. Example 7 uses 0.0002 Å. The structure then has to be relaxed to the same precision.

![Transmission of the Si/Ge interface from packets and from the Green's function](figs/Transmission_si_ge.png)

*From [Example 7](examples/Ex7-Transmission): relaxed Si/Ge interface, Tersoff potential, waves along [001]. Each set of symbols comes from one packet, the lines from the Green's function. They agree within 0.005. At the same frequency, both directions give the same transmission (b): exactly for longitudinal waves and for the sum of the two transverse bands, within 0.02 for the single transverse band shown. Transverse waves pass up to 4.8 THz and longitudinal ones up to 9.8 THz, where germanium has no more modes of that kind.*

The waves here meet the interface at a right angle, and both crystals have the same cell. The [thermal resistance](#thermal-resistance-of-an-interface) below takes any wave vector and crystals with different lattice constants.

### Green's function method (NEGF)

The non-equilibrium Green's function method (NEGF) gives the transmission without MD. For harmonic crystals it is also called the atomistic Green's function method (AGF), and that is the form used here [[11](#references), [14](#references)].

**The idea.** Cut the system into crystal 1, a region around the interface, and crystal 2. The two crystals have no end, so they cannot be put in a matrix. But all that the region notices of a crystal is how its surface answers when it is pushed. This answer is a small matrix that depends on the frequency, the self energy. It adds a force on the last layer that is partly elastic, like a spring, and partly a loss, because waves run off into the crystal and never come back. What is left is a finite problem that is solved exactly: push the region at the frequency $`\omega`$ from side 1, and count the energy that drains into side 2.

**1. Motion.** With the mass-weighted force constants $`K_{ij}=\Phi_{ij}/\sqrt{m_im_j}`$ and displacements $`\mathbf{w}=\sqrt{m}\,\mathbf{u}`$, a harmonic crystal follows $`(\omega^2-K)\,\mathbf{w}=0`$. The Green's function is, up to a sign, its response to a force of unit strength, $`(\omega^2-K)\,G=1`$. For the interface, $`K`$ also depends on the wave vector $`\mathbf{k}`$ in the plane, which is left out below.

**2. Each crystal becomes a self energy.** $`K_s`$ is the matrix of one layer of the crystal $`s=1,2`$, and $`W_s`$ couples a layer to the next one away from the interface. The layers are thick enough that only neighbors interact. The last layer of a half-infinite crystal has the Green's function $`g_s`$. Adding one more layer to a half-infinite crystal changes nothing, which determines it (it solves Eq. 7 of [[11](#references)]):

```math
g_s=\left[(\omega+i\eta)^2-K_s-W_s\,g_s\,W_s^\dagger\right]^{-1},
\qquad
\Sigma_s=W_s\,g_s\,W_s^\dagger
```

The small $`\eta\gt 0`$ selects the waves that leave. `surface_green` solves this by decimation: each step removes every second layer, so $`n`$ steps cover $`2^n`$ layers.

**3. The region.** With the force constants $`K_\mathrm{D}`$ of the region, its Green's function is (Eqs. 63 and 64 of [[14](#references)])

```math
G=\left[(\omega+i\eta)^2-K_\mathrm{D}-\Sigma_1-\Sigma_2\right]^{-1}
```

**4. Transmission.** The part of the self energy that takes energy away is $`\Gamma_s`$. It is zero at frequencies where the crystal has no waves. The transmission of all modes together is the Caroli formula (Eqs. 57 and 65 of [[14](#references)], Eq. 9 of [[11](#references)]):

```math
\Gamma_s=i\left(\Sigma_s-\Sigma_s^\dagger\right),
\qquad
\mathcal{T}(\omega)=\mathrm{Tr}\left[\Gamma_2\,G\,\Gamma_1\,G^\dagger\right]
```

Read from right to left: $`\Gamma_1`$ lets waves in, $`G`$ carries them across, $`\Gamma_2`$ lets them out. $`\mathcal{T}`$ is a number of modes, not a probability. In a perfect crystal it counts the modes that travel one way, and at an interface it cannot exceed the count of either side. It is the same in both directions.

**5. One mode.** For a single incoming wave, with $`\mathbf{e}`$ in the last layer of crystal 1 and the phase $`\theta`$ from one layer to the next along its way, the crystal pushes the region with a known force. The transmission is the energy that leaves over the energy that arrives:

```math
\mathbf{w}=G\left(W_1e^{-i\theta}-\Sigma_1\right)\mathbf{e},
\qquad
t(\omega)=\frac{\mathbf{w}^\dagger\,\Gamma_2\,\mathbf{w}}{\mathbf{e}^\dagger\,\Gamma_1\,\mathbf{e}}
```

This is what a wavepacket measures. The sum of $`t`$ over all incoming modes is $`\mathcal{T}`$.

**Why "non-equilibrium".** The two crystals are heat baths with the temperatures $`T_1`$ and $`T_2`$ and send in phonons with the Bose-Einstein occupations $`n_1`$ and $`n_2`$. A second function, $`G^\lt`$, tells how strongly the modes of the region are occupied in this steady state (the Keldysh equation, Eq. 119 of [[14](#references)]). Without phonon-phonon scattering, the heat flow follows from it as the Landauer formula (Eq. 5 of [[14](#references)]):

```math
G^\lt=G\left(\Sigma_1^\lt+\Sigma_2^\lt\right)G^\dagger,
\qquad
\Sigma_s^\lt=-i\,n_s\Gamma_s,
\qquad
J=\int_0^\infty\frac{d\omega}{2\pi}\,\hbar\omega\,\mathcal{T}(\omega)\,(n_1-n_2)
```

The temperatures appear only in $`n_1-n_2`$, so the code needs $`\mathcal{T}`$ and never $`G^\lt`$. For a small difference of temperatures, $`J`$ gives the conductance of the [next section](#thermal-resistance-of-an-interface).

**What it leaves out.** Phonons do not scatter with each other: every wave leaves at the frequency at which it came, and the transmission does not depend on temperature. The full NEGF method can include this with one more self energy, which has to be approximated and is expensive. It is not in this toolkit. LAMMPS includes anharmonic forces, but with classical occupations. The interface also has to repeat in the plane, so the cost grows with the size of its cell.

**In the code.** `green_transmission` in [`interfacephonons.transmission`](src/interfacephonons/transmission.py) computes $`t`$ at normal incidence for two crystals with the same cell. In [`interfacephonons.interface_conductance`](src/interfacephonons/interface_conductance.py), `Interface.transmission` computes $`\mathcal{T}`$ and `Interface.mode_transmission` computes $`t`$, for any $`\mathbf{k}`$. They eliminate the region layer by layer instead of inverting it as a whole, which gives the same result.

The whole method for a chain of atoms with equal springs, where the mass doubles at the interface:

```python
import numpy as np
from interfacephonons.interface_conductance import surface_green

spring, masses = 1.0, np.array([1.0, 2.0])
region = np.array([[2, -1], [-1, 2]])*spring/np.sqrt(np.outer(masses, masses))  # The last atom of each side
for omega in (0.2, 0.6, 1.0, 1.3):
    omega2 = (omega*(1 + 1e-6j))**2
    sigma = [(spring/m)**2*surface_green(np.array([[2*spring/m]]), np.array([[-spring/m]]), omega2)[0, 0]
             for m in masses]
    G = np.linalg.inv(omega2*np.eye(2) - region - np.diag(sigma))
    gamma = [-2*s.imag for s in sigma]                      # i (s - s*)
    transmission = gamma[1]*abs(G[1, 0])**2*gamma[0]
    a, b = np.arccos(1 - masses*omega**2/(2*spring))        # Phases from atom to atom, for the exact result
    print(round(transmission, 3), round(np.sin(a)*np.sin(b)/np.sin((a + b)/2)**2, 3))
# 0.97 0.97, 0.961 0.961, 0.928 0.928, 0.785 0.785
```

### Thermal resistance of an interface

A packet is one wave vector, and a thermal conductance needs all of them. [`interfacephonons.interface_conductance`](src/interfacephonons/interface_conductance.py) computes the transmission of all modes together, $`\mathcal{T}(\omega,\mathbf{k})`$, from the [Green's function](#greens-function-method-negf) of the interface, for any wave vector $`\mathbf{k}`$ in the plane. The Landauer formula adds them up:

```math
h(T)=\frac{1}{2\pi A}\int_0^\infty\hbar\omega\,\frac{\partial n}{\partial T}\,\big\langle\mathcal{T}(\omega,\mathbf{k})\big\rangle_{\mathbf{k}}\,d\omega
```

$`A`$ is the area of the cell of the interface, $`n`$ the Bose-Einstein occupation and $`\langle\ldots\rangle_{\mathbf{k}}`$ the mean over the zone of this cell. The formula is the same from both sides, because $`\mathcal{T}`$ is.

**Which temperatures.** $`h`$ belongs to the temperatures of the phonons that travel towards the interface. A perfect crystal then has a finite conductance too, $`h_1`$ and $`h_2`$. Between the equilibrium temperatures right beside the interface, half of that resistance belongs to each crystal, and the interface alone has

```math
R=\frac{1}{h}-\frac{1}{2h_1}-\frac{1}{2h_2}
```

`landauer_conductance` gives the first and `interface_resistance` the second. They differ by a factor of 1.3 to 1.6 here, so check which one a published value is.

[Example 8](examples/Ex8-Interface-Resistance) does this for Si/Ge and Si/3C-SiC along [001], [110] and [111], with packets in LAMMPS to check the transmission at a right angle, from both sides.

![Transmission of Si/Ge along three directions, from both sides](figs/transmission_directions_ge.png)

*Si/Ge, Tersoff potential, Ge strained to the cell of the relaxed box. Color shows the mode. Lines: Green's function. Symbols: wavepackets in LAMMPS, only at frequencies where the packet has enough energy and is fast enough to leave the interface during the run. The root mean square difference is 0.002.*

![Transmission of Si/SiC along three directions, from both sides](figs/transmission_directions_sic.png)

*Si/3C-SiC, 4 cells of Si on 5 of SiC, annealed. Lines and bands: Green's function, mean and range of three annealed samples. Symbols: packets in the first sample (root mean square difference to its own Green's function 0.003).*

![Transmission of all modes and thermal resistance](figs/interface_resistance.png)

*(a, b) Transmission of all modes per area, and the smaller of the two numbers of modes, which is the most that could pass at the same wave vector and frequency. (c, d) Thermal resistance 1/h, and the interface alone (dotted). For Si/SiC, the bands are the range of three annealed samples with two interfaces each. Diamonds: measured at room temperature, [[12](#references)] and [[13](#references)].*

At 300 K:

| Interface | $`h`$ (MW/m²/K) | $`1/h`$ (m²K/GW) | Interface alone, $`R`$ (m²K/GW) |
| --- | --- | --- | --- |
| Si/Ge [001] | 307 | 3.25 | 2.20 |
| Si/Ge [110] | 346 | 2.89 | 1.83 |
| Si/Ge [111] | 331 | 3.02 | 2.00 |
| Si/3C-SiC [001] | 361 (347 to 378) | 2.77 (2.64 to 2.89) | 2.09 (1.96 to 2.20) |
| Si/3C-SiC [110] | 396 (391 to 408) | 2.52 (2.45 to 2.56) | 1.83 (1.76 to 1.87) |
| Si/3C-SiC [111] | 385 (358 to 403) | 2.61 (2.48 to 2.79) | 1.95 (1.82 to 2.13) |

- **Annealing matters.** Si and SiC differ by 20 % in lattice constant, so the bonds across the interface do not fit. 50 ps at 1800 K and 50 ps of cooling lower the energy of the box of 1400 to 2200 atoms by 26 eV for [001], 30 eV for [110] and 13 eV for [111]. Temperatures of 1200 and 2200 K, or 400 ps, give the same energy within 1.3 eV (checked along [001]). Along [001] and [110] the conductance hardly depends on it. Along [111], the interface with Si-C bonds conducts 86 MW/m²/K without annealing and 358 to 387 with it. Si/Ge fits and needs no annealing.
- **Energy.** With a time step of 1 fs, Si/SiC gains 0.1 eV/ps (1512 atoms, 300 K, no thermostat). With 0.5 fs it does not drift, so all its runs use that. Si/Ge is fine with 1 fs.
- **Against measurements.** An experiment extrapolates the temperatures of the crystals to the interface, so $`R`$ is the one to compare. Si/SiC along [111] comes out at 1.95 m²K/GW, and 1.6 (1.3 to 2.0) was measured [[13](#references)]. Si/Ge comes out at about 2, half of the measured 4.1 (2.9 to 5.6) [[12](#references)]. Mixing and roughness do not explain this, the potential does for the most part: see [below](#mixed-and-rough-interfaces).
- **Limits.** The calculation is harmonic, the crystals are strained to share a cell, and the interfaces are flat, without mixing of the elements or defects. Nothing is fitted.
- **Tersoff.** With this potential, Si/SiC has modes at 40 to 90 THz that are not physical ([Example 6](examples/Ex6-Participation-Ratio)). They lie above the modes of silicon, which end at 16.3 THz, so no heat passes through them here.

### Transmission against angle

Which phonons pass, and at which angles? [`interfacephonons.transmission_angle`](src/interfacephonons/transmission_angle.py) sends every phonon with one frequency at the interface, one after the other, with the S matrix of the [Green's function](#greens-function-method-negf) (`Interface.scattering`). For each it returns the band, the group velocity, the share of the energy that passes, and how much of that keeps its wave vector in the plane. [Example 18](examples/Ex18-Transmission-Angle) does this for Si/Ge along [001] and annealed Si/3C-SiC along [001] and [111], from both sides.

The angle here is that of the group velocity to the normal, which is the direction of the energy. The Landauer formula counts phonons evenly over the wave vectors in the plane, so the number that arrives at an angle already contains the factor $`\cos\theta`$ of the heat flux. `angle_average` returns the mean transmission and this number for each interval of angles, and their products add up to the conductance.

![Transmission against frequency and angle at three interfaces](figs/transmission_angle.png)

*Mean transmission at each frequency and angle, over all directions in the plane. T: the two transverse acoustic bands, L: the longitudinal one, counted from below at each wave vector. Gray: no phonon among those computed. Tersoff potential, one annealed sample for each Si/SiC interface.*

![Transmission over the in-plane wave vectors, Si/Ge](figs/transmission_plane_ge.png)

*Si/Ge [001]: the same at five frequencies, over the wave vectors in the plane. Each square is the Brillouin zone of the interface cell, with x along [110] and y along [1̄10]. Waves of germanium beyond the largest wave vector of silicon at the same frequency are reflected completely (rows 3 and 4).*

![Transmission over the in-plane wave vectors, Si/SiC](figs/transmission_plane_sic.png)

*Si/3C-SiC [001]. Now silicon is the slow crystal, and its waves are the ones that are reflected. Each square is the zone of the crystal that the phonon comes from.*

![Long waves against elasticity, and the heat at each angle](figs/transmission_angle_heat.png)

*(a) Waves of 0.05 THz in a mirror plane (symbols, Green's function) and the elastic limit (lines). The transverse wave moves along the interface. (b) Share of the heat that phonons from silicon with a smaller angle carry through the interface. The dotted line is for an isotropic crystal and a transmission that does not depend on the angle. (c) Share of the arriving heat that passes at each angle, and the part of it that keeps its wave vector in the plane.*

At 300 K, for phonons from silicon:

| Interface | $`h`$ (MW/m²/K) | Heat that passes below 30° | Above 60° | Of the heat that passes, diffracted |
| --- | --- | --- | --- | --- |
| Si/Ge [001] | 307.4 (307.4) | 35 % | 17 % | none |
| Si/3C-SiC [001] | 364.8 (365.4) | 32 % | 12 % | 67 % |
| Si/3C-SiC [111] | 362.4 (362.5) | 29 % | 24 % | 74 % |

In brackets: the same interface in the [previous section](#thermal-resistance-of-an-interface), from the trace formula on another mesh.

- **Total reflection.** From the fast crystal, long waves pass at almost any angle. From the slow one, transmission falls at a critical angle: about 45° for longitudinal waves of germanium and, in the energy direction, 25 to 45° for its transverse ones. Longitudinal waves do not stop there completely, because they still pass as transverse waves. In an anisotropic crystal, waves with quite different wave vectors can carry energy at the same angle, so a mean at one angle can mix waves that pass with waves that do not, as for the transverse waves of silicon at SiC [001].
- **Frequency.** From silicon to germanium the map hardly changes below 4 THz, so long waves describe it. Above 5 THz germanium has no transverse waves left at small angles, and what silicon sends in its transverse bands mostly returns.
- **Diffraction.** Si/Ge fits atom on atom, so every phonon keeps its wave vector in the plane and follows the law of refraction. Si/SiC does not fit. Below 2 THz its phonons are refracted as well, above 5 THz most of them leave in other directions, and that also opens angles beyond the critical one.
- **Heat.** The angles that carry the heat are not special: half of it passes within 42 to 44° of the normal, against 45° for equal transmission at all angles in an isotropic crystal.

**Long waves.** `elastic_transmission` solves the same problem for two elastic crystals of any symmetry, with conversion between longitudinal and transverse waves, which `acoustic_mismatch` leaves out. `elastic_constants` takes the constants from the same force constants. Nothing is fitted, and at 0.05 THz both agree within 0.003 for Si/Ge and 0.005 for Si/SiC. The stress has to be included: Si and Ge are strained to a common cell, by about 3 GPa in the plane, and without it the transmission of long waves is off by 0.005 to 0.01 at most angles, and by 0.03 near a critical one.

```python
import numpy as np
from interfacephonons.transmission_angle import elastic_transmission

one = np.eye(3)
def cubic(c11, c12, c44):  # Pa, axes along the edges of the cube
    return (c12*np.einsum('ij,kl->ijkl', one, one)
            + c44*(np.einsum('ik,jl->ijkl', one, one) + np.einsum('il,jk->ijkl', one, one))
            + (c11 - c12 - 2*c44)*np.einsum('ai,aj,ak,al->ijkl', one, one, one, one))

silicon, germanium = cubic(165.7e9, 63.9e9, 79.6e9), cubic(128.5e9, 48.3e9, 66.8e9)
theta = [0, 20, 40, 60, 80]  # Angle of the wave vector to the normal, degrees
there, angle = elastic_transmission([silicon, germanium], [2329, 5323], theta, phi=45, band=2)
back, _ = elastic_transmission([germanium, silicon], [5323, 2329], theta, phi=45, band=2)
print(there.round(2))  # 0.98 0.98 0.97 0.93 0.66: silicon to germanium
print(back.round(2))   # 0.98 0.97 0.21 0.09 0: back, with total reflection of the longitudinal part
print(angle.round())   # 0 30 45 58 77: the energy of this wave travels at another angle than the wave vector
```

**Limits.** The calculation is harmonic and the interfaces are flat, without mixing. One Si/SiC sample is shown for each direction; the conductances of the six interfaces in the [previous section](#thermal-resistance-of-an-interface) span 9 % along [001] and 12 % along [111]. Bands are counted from below, so at high frequency and large angles "transverse" and "longitudinal" are only names.

### Mixed and rough interfaces

Real interfaces are not flat. The Si/Ge interface that was measured in [[12](#references)] is mixed over about 0.8 nm. [`interfacephonons.mixed_interface`](src/interfacephonons/mixed_interface.py) chooses which atoms are Si and which are Ge, and [Example 19](examples/Ex19-Mixed-Interface) relaxes these structures and computes their resistance like that of the [flat interface](#thermal-resistance-of-an-interface), along [001]:

- **Interdiffusion** (`interdiffusion_profile`): the concentration of Ge follows an error function. The width is the distance from 10 to 90 %.
- **Alloy layer** (`alloy_profile`): a layer of 1:1 random alloy between two flat faces.
- **Roughness** (`rough_height`): pure Si below and pure Ge above a random surface with a Gaussian correlation of 0.6 nm.

![Mixed and rough Si/Ge interfaces, their transmission and their resistance](figs/mixed_interface.png)

*(a) One plane of atoms at a flat, a mixed and a rough interface. (b) Transmission of all modes, Tersoff potential unless noted. Gray: the smaller of the two numbers of modes, the most that can pass without a change of frequency. (c) Resistance of the interface alone at 300 K. Bars: standard error over the samples, mostly smaller than the symbols. Gray: measured [[12](#references)]. DFT: forces of silicon and germanium from density functional theory, see below.*

At 300 K, mean and standard error:

| Interface | $`h`$, Tersoff (MW/m²/K) | Interface alone, $`R`$, Tersoff (m²K/GW) | $`R`$ with forces from DFT |
| --- | --- | --- | --- |
| Flat | 307 | 2.20 | 5.73 |
| Mixed, 0.3 nm | 351 | 1.80 ± 0.01 | 4.44 ± 0.01 |
| Mixed, 0.55 nm | 349 | 1.82 ± 0.02 |  |
| **Mixed, 0.8 nm, as in the experiment** | 330 | 1.98 ± 0.02 | 4.71 ± 0.06 |
| Mixed, 1.5 nm | 282 | 2.50 ± 0.03 | 5.35 ± 0.01 |
| Mixed, 3 nm | 213 | 3.65 ± 0.02 | 7.04 ± 0.03 |
| Mixed, 6 nm | 149 | 5.64 ± 0.03 |  |
| Alloy, two planes of atoms | 350 | 1.81 ± 0.01 | 4.50 ± 0.03 |
| Alloy, 1.1 nm | 276 | 2.58 ± 0.01 |  |
| Alloy, 2.8 nm | 192 | 4.15 ± 0.01 |  |
| Rough, 0.14 nm rms | 359 | 1.74 ± 0.01 |  |
| Rough, 0.28 nm rms | 365 | 1.69 ± 0.01 |  |
| Rough, 0.55 nm rms | 343 | 1.86 ± 0.04 |  |
| Measured [[12](#references)] | | 4.1 (2.9 to 5.6) | |

- **A little disorder helps.** On a flat interface, a phonon has to keep its wave vector in the plane, and many have no partner on the other side. Disorder lifts this rule. The best that can come of it is a phonon that forgets where it came from: it leaves through any of the $`M_1+M_2`$ open modes with the same probability, so $`\mathcal{T}=M_1M_2/(M_1+M_2)`$ (`diffuse_limit`, the diffuse mismatch model for the full bands). That gives 1.62 m²K/GW, and rough interfaces come close to it.
- **Much disorder hurts.** A thick mixed layer scatters more than once. Its resistance passes that of the flat interface at a width of about 1.1 nm (interdiffusion) or 0.7 nm (alloy layer).
- **It does not explain the measurement.** With the Tersoff potential, at the 0.8 nm that were seen in the microscope, mixing makes the resistance smaller, not larger. To reach 4.1 m²K/GW, the interface would have to be mixed over 3.7 nm, or hold 2.8 nm of alloy. For the lower end of the error, 2.9, it takes 2.0 and 1.5 nm.
- **The potential matters more.** With forces from density functional theory (DFT) the flat interface has 5.73 m²K/GW, and 4.71 ± 0.06 when it is mixed over 0.8 nm. The measured 4.1 has an error that reaches from 2.9 to 5.6, so the mixed interface agrees with it and the flat one is just above. The transverse phonons of silicon at the edge of the zone (X) are at 4.6 THz with these forces and at 6.9 THz with the Tersoff potential, which has too many modes that carry heat between 4 and 7 THz.

**Forces from DFT.** Silicon and germanium each have their own force constants, from the [database of almaBTE](https://almabte.bitbucket.io/database/) [[36](#references), [37](#references)]. `run.sh` downloads them, they are not in the repository. All pairs of atoms in them are kept: a trial without those further apart than 1.45 lattice constants gave 4.9 instead of 5.7 for the flat interface. For Si-Ge pairs there is no such file, and `joined_interface` takes the mean of the two crystals. With the Tersoff potential, where the true bonds are known, the mean gives 2.20 for the flat interface and 1.99 for the one mixed over 0.8 nm (one sample). The relaxed structures have 2.20 and 1.98 ± 0.02. With DFT, a separate calculation of a crystal of virtual atoms, halfway between Si and Ge, is available [[38](#references)]. Its phonon frequencies agree with those of the mean within about 4 %. With its forces for the Si-Ge pairs, the resistance of the flat interface changes by 0.5 % (calculated outside this repository).

**Silicon with two masses.** `mass_interface` gives all atoms the force constants of silicon and only changes the mass, as in [[28](#references)]:

| $`R`$ (m²K/GW) | Flat | Mixed, 0.8 nm |
| --- | --- | --- |
| DFT, silicon of almaBTE | 4.63 | 3.74 ± 0.03 |
| DFT, the same with germanium's own forces | 5.73 | 4.71 ± 0.06 |
| DFT, example Si-LDA of phono3py | 4.56 | 3.47 ± 0.01 |
| Tersoff, silicon | 2.72 | |
| Tersoff, with germanium's own forces | 2.20 | 1.98 ± 0.02 |

So the shortcut errs in opposite directions: germanium's own forces raise the resistance with DFT and lower it with Tersoff. With the forces of Si-LDA, two mixed planes of atoms raise 1/R by 26 %, and by 24 % with the Stillinger-Weber potential, against about 30 % and 20 % in [[28](#references)]. The flat interface has 1/R = 219 MW/m²/K, against 209 there.

```python
import numpy as np
from interfacephonons.interface_conductance import Crystal
from interfacephonons.mixed_interface import alloy_profile, mass_interface, mix

steps = np.vstack([np.zeros((1, 3)), np.eye(3), -np.eye(3)])  # Simple cubic crystal with springs to 6 neighbors
springs = 1e26*np.array([6, -1, -1, -1, -1, -1, -1])[:, None, None]*np.eye(3)  # 1/s^2 for a mass of 1
crystal = Crystal(springs, 3.0*steps, steps[:, 2].astype(int))

height = np.repeat(np.arange(6) - 2.5, 5**2)  # 6 layers of 5 x 5 atoms
omega = 1e13*np.array([0.5, 1.5])  # rad/s
for thickness in (0, 2):
    upper = mix(alloy_profile(height, thickness), height, rng=1)
    interface = mass_interface(crystal, np.zeros((1, 3)), 3.0*np.eye(2), 5, 6, upper, masses=(1.0, 2.5))
    print(interface.transmission(np.array([0.05, 0.1]), omega).round(1))
# flat [2.7 2.5], then with two mixed layers [2.9 5.6]
```

**Limits.** The calculation is harmonic, and Si and Ge share one lattice constant in the plane. A germanium film of 250 nm like the measured one is far too thick for that and has misfit dislocations, which should add resistance. The random structures repeat every 2.4 nm; 1.6 nm gives the same within 2 %. With DFT, each crystal has the forces of its own lattice constant, so strain is left out, and the Si-Ge bonds are the mean of both crystals.

### Packets localized in all three directions

The packets above are plane waves across the box: the sum runs over wave vectors on one line. With a three-dimensional set of wave vectors around $`\mathbf{q}_o`$ the packet is a compact cloud that moves, spreads and hits an interface at any angle. [`interfacephonons.wavepacket_3d`](src/interfacephonons/wavepacket_3d.py) builds it:

```math
\mathbf{u}_{lj}(t) = \mathrm{Re}\sum_{\mathbf{q}} \exp\left[-\frac{(\mathbf{q}-\mathbf{q}_o)_\parallel^2}{2\sigma_\parallel^2}-\frac{(\mathbf{q}-\mathbf{q}_o)_\perp^2}{2\sigma_\perp^2}\right]\frac{\mathbf{w}_j(\mathbf{q},t)}{\sqrt{m_j}}\,e^{i\mathbf{q}\cdot(\mathbf{r}_l+\mathbf{b}_j-\mathbf{r}_o)},
\qquad
\mathbf{w}(\mathbf{q},t)\propto\sum_\gamma \mathbf{e}_\gamma(\mathbf{q})\,\big[\mathbf{e}_\gamma^\dagger(\mathbf{q})\,\mathbf{p}\big]\,e^{-i\omega_\gamma(\mathbf{q})t}
```

$`\mathbf{r}_o`$ is the start of the packet, $`\mathbf{b}_j`$ the position of atom $`j`$ in the cell and $`m_j`$ its mass, so the masses may differ. $`\mathbf{p}`$ is the polarization of the chosen band at $`\mathbf{q}_o`$. Parallel and perpendicular refer to $`\mathbf{q}_o`$. $`\mathbf{w}`$ has the length 1 at $`t=0`$, and $`\sigma_\perp=0`$ gives the packet of the previous sections.

- **Phase.** An eigenvector has an arbitrary phase at each $`\mathbf{q}`$. With random phases there is no packet. The projection $`\mathbf{e}_\gamma\mathbf{e}_\gamma^\dagger\mathbf{p}`$ does not depend on them and is smooth in $`\mathbf{q}`$.
- **Transverse waves along [001] and [111].** The two transverse bands touch on these axes, and around the axis the polarization of each one turns by a full circle. A linearly polarized packet has to hold both, so the sum over $`\gamma`$ runs over the bands that coincide at $`\mathbf{q}_o`$. Each part keeps its own frequency.
- **Direction.** The energy moves with the group velocity, which is not along $`\mathbf{q}_o`$ in general. Transverse packets along [111] leave the axis although $`\mathbf{q}_o`$ is on it (internal conical refraction), see (c) below.
- **Size.** The kinetic energy has the standard deviation $`1/(\sqrt{2}\,\sigma)`$ along each axis at the start. Its variance then grows by $`t^2`$ times the variance of the group velocities. The box has to be about $`6/\sigma`$ wide, or the packet overlaps with its periodic images.

```python
import numpy as np
from interfacephonons.wavepacket_3d import crystal_from_files, wavepacket_3d

data = "examples/Ex1-Phonon-Wavepacket/Datafiles/"
crystal, basis = crystal_from_files(data + "Si-hessian-mass-weighted-hessian.d", data + "data.Si-unwrapped",
                                    num_atoms=54, num_atoms_unit_cell=2, central_unit_cell=14, skip_lines=9)
packet = wavepacket_3d(crystal, basis, masses=[28.08, 28.08], cell=5.432 * np.eye(3), replication=[24, 24, 40],
                       wave_vector=[0.2, 0, 0.35], sigma=(0.05, 0.05), band=2, start=[65, 65, 60])
packet["displacements"], packet["velocities"]               # For LAMMPS, or for any time with time=... in ps
velocity, spread = packet["waves"].group_velocity()         # angstrom/ps, and the covariance
```

`packet_transmission` gives the share of the energy that passes a flat interface: the Green's function at the in-plane wave vector and the frequency of every plane wave in the packet.

![Packets at a Si/Ge interface and in silicon](figs/wavepacket_3d.png)

*From [Example 9](examples/Ex9-Wavepacket-3D), Tersoff potential, σ = 0.05 Å⁻¹ along and across. (a, b) Kinetic energy in LAMMPS, summed over y, at three times in one map (color: square root), for wave vectors at 35° to the normal of the interface. Lines: paths from the group velocities, with refracted waves from the bands of both crystals at equal frequency and in-plane wave vector. Solid: longitudinal (L), dashed: transverse (T). The faint sharp edges are where the periodic box ends. (c) Way of the center and standard deviation of the energy of a transverse packet with its center on [111]. Symbols: LAMMPS, lines: exact harmonic motion. A packet that stays on the axis would move equally far along x and z. (d) Share of the energy that passes.*

![The waves of two packets in 3D at a Si/Ge interface](figs/wavepacket_3d_atoms.png)

*The waves of the two packets at an angle. Every dot is an atom, colored by its displacement along the polarization of the incoming packet, which is in the x-z plane for the longitudinal packet and along y for the transverse one. Atoms that move less than 4 × 10⁻⁵ Å are left out. The packets are cut open through the center, so the front shows the wave fronts. (c) Reflected longitudinal waves (top left), reflected transverse waves below them, and transmitted longitudinal waves (right).*

At the relaxed Si/Ge [001] interface (245,760 atoms), with x along [110] and z along [001]:

| Packet | $`\mathbf{q}_o`$ (Å⁻¹) | Frequency (THz) | Angle of the energy in Si | In Ge (from the bands) | Passes, LAMMPS | Green's function |
| --- | --- | --- | --- | --- | --- | --- |
| Longitudinal | (0, 0, 0.40) | 4.77 | 0° | 0° (0°) | 0.910 | 0.910 |
| Longitudinal | (0.25, 0, 0.35) | 5.68 | 49° | 22° (22°) | 0.831 | 0.829 |
| Transverse | (0, 0, 0.40) | 3.29 | 0° | 0° (0°) | 0.949 | 0.948 |
| Transverse | (0.25, 0, 0.35) | 3.25 | 18° | 6° (4°) | 0.858 | 0.858 |

- **In silicon alone**, the motion in LAMMPS equals the exact harmonic one within 0.6 % after 1 ps (longitudinal, off the axes) and 0.13 % after 1.6 ps (transverse, along [111]).
- **Conversion.** The longitudinal packet at an angle comes back mostly as a transverse one: 14 % of the energy against 3 %. At a right angle, a packet that is narrow in space still holds waves with small angles, and they convert about 2 % (longitudinal).
- **Time.** Slow waves leave the interface late. The longitudinal packet at an angle reads 0.837 after 2.4 ps, 0.832 after 3 ps and 0.831 after 4 ps. The run also has to end before reflected waves arrive at the other interface of the periodic box.
- **Limits.** The Green's function is harmonic and for a flat interface. Packets this narrow average over a range of angles. See [above](#transmission-against-angle) for a map of single waves.

### Packets at holes

What does a hole do to a packet, and does energy stay between two holes? [Example 10](examples/Ex10-Hole-Scattering) sends the packets of the last section at cylindrical holes in 3C-SiC (Tersoff potential). The holes run along y through the crystal and are 1.6 or 3.2 nm wide. Two holes stand one behind the other, 9.5 nm from axis to axis. The packet travels along z, is centered on the holes, and has $`q_o`$ = 0.6 Å⁻¹ (wavelength 1.05 nm) and σ = 0.08 Å⁻¹.

[`interfacephonons.hole_scattering`](src/interfacephonons/hole_scattering.py) does the count. Layers at the sides and ends of the box damp the motion with the force $`-m_i g_i \mathbf{v}_i`$, where the rate $`g_i`$ rises smoothly from 0, so waves that leave do not come back and the holes are alone in the crystal. The dissipated power $`m_i g_i v_i^2`$ says where the energy left:

```math
1 = R + T + S + E_\mathrm{in}(t)/E_0,\qquad R,\,T,\,S = \frac{1}{E_0}\int_0^t\sum_{i\in\,\mathrm{region}} m_i g_i v_i^2\,\mathrm{d}t'
```

$`R`$ is what leaves in front of the axis of the first hole, $`T`$ behind the axis of the last one, and $`S`$ between the two axes. This includes waves that go off to the side, so $`R`$ is all energy that turns back, at any angle.

![Energy at one and two holes in 2D](figs/hole_scattering_maps.png)

*Kinetic energy of longitudinal packets in LAMMPS, summed along the holes, on a logarithmic scale. Bottom row: the packet starts between the holes. After 3 ps, energy is still between two holes (rows 3 to 5), while around a single hole it is nearly gone.*

![The waves at one and two holes in 3D](figs/hole_scattering_atoms.png)

*The same packets in 3D. Every dot is an atom, colored by its displacement along z. The crystal is cut open through the center of the packet, and atoms that move less than 4 × 10⁻⁵ Å are left out.*

![Reflection, transmission, directions and energy between the holes](figs/hole_scattering.png)

*(a, b) Where the energy left within 4 ps. The gap at the right end of a bar is still inside. (c, d) Directions in which it left, seen from the axis of the hole: 0° is straight on, 180° straight back. (e) Energy between the two axes, or the places where they would be. (f) The same for packets that start in the middle between the holes.*

| Packet | Holes | Reflected | Transmitted | Out of the gap | Inside after 4 ps |
| --- | --- | --- | --- | --- | --- |
| Longitudinal, 10.8 THz | none | 0.000 | 1.000 | | 0.000 |
| | one, 1.6 nm | 0.556 | 0.439 | | 0.005 |
| | one, 3.2 nm | 0.814 | 0.185 | | 0.001 |
| | two, 1.6 nm | 0.580 | 0.287 | 0.097 | 0.036 |
| | two, 3.2 nm | 0.819 | 0.103 | 0.073 | 0.005 |
| Transverse along y, 8.2 THz | none | 0.000 | 1.000 | | 0.000 |
| | one, 1.6 nm | 0.644 | 0.337 | | 0.019 |
| | one, 3.2 nm | 0.862 | 0.124 | | 0.014 |
| | two, 1.6 nm | 0.653 | 0.185 | 0.111 | 0.050 |
| | two, 3.2 nm | 0.864 | 0.045 | 0.074 | 0.017 |

- **One hole.** The packet is about 1.1 nm wide (standard deviation of the energy) when it arrives, so the hole of 1.6 nm covers 52 % of it and the one of 3.2 nm 86 %. Rays at a mirror cylinder would send back 0.38 and 0.71 of the longitudinal packet and 0.42 and 0.75 of the transverse one (`ray_shares`). The waves return more. Rays leave out diffraction, conversion between longitudinal and transverse waves, and the steps of the atomic surface.
- **Two holes trap energy, but they leak.** Of a longitudinal packet from outside, 2.9 % (1.6 nm) and 0.7 % (3.2 nm) are between the holes after 3 ps, against 0.2 % and 0.02 % behind a single hole. The large holes let less in and hold it longer: the energy falls by a factor e in 0.88 ps, against 0.32 ps behind a single one and 0.79 ps between the small ones.
- **A packet that starts between the holes** shows this directly. Without holes it is out of the gap after 1 ps. Between holes of 3.2 nm, 30 % is there after 2 ps, 9 % after 3 ps and 4 % after 3.8 ps. Between holes of 1.6 nm it is 19 %, 4 % and 1 %. It leaves sideways and around the holes, because round surfaces spread the waves.
- **Surface waves.** The transverse packet leaves about 1 % of its energy at the surface of the first hole of 3.2 nm after 3 ps, with or without the second hole. It lingers there as a wave around the hole, and is not trapped between holes.
- **Checks.** Without holes, 10⁻⁵ of the energy comes back. The shares add up to the energy of the packet within 0.3 %.
- **Limits.** One wave vector, one distance between the holes, packets aimed at the center, a crystal at 0 K without scattering of phonons by phonons, and only two holes. [Rows of pores](#packets-between-rows-of-pores) close the sides and hold more.

### Packets between rows of pores

Does heat stay longer between full rows of pores than between two holes, and is this the anticorrelation of the heat current [[1](#references)]? [Example 17](examples/Ex17-Pore-Stack) puts two, four or eight of the rows of [Example 14](#rows-that-scatter-waves) one behind the other in silicon (Tersoff), 13 nm apart, and starts packets in the middle. The pores are 1.9 nm wide with necks of 1.8 nm between them, or 2.7 nm wide with necks of 1.1 nm.

[`interfacephonons.pore_stack`](src/interfacephonons/pore_stack.py) builds the stack from the force constants of one row and moves the atoms with harmonic forces, $`\ddot{\mathbf u}=-D\mathbf u`$, which is what LAMMPS does for small displacements. `follow_rays` starts particles like the packet. They draw their next wave from the S matrix of each row, so they share the energy at a row as waves do, but waves from different rows do not interfere. The heat current is the rate of change of $`\sum_i z_i e_i`$, up to a local term that the module explains:

```math
J_z=\frac12\sum_{ij}(z_j-z_i)\,\mathbf v_i\cdot D_{ij}\,\mathbf u_j
```

`thermal_correlation` and `current_correlation` give the HCACF of a crystal with rows without end, from random thermal states or from all pairs of normal modes, with $`k_BT`$ in each mode.

![Packets between two and eight rows, the energy that stays, and the autocorrelation](figs/pore_stack.png)

*(a, b) Energy of a longitudinal packet of 1.8 nm wavelength that starts in the middle gap and moves to the right. Orange lines are the rows. Waves that leave the stack are absorbed 11 nm outside. (c) Energy between the first and the last row. (d) The same after 20 ps for four packets. (e, f) HCACF without collisions between phonons, rows 13 nm apart, over the value of the particles at time 0. Nothing is fitted.*

Share of the energy between the first and the last row after 20 ps, waves / particles:

| Packet | 2 rows | 4 rows | 8 rows | 2 rows, 26 nm apart | 2 rows, 39 nm apart |
| --- | --- | --- | --- | --- | --- |
| Necks of 1.8 nm: longitudinal, 3.1 nm | 0.09 / 0.04 | 0.38 / 0.33 | 0.67 / 0.79 | 0.19 / 0.11 | 0.20 / 0.19 |
| longitudinal, 1.8 nm | 0.15 / 0.17 | 0.67 / 0.58 | 0.93 / 0.93 | 0.40 / 0.33 | 0.46 / 0.44 |
| longitudinal, 1.1 nm | 0.07 / 0.05 | 0.30 / 0.34 | 0.63 / 0.81 | 0.10 / 0.13 | 0.19 / 0.20 |
| transverse, 1.4 nm | 0.26 / 0.16 | 0.60 / 0.60 | 0.86 / 0.94 | 0.35 / 0.30 | 0.44 / 0.40 |
| Necks of 1.1 nm: longitudinal, 3.1 nm | 0.31 / 0.24 | 0.71 / 0.65 | 0.94 / 0.94 | 0.50 / 0.46 | 0.62 / 0.59 |
| longitudinal, 1.8 nm | 0.32 / 0.33 | 0.81 / 0.76 | 0.98 / 0.98 | 0.47 / 0.49 | 0.62 / 0.59 |
| longitudinal, 1.1 nm | 0.11 / 0.14 | 0.57 / 0.55 | 0.86 / 0.92 | 0.24 / 0.25 | 0.32 / 0.32 |
| transverse, 1.4 nm | 0.53 / 0.42 | 0.87 / 0.82 | 0.99 / 0.98 | 0.69 / 0.66 | 0.77 / 0.76 |

- **More rows hold heat longer.** Half of the longitudinal packet of 1.8 nm is gone from two rows after 4.3 ps, from four after 33 ps, and 81 % is still between eight after 40 ps (wide necks). The heat does not stay in its gap: energy that passes a row meets the next one and may come back, as in diffusion. Narrow necks and larger distances also hold it longer.
- **The current turns around.** Between two rows with narrow necks, the current of the same packet falls to −0.40 of its start after 2.1 ps, and to −0.44 after 4.6 ps and −0.48 after 7.1 ps for rows 27 and 40 nm apart. The dip moves with the distance, by 5.2 nm for each ps. MD finds the same linear law, with 2.8 nm/ps for the dip of all phonons together in Stillinger-Weber silicon [[1](#references)].
- **Interference changes details of the packets.** Particles have the same energy left within 0.2. Between eight rows with equal gaps, waves of 3.1 and 1.1 nm leave faster than particles (0.48 against 0.59, and 0.49 against 0.63 after 40 ps, wide necks), because waves that fit the distance pass all rows. With uneven gaps the wave of 3.1 nm leaves like a particle (0.59 as the mean of four stacks) and the one of 1.1 nm still a little faster (0.53).
- **For the HCACF interference matters more.** With narrow necks the dip is −0.119 with waves and −0.155 with particles (equal gaps, all ± 0.003), and −0.098 and −0.138 (uneven gaps). With wide necks particles still have a dip, −0.034 ± 0.003, and waves have none: the smallest value is 0.007 ± 0.003 for equal gaps and −0.003 ± 0.003 for uneven ones. So a dip that ray tracing finds between wide necks this close to each other may not be there. MD has no dip for its widest necks either [[1](#references)].
- **With collisions the picture is the same.** With the lifetimes of silicon at 300 K as decay of each mode, the dip is −0.066 with waves and −0.081 with particles for narrow necks, and −0.005 and −0.015 for wide ones (equal gaps).
- **Checks.** A LAMMPS packet between the middle ones of four rows agrees atom by atom: after 5 ps the velocities differ by 0.9 % of their size. The two ways to the HCACF agree, and the packets follow the S matrix at the first row.
- **Limits.** Harmonic forces, so no scattering of phonons by phonons except as a decay ([a test of this at 300 K](#packets-in-a-warm-crystal)). Packets that arrive at a right angle. Every row is the same and as regular as the crystal, which favors interference, and heat at 300 K in a real sample with rough pores will show less of it. Particles meet rows without thickness and spend no time at them, so a part of the difference is not interference. After 8 ps the HCACF of equal gaps rises again (0.037 at 10 ps, wide necks), from waves that belong to all rows and carry heat until they collide.

### Packets in a warm crystal

All packets so far move through a crystal at 0 K, where phonons do not collide. The results for heat at 300 K then use the S matrix of a pore at 0 K, and let the phonons decay with their lifetimes in between. [`interfacephonons.warm_packets`](src/interfacephonons/warm_packets.py) tests this: it sends the packet through a crystal that is at 300 K.

There the thermal motion hides a small packet. But the packet is still well defined, as the mean change that it causes. LAMMPS takes snapshots of the crystal in equilibrium and runs each one three times: with the packet added, with the packet subtracted, and as it is. Most of the thermal motion is the same in the three runs and cancels. For displacements and velocities $`\mathbf x`$ and the energy $`E`$ of a layer,

```math
\mathbf x_\mathrm{wave}=\frac12\left\langle \mathbf x_{+}-\mathbf x_{-}\right\rangle,\qquad
E_\mathrm{all}=\frac12\left\langle E_{+}+E_{-}\right\rangle-\left\langle E_0\right\rangle
```

The first one is what is left of the packet as a wave. It decays when phonons collide. The second one is all energy that the packet brought along, also what collisions gave to other phonons. `coherent_energy` takes the noise out of the energy of the first one and gives a standard error.

This is the same physics as in the Green-Kubo method. By linear response theory, the mean wave after a small packet with displacements $`\mathbf a_i`$ and velocities $`\mathbf b_i`$ is a correlation function of the crystal in equilibrium, for any quantity $`A`$ with mean 0:

```math
\langle A(t)\rangle=\frac{1}{k_BT}\Big\langle A(t)\sum_i\left(m_i\mathbf b_i\cdot\mathbf v_i(0)-\mathbf a_i\cdot\mathbf F_i(0)\right)\Big\rangle_\mathrm{eq}
```

Packets in silicon membranes at 300 K have been studied before, as the mean of 10 runs [[34](#references)], and so has the difference of twin runs, for single modes of a silicon crystal [[35](#references)].

[Example 22](examples/Ex22-Warm-Packet) sends a longitudinal packet of 10.6 THz at one row of the pores of [Example 14](#rows-that-scatter-waves), 1.9 nm wide and 3.8 nm apart, in 16 snapshots. The expected share of an outgoing wave $`n`$ is $`P_n\,e^{-t_0/\tau_\mathrm{in}-(t-t_0)/\tau_n}`$, with its share $`P_n`$ at 0 K from the Green's function, the time $`t_0`$ = 2.25 ps at which the packet meets the row, and the lifetimes $`\tau`$ of phono3py for the same potential. Nothing is fitted.

![A packet at a row of pores at 0 K and at 300 K](figs/warm_packet.png)

*Silicon, Tersoff potential. (a, b) Energy of the packet by place and time. The orange line is the row of pores. (c) Energy of each outgoing wave after 5 ps, LAMMPS against what 0 K scattering and lifetimes give. (d) Energy that is still a wave. (e) Energy on both sides of the row after 5 ps. Bars in (c) and (d): standard error, mostly smaller than the symbols.*

![The packet at the pores in 3D, at 0 K and at 300 K](figs/warm_packet_atoms.png)

*The same packet in 3D. Every dot is an atom, colored by its displacement along z. The gray cylinders are the pores. Left: at 0 K. Middle: half the difference of the runs with +packet and −packet in one snapshot at 300 K. Collisions turn a part of the wave into irregular motion, different in each snapshot. Right: the mean of 16 snapshots, where only the wave is left. The mean is also taken along the pores, where the wave has the same phase. Atoms that move less than 0.0006 Å are left out.*

- **Without pores the packet decays about as expected.** Its lifetime in LAMMPS is 6.47 ± 0.08 ps, and phono3py gives 6.90 ps for three-phonon collisions. The other 6 % may come from collisions of more phonons or from the small box. That was not tested.
- **The simple model is a good first estimate.** After 5 ps, 0.451 ± 0.003 of the energy is still a wave, and the model gives 0.496. On the far side it is 0.224 ± 0.002 against 0.242, and on the near side 0.226 ± 0.002 against 0.254.
- **The pores scatter a bit more at 300 K than at 0 K.** With the decay of the crystal without pores in place of the lifetimes, 5 ± 1 % of the wave is still missing after the row. Waves that go straight on are not affected (1.00 ± 0.01 of the expected share). The missing energy belongs to a few others: the largest reflected wave has 16 ± 2 % less than expected, and some small ones have 25 to 40 % less. The model has no temperature in the S matrix, so it cannot show this.
- **Collisions send energy back.** After 5 ps, 35 % of all energy is behind the row at 300 K, against 49 % at 0 K. A quarter of the packet collides before it reaches the row. That energy goes on as other phonons in all directions, so most of it stays in front.
- **Checks.** At 0 K the 20 largest outgoing waves in LAMMPS agree with the Green's function within 0.0015. At the start the modes hold 1.002 of the energy that the packet adds. The pores keep their shape at 300 K, apart from 2 to 4 of the 28,960 atoms that move to another place in two of the four crystals.
- **Limits.** LAMMPS is classical, so its lifetimes are those of classical phonons, not of real silicon at 300 K. The three runs drift apart after about 10 ps, so the method shows collisions of phonons with short lifetimes. In a crystal, phonons that live 100 ps or longer carry a large part of the heat, and a run of 6 ps shows little of their decay. This is one packet, one row and one potential. The packet has to be small: in a test with Stillinger-Weber silicon, 0.03 Å instead of 0.01 Å changed the lifetime by 2 ps.

### Participation ratio

The participation ratio tells how many atoms take part in a mode, and the local one tells where they are. This finds the modes that live at an interface. Mode $`i`$ has the unit eigenvector $`\mathbf{e}^i`$ of the mass-weighted hessian, with the components $`\mathbf{e}_n^i`$ of atom $`n`$. In a system of $`N`$ atoms with the masses $`M_n`$, $`|\mathbf{e}_n^i|^2/M_n`$ is the squared displacement of an atom, and

```math
\mathrm{PR}(\omega_i) = \frac{\left(\sum_n |\mathbf{e}_n^i|^2/M_n\right)^2}{N\sum_n |\mathbf{e}_n^i|^4/M_n^2}
```

It is 1 if all atoms move with the same amplitude and $`1/N`$ if only one atom moves. The part of one atom is the atomic participation ratio (Eq. 9 of [[7](#references)]). Its sum over a neighborhood $`\mathcal{N}`$ is the local participation ratio:

```math
\mathrm{APR}_n(\omega_i) = \frac{|\mathbf{e}_n^i|^2/M_n}{\left(N\sum_m |\mathbf{e}_m^i|^4/M_m^2\right)^{1/2}},
\qquad
\mathrm{PR}(\omega_i) = \left(\sum_n \mathrm{APR}_n(\omega_i)\right)^2,
\qquad
\mathrm{LPR}(\omega_i) = \sum_{n\in\mathcal{N}}\mathrm{APR}_n(\omega_i)
```

- **Modes with the same frequency.** Any mixture of them is a mode too, and each mixture has another PR. Two traveling waves in opposite directions have PR = 1, and the two standing waves made from them have ⅔. `atomic_share` therefore averages $`|\mathbf{e}_n^i|^2`$ over modes of equal frequency. In the perfect crystal below, every mode then has PR = 1.
- **Size of the neighborhood.** LPR grows with the number of atoms $`N_\mathcal{N}`$ in it. For motion that is the same everywhere it is $`N_\mathcal{N}/N`$, so compare it with this value.
- **Energy instead of displacement.** $`|\mathbf{e}_n^i|^2`$ without the mass is the share of the energy (Eq. 43 of [[8](#references)]). PR alone does not tell where a mode is, and LPR does not have a fixed scale. The energy inside the interface region does both, from 0 to 1:

```math
s_\mathcal{N}(\omega_i) = \sum_{n\in\mathcal{N}}|\mathbf{e}_n^i|^2,
\qquad
\sum_n|\mathbf{e}_n^i|^2 = 1
```

```python
import numpy as np
from interfacephonons.participation_ratio import atomic_share, local_sum, normal_modes, participation_ratio

hessian = np.loadtxt("examples/Ex1-Phonon-Wavepacket/Datafiles/Si-hessian-mass-weighted-hessian.d")  # 54 Si atoms
frequency, vectors = normal_modes(hessian)                                      # rad/s
displacement = atomic_share(frequency, vectors, masses=np.full(54, 28.08))
print(participation_ratio(displacement).min())                                  # 1.000, a perfect crystal
energy = atomic_share(frequency, vectors)                                       # without masses: energy
print(local_sum(energy, np.arange(54) // 18)[0].max())                          # 0.333, a third of the atoms
```

![Participation ratio of Si/Ge and Si/SiC](figs/participation_ratio.png)

*From [Example 6](examples/Ex6-Participation-Ratio): relaxed boxes with 1,728 atoms (Si/Ge) and 2,368 atoms (Si/SiC), Tersoff potential. (a, c) Local participation ratio of layers 0.27 nm thick over its value for uniform motion, mean over bins of 0.2 THz. The interface is at z = 0. The box is periodic, so there is a second one at the ends. Gray: no modes. (b, d) Participation ratio of each mode. The color is the energy within 0.55 nm of an interface, where 17 % (Si/Ge) and 32 % (Si/SiC) of the atoms are.*

- **Si/Ge has interface modes, but few.** Six modes at 12.55 and 12.58 THz have more than 99.8 % of their energy within 0.55 nm of an interface, and PR = 0.03. Gordiz and Henry [[9](#references)] also find six at 12 to 13 THz and attribute about 15 % of the interface conductance to them. Of all 5,184 modes, 118 have more than half of their energy there.
- **Si/SiC has them in the gap of SiC**, between about 19 and 24.5 THz, where neither crystal has modes. In this structure 634 of 7,104 modes have more than half of their energy near an interface.
- **Modes of Si/SiC above 40 THz are not physical.** No crystal here vibrates faster than 30 THz. These 125 modes have 98 % of their energy on the 7 % of the atoms that have a neighbor in the narrow range of distances where the Tersoff potential switches a bond off. The switching function is steep there and acts like a very stiff spring. With this range moved outward and the same positions, 9 such modes are left. Modes between 30 and 40 THz are affected in part.

The structures are assumptions. Si/Ge is coherent and relaxed to one common lattice constant (5.558 Å in the plane). Si/SiC has 4 cells of Si on 5 cells of 3C-SiC, is annealed at 1500 K for 10 ps and cooled in another 10 ps, so its interface is disordered and only one sample of many. The modes are those that fit the box, not the whole range of wave vectors along the interface.

The relaxed structures, the LAMMPS input and the plotted values are in the folder of the example, so the figure can be drawn without LAMMPS. The hessians (600 MB) are not included. `./run.sh` computes them again.

## Interface mismatch models

Both models give the probability $`t_{ij}`$ that a phonon passes from material $`i`$ to material $`j`$. They stand for two extremes: a perfectly smooth interface, and one that scatters so strongly that the phonon forgets where it came from.

**Acoustic mismatch** (`acoustic_mismatch`). Phonons refract like sound waves. With the impedance $`Z=\rho v`$ and the cosine $`\mu`$ of the angle to the interface normal (Eq. A48 of [[4](#references)]):

```math
t_{ij}(\mu_i) = \frac{4Z_iZ_j\,\mu_i\mu_j}{\left(Z_i\mu_i+Z_j\mu_j\right)^2},
\qquad
\mu_j = \sqrt{1-\left(\frac{v_j}{v_i}\right)^2\left(1-\mu_i^2\right)}
```

If $`v_j\gt v_i`$, nothing passes beyond the critical angle, $`\mu_i\lt \mu_c=\sqrt{1-(v_i/v_j)^2}`$. The mean over the incident hemisphere is weighted by the incident heat flux, which is proportional to $`\mu_i`$ (Eqs. 1 and 3 of [[5](#references)]):

```math
\langle t_{ij}\rangle = \int_0^1 2\mu_i\,t_{ij}(\mu_i)\,d\mu_i
```

**Diffuse mismatch** (`full_band_diffuse_mismatch`). The transmission depends only on the modes available on each side. With the flux $`I(\omega)`$ of all modes that travel towards the interface, along its normal $`\mathbf{n}`$ (Eq. 4 of [[4](#references)], Eqs. 2 and 3 of [[6](#references)]):

```math
t_{ij}(\omega) = \frac{I_j(\omega)}{I_i(\omega)+I_j(\omega)},
\qquad
I(\omega) = \frac{1}{NV}\sum_{\mathbf{v}\cdot\mathbf{n}\gt 0}\mathbf{v}\cdot\mathbf{n}\;\delta(\omega-\omega_{\mathbf{k}p})
```

The sum runs over $`N`$ wave vectors in the whole Brillouin zone, and $`V`$ is the volume of the unit cell. `dynam.brillouin_zone_modes` computes the frequencies and velocities from the hessian of a small box.

**Diffuse mismatch with one speed per material** (`diffuse_mismatch`). A simpler form with the density of states per unit volume $`D(\omega)`$ of the box itself. It needs a large box, and warns if the box is too small:

```math
t_{ij}(\omega) = \frac{v_jD_j(\omega)}{v_iD_i(\omega)+v_jD_j(\omega)}
```

In the Debye limit $`D\propto\omega^2/v^3`$, and this becomes $`t_{ij}=1/\left[1+(v_j/v_i)^2\right]`$.

**Detailed balance.** At equilibrium the two directions must carry the same heat flux:

```math
\frac{\langle t_{ij}\rangle}{v_i^2} = \frac{\langle t_{ji}\rangle}{v_j^2}\ \text{(acoustic)},
\qquad
I_i\,t_{ij} = I_j\,t_{ji}\ \text{(diffuse)}
```

The tests check both, and that the diffuse model gives ½ for identical materials while the acoustic model gives 1.

![Transmission of the mismatch models](figs/mismatch.png)

*(a) Acoustic transmission against the angle of incidence, with speeds of 8433 and 5400 m/s and densities of 2329 and 5323 kg/m³, close to those of Si and Ge. The means are 0.856 from Si to Ge and 0.351 back. (b) Mean transmission against the ratio of the speeds of sound: acoustic model for equal densities, and diffuse model in the Debye limit.*

![Full-band diffuse mismatch between silicon and germanium](figs/mismatch_full_band.png)

*Si and Ge from the hessians of Example 1 (Tersoff potential), interface normal along [001]. (a) Phonon flux towards the interface on each side. (b) Transmission from Si to Ge. Where germanium has no modes, above 9.9 THz, nothing passes. The gray line is `diffuse_mismatch` on the density of states of the 54-atom boxes: such small boxes hold too few modes, so the curve swings between 0.14 and 1.*

```python
import numpy as np
from interfacephonons.dynam import brillouin_zone_modes
from interfacephonons.mismatch_models import full_band_diffuse_mismatch

data = "examples/Ex1-Phonon-Wavepacket/Datafiles/"
modes = []
for hessian, positions, a in [("Si-hessian-mass-weighted-hessian.d", "data.Si-unwrapped", 5.432),
                              ("Ge-hessian-mass-weighted-hessian.d.gz", "data.Ge-unwrapped", 5.6567)]:
    cell = a/2*np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]])  # primitive vectors [angstrom]
    modes.append(brillouin_zone_modes(data + hessian, data + positions, num_atoms=54, num_atoms_unit_cell=2,
                                      central_unit_cell=14, lattice_vectors=cell, skip_lines=9))
frequency, velocity, volume = zip(*modes)
result = full_band_diffuse_mismatch(frequency, velocity, volume, normal=[0, 0, 1])
for thz in [1, 5, 9]:
    print(thz, np.interp(2e12*np.pi*thz, result["omg"], result["transmission_coeff"]))  # 0.67, 0.48, 0.65
```

Limits: the acoustic model has one speed of sound per material and no conversion between polarizations. Both models know only the two bulk crystals, not the structure of the interface, and leave out inelastic scattering. `diffuse_mismatch` has no meaning near zero frequency, where a finite box has no acoustic modes.

## Examples

| Folder | What it does |
| --- | --- |
| [`Ex1-Phonon-Wavepacket`](examples/Ex1-Phonon-Wavepacket) | From the Si hessian to a wavepacket at a Si/Ge interface and its kinetic energy map. `./run.sh 2` takes about 10 minutes, the full 160,000 atoms about 4 hours on one core. Needs LAMMPS. |
| [`Ex2-Ray-Tracing`](examples/Ex2-Ray-Tracing) | Steps single phonons along a time grid and compares two ways to compute the autocorrelation. |
| [`Ex3-Google-Colab-Ray-Tracing`](examples/Ex3-Google-Colab-Ray-Tracing) | Notebooks with pore-resolved, three-dimensional ray tracing. The parallel one reads and writes files in Google Drive. |
| [`Ex4-Scattering-Models`](examples/Ex4-Scattering-Models) | Sweeps the four scattering models over α and Kn. With `--published` as in Figs. 5 to 7 of [[2](#references)]. |
| [`Ex5-Pore-Ray-Tracing`](examples/Ex5-Pore-Ray-Tracing) | Suppression by aligned and staggered pores. With `--published` against the fits of [[3](#references)]. |
| [`Ex6-Participation-Ratio`](examples/Ex6-Participation-Ratio) | Participation ratio of all modes of a Si/Ge and a Si/SiC interface. About 7 minutes on one core, or 20 with the relaxation. Needs LAMMPS. |
| [`Ex7-Transmission`](examples/Ex7-Transmission) | Transmission spectra of the Si/Ge interface from one packet for each band and side, against the Green's function. About 5 minutes on one core. Needs LAMMPS. |
| [`Ex8-Interface-Resistance`](examples/Ex8-Interface-Resistance) | Transmission and thermal resistance of Si/Ge and annealed Si/3C-SiC interfaces along [001], [110] and [111]. About a day on one core for everything. Needs LAMMPS. |
| [`Ex9-Wavepacket-3D`](examples/Ex9-Wavepacket-3D) | Packets localized in all three directions, in silicon and at a Si/Ge interface, at a right angle and at 35°. About 40 minutes on 4 cores. Needs LAMMPS. |
| [`Ex10-Hole-Scattering`](examples/Ex10-Hole-Scattering) | Packets at one and two cylindrical holes in 3C-SiC: reflection, transmission and the energy that stays between the holes. About two hours on 4 cores. Needs LAMMPS. |
| [`Ex11-Confined-Conductivity`](examples/Ex11-Confined-Conductivity) | Silicon films and wires at 300 K from the closed forms and a first-principles spectrum. A few seconds. |
| [`Ex12-Re-emission`](examples/Ex12-Re-emission) | The published model against the default, and each change alone: conductivity and dip for rows of scatterers and resolved pores, and silicon with its phonon spectrum. About 4 minutes on 4 cores. |
| [`Ex13-Normal-Collisions`](examples/Ex13-Normal-Collisions) | Normal collisions that conserve momentum against the default: silicon at 100 and 300 K and a gray gas between resolved pores, conductivity and dip. About a minute on 4 cores. |
| [`Ex14-Pore-Row`](examples/Ex14-Pore-Row) | Rows of pores in silicon that scatter phonons as waves: the S matrix, seven packets in LAMMPS against it, and the conductivity and HCACF with it. About an hour and a half on 4 cores. Needs LAMMPS. |
| [`Ex15-Phonon-Spectrum`](examples/Ex15-Phonon-Spectrum) | From an interatomic potential to the heat between pores: LAMMPS, phono3py and the ray tracing with the full spectrum. About 20 minutes on 4 cores. `SPECTRUM.py` alone takes a minute and needs neither LAMMPS nor phono3py. |
| [`Ex16-Rough-Pores`](examples/Ex16-Rough-Pores) | Silicon between pores with a roughness from 0 to 1 nm: long waves see a mirror, short ones a rough surface. Conductivity, share of the low frequencies and dip. About 3 minutes on 4 cores. |
| [`Ex17-Pore-Stack`](examples/Ex17-Pore-Stack) | Packets between two, four and eight rows of pores in silicon, as waves and as particles, and the HCACF of the same crystals. About an hour on 4 cores. Needs LAMMPS. |
| [`Ex18-Transmission-Angle`](examples/Ex18-Transmission-Angle) | Transmission of every phonon against frequency and angle at Si/Ge and annealed Si/3C-SiC interfaces, against elasticity for long waves. About 40 minutes on 4 cores. Needs LAMMPS. |
| [`Ex19-Mixed-Interface`](examples/Ex19-Mixed-Interface) | Si/Ge interfaces with atomic mixing or roughness: transmission and thermal resistance, also with forces from density functional theory. About three hours on 4 cores. Needs LAMMPS, and phono3py for a check. |
| [`Ex20-Membranes`](examples/Ex20-Membranes) | Silicon membranes with aligned and staggered holes and with random holes of many sizes against published Monte Carlo results and measurements, and pores at random places and of mixed sizes against a lattice: conductivity and dip. About 4 minutes on 4 cores. |
| [`Ex21-Composites`](examples/Ex21-Composites) | Si/Ge superlattices, and silicon with germanium spheres or wires, by ray tracing with the transmission of the interface from the atoms. About 50 minutes on 4 cores. Needs LAMMPS and phono3py. `NANOCOMPOSITE.py` alone takes 2 minutes and needs neither. |
| [`Ex22-Warm-Packet`](examples/Ex22-Warm-Packet) | A packet at a row of pores in silicon at 300 K, against the same packet at 0 K with the lifetimes of the phonons. About an hour and a quarter on 4 cores. Needs LAMMPS. |
| [`Ex23-Green-Kubo-MD`](examples/Ex23-Green-Kubo-MD) | Green-Kubo molecular dynamics of silicon with aligned and staggered pores, against the ray tracing for the same pores: the whole HCACF and the conductivity. `./run.sh test` takes a few minutes, the real runs days on a few cores. Needs LAMMPS and a C++ compiler. |

The [user guide](examples/README.md) describes the steps.

## Repository layout

```text
├── examples/            Example scripts, input files and notebooks
├── figs/                Figures of this page, and make_figures.py that draws them
├── src/interfacephonons/
│   ├── phonon_transport.py       Heat between pores with a phonon spectrum. Start here
│   ├── phonon_spectrum.py        Spectra from phono3py, one mean free path, and the ray tracing over a spectrum
│   ├── data/                     Phonon spectrum of silicon from phono3py, 100 to 600 K
│   ├── phonon_ensemble.py        Ray tracing of many phonons at once, exact flight times
│   ├── pore_ray_tracing.py       Ray tracing between resolved cylindrical pores
│   ├── pore_cell.py              Pores at any place and of any size, and membranes, for the ray tracing
│   ├── endless_paths.py          Paths that go on after scattering in the crystal, in one mode or a spectrum
│   ├── temperature_field.py      The same conductivity from single flights and a temperature field
│   ├── normal_scattering.py      Normal collisions that conserve momentum: conductivity and HCACF with a drift
│   ├── palisade.py               All collisions of a phonon within a row of cylinders
│   ├── pore_row.py               Ray tracing with rows of pores that scatter waves, from the Green's function
│   ├── pore_stack.py             Rows of pores one behind the other as waves: packets, heat current and HCACF
│   ├── rough_surface.py          Mirror or diffuse, by the wavelength and the roughness of the surface
│   ├── composite_ray_tracing.py  Superlattices and nanocomposites: conductivity and HCACF
│   ├── interface_crossing.py     Pass or return at an interface in the ray tracing, by frequency, band and angle
│   ├── wave_crossing.py          The same with every phonon of both crystals and the S matrix, for flat layers
│   ├── ray_tracing.py            Ray tracing of one phonon along a time grid
│   ├── scattering_limits.py      Exact and limiting results for the scattering models
│   ├── confined_conductivity.py  Films, wires and spheres in closed form
│   ├── hcacf_analysis.py         Dip, scattering strength and power law of an HCACF
│   ├── green_kubo.py             HCACF and conductivity from the heat current of molecular dynamics
│   ├── autocorrelation_func.py   Autocorrelation, direct and by Fourier transform
│   ├── dynam.py                  Modes, density of states and wavepackets
│   ├── transmission.py           Transmission spectra from packets and from the Green's function (NEGF)
│   ├── wavepacket_3d.py          Packets localized in all three directions, their path and transmission
│   ├── hole_scattering.py        Holes in a crystal, absorbing layers and the energy budget of a packet
│   ├── warm_packets.py           Packets in a crystal at a finite temperature, from twin runs
│   ├── interface_conductance.py  Transmission of any flat or annealed interface (NEGF), Landauer conductance
│   ├── transmission_angle.py     Transmission of every phonon against its angle, and elastic waves
│   ├── mixed_interface.py        Atomic mixing and roughness at an interface, and the diffuse limit
│   ├── participation_ratio.py    Participation ratio of the modes, total and local
│   ├── lammps_io.py              LAMMPS dumps, hessian and data files
│   ├── mismatch_models.py        Acoustic and diffuse mismatch models
│   └── generate_figs.py          Plotting helpers of Example 2
└── tests/
```

For the effective conductivity of porous materials, use [Universal-Effective-Medium-Theory](https://github.com/ariahosseini/Universal-Effective-Medium-Theory).

## Tests and figures

```bash
pip install -e ".[dev]"
pytest                                  # compares with analytic limits, runs the code on this page
ruff check .
python figs/make_figures.py             # draws the figures again, a few minutes on 4 cores
python figs/make_figures.py mismatch    # only one of them
```

Random numbers have fixed seeds and nothing is fitted. `kinetic_energy.png` comes from Example 1, `participation_ratio.png` from Example 6, `Transmission_si_ge.png` from Example 7, `transmission_directions_ge.png`, `transmission_directions_sic.png` and `interface_resistance.png` from Example 8, `wavepacket_3d.png` and `wavepacket_3d_atoms.png` from Example 9, `hole_scattering.png`, `hole_scattering_maps.png` and `hole_scattering_atoms.png` from Example 10, `pore_row.png` from Example 14, `pore_stack.png` from Example 17, `transmission_angle.png`, `transmission_angle_heat.png`, `transmission_plane_ge.png` and `transmission_plane_sic.png` from Example 18, `mixed_interface.png` from Example 19, `membranes.png` from Example 20, `composites.png` from Example 21, and `warm_packet.png` and `warm_packet_atoms.png` from Example 22.

## References

If you use the toolkit, please cite the papers on the method, [1] to [3], and the version of the code. [`CITATION.cff`](CITATION.cff) has both in a form that reference managers read.

1. L. de Sousa Oliveira, S. A. Hosseini, A. Greaney, N. Neophytou. *Heat current anticorrelation effects leading to thermal conductivity reduction in nanoporous Si.* Physical Review B **102**, 205405 (2020). [doi:10.1103/PhysRevB.102.205405](https://doi.org/10.1103/PhysRevB.102.205405), [arXiv:2011.03404](https://arxiv.org/abs/2011.03404)
2. S. A. Hosseini, A. Davies, I. Dickey, N. Neophytou, P. A. Greaney, L. de Sousa Oliveira. *Super-suppression of long phonon mean-free-paths in nano-engineered Si due to heat current anticorrelations.* Materials Today Physics **27**, 100719 (2022). [doi:10.1016/j.mtphys.2022.100719](https://doi.org/10.1016/j.mtphys.2022.100719), [arXiv:2110.11566](https://arxiv.org/abs/2110.11566)
3. P. A. Greaney, S. A. Hosseini, L. de Sousa Oliveira, A. Davies, N. Neophytou. *Super-suppression of long-wavelength phonons in constricted nanoporous geometries.* Nanomaterials **14**, 795 (2024). [doi:10.3390/nano14090795](https://doi.org/10.3390/nano14090795)
4. Q. Song, G. Chen. *Evaluation of diffuse mismatch model for phonon scattering at disordered interfaces.* [arXiv:2106.04745](https://arxiv.org/abs/2106.04745)
5. C. Monachon, L. Weber, C. Dames. *Thermal boundary conductance: a materials science perspective.* Annual Review of Materials Research **46** (2016)
6. R. R. Kakodkar, J. P. Feser. *Probing the validity of the diffuse mismatch model for phonons using atomistic simulations.* [arXiv:1607.08572](https://arxiv.org/abs/1607.08572)
7. J. Yue, J. Zheng, J. Li, X. Shen, W. Ren, Y. Liu, T. Cui. *Hierarchical characterization of thermoelectric performance in copper-based chalcogenide CsCu3S2: unveiling the role of anharmonic lattice dynamics.* [arXiv:2405.04832](https://arxiv.org/abs/2405.04832)
8. H. Mizuno, A. Ikeda. *Computational simulations of the vibrational properties of glasses.* [arXiv:2101.01371](https://arxiv.org/abs/2101.01371)
9. K. Gordiz, A. Henry. *Phonon transport at crystalline Si/Ge interfaces: the role of interfacial modes of vibration.* Scientific Reports **6**, 23139 (2016). [doi:10.1038/srep23139](https://doi.org/10.1038/srep23139)
10. F. Rellich. *Störungstheorie der Spektralzerlegung. I.* Mathematische Annalen **113**, 600 (1937)
11. Z.-Y. Ong. *Tutorial: Concepts and numerical techniques for modeling individual phonon transmission at interfaces.* Journal of Applied Physics **124**, 151101 (2018). [arXiv:1809.10894](https://arxiv.org/abs/1809.10894)
12. Z. Cheng, R. Li, X. Yan, G. Jernigan, J. Shi, M. E. Liao, N. J. Hines, C. A. Gadre, J. C. Idrobo, E. Lee, K. D. Hobart, M. S. Goorsky, X. Pan, T. Luo, S. Graham. *Experimental observation of localized interfacial phonon modes.* Nature Communications **12**, 6901 (2021). [doi:10.1038/s41467-021-27250-3](https://doi.org/10.1038/s41467-021-27250-3), [arXiv:2105.14415](https://arxiv.org/abs/2105.14415)
13. Z. Cheng, J. Liang, K. Kawamura, H. Zhou, H. Asamura, H. Uratani, J. Tiwari, S. Graham, Y. Ohno, Y. Nagai, T. Feng, N. Shigekawa, D. G. Cahill. *High thermal conductivity in wafer-scale cubic silicon carbide crystals.* Nature Communications **13**, 7201 (2022). [doi:10.1038/s41467-022-34943-w](https://doi.org/10.1038/s41467-022-34943-w). The error bar is the one that [arXiv:2401.09212](https://arxiv.org/abs/2401.09212) gives for it
14. J.-S. Wang, J. Wang, J. T. Lü. *Quantum thermal transport in nanostructures.* European Physical Journal B **62**, 381 (2008). [doi:10.1140/epjb/e2008-00195-8](https://doi.org/10.1140/epjb/e2008-00195-8), [arXiv:0802.2761](https://arxiv.org/abs/0802.2761)
15. S. A. Hosseini, P. A. Greaney. *Stochastic model of phonon mean-free-path suppression in confined materials.* Manuscript
16. S. A. Hosseini, P. A. Greaney, G. Romano. *Reduced-order model to predict thermal conductivity of dimensionally-confined materials.* [arXiv:2308.00981](https://arxiv.org/abs/2308.00981)
17. C. Hua, A. J. Minnich. *Cross-plane heat conduction in thin solid films.* [arXiv:1410.2845](https://arxiv.org/abs/1410.2845)
18. E. Chávez-Ángel et al. *Reduction of the thermal conductivity in free-standing silicon nano-membranes investigated by non-invasive Raman thermometry.* APL Materials **2** (2014). [Full text](https://ddd.uab.cat/record/204830?ln=en). The point is their 9 ± 2 W/(m K) at 9 nm over 148 W/(m K)
19. J. Cuffe et al. *Reconstructing phonon mean-free-path contributions to thermal conductivity using nanoscale membranes.* Physical Review B **91**, 245423 (2015). [arXiv:1408.6747](https://arxiv.org/abs/1408.6747). The points are the 13 % and 74 % of the bulk value that the abstract gives for the range of 15 nm to 1.5 µm
20. J.-P. M. Péraud, N. G. Hadjiconstantinou. *An alternative approach to efficient simulation of micro/nanoscale phonon transport.* Applied Physics Letters **101**, 153114 (2012). [arXiv:1206.3316](https://arxiv.org/abs/1206.3316), Eq. 2
21. J. Callaway. *Model for lattice thermal conductivity at low temperatures.* Physical Review **113**, 1046 (1959). [doi:10.1103/PhysRev.113.1046](https://doi.org/10.1103/PhysRev.113.1046)
22. P. B. Allen. *Improved Callaway model for lattice thermal conductivity.* Physical Review B **88**, 144302 (2013). [arXiv:1308.3269](https://arxiv.org/abs/1308.3269)
23. Z.-Y. Ong. *Atomistic S-matrix method for numerical simulation of phonon reflection, transmission and boundary scattering.* [arXiv:1811.02732](https://arxiv.org/abs/1811.02732)
24. *Quantitatively predicting modal thermal conductivity of nanocrystalline Si by full-band Monte Carlo simulations.* Physical Review B **104**, 195303 (2021). [doi:10.1103/PhysRevB.104.195303](https://doi.org/10.1103/PhysRevB.104.195303), [arXiv:2108.02339](https://arxiv.org/abs/2108.02339)
25. J. M. Ziman. *Electrons and Phonons.* Oxford University Press (1960)
26. S. B. Soffer. *Statistical model for the size effect in electrical conduction.* Journal of Applied Physics **38**, 1710 (1967)
27. A. A. Maznev. *Boundary scattering of phonons: specularity of a randomly rough surface in the small-perturbation limit.* Physical Review B **91**, 134306 (2015). [arXiv:1411.1721](https://arxiv.org/abs/1411.1721), Eq. 1 and note 21
28. Z. Tian, K. Esfarjani, G. Chen. *Enhancing phonon transmission across a Si/Ge interface by atomic roughness: First-principles study with the Green's function method.* Physical Review B **86**, 235304 (2012). [doi:10.1103/PhysRevB.86.235304](https://doi.org/10.1103/PhysRevB.86.235304). The value of the flat interface is quoted from [doi:10.1103/PhysRevB.96.104310](https://doi.org/10.1103/PhysRevB.96.104310)
29. D. Lacroix, M. Isaiev, G. Pernot. *Thermal properties of nanoporous materials, large scale modelling with the use of Monte Carlo phonon transport autocorrelation.* Journal of Applied Physics **134**, 025101 (2023). [HAL](https://hal.science/hal-04282245v1). The points are read from their Figs. 7, 8, 9, 11 and 12
30. M. Sledzinska, B. Graczykowski, F. Alzina, U. Melia, K. Termentzidis, D. Lacroix, C. M. Sotomayor Torres. *Thermal conductivity of disordered porous membranes.* Nanotechnology **30**, 265401 (2019). [arXiv:1810.01236](https://arxiv.org/abs/1810.01236). The conductivities are those in their Table 1
31. M.-S. Jeng, R. Yang, D. Song, G. Chen. *Modeling the thermal conductivity and phonon transport in nanoparticle composites using Monte Carlo simulation.* Journal of Heat Transfer **130**, 042410 (2008). [doi:10.1115/1.2818765](https://doi.org/10.1115/1.2818765)
32. X. Ran, Y. Guo, Z. Hu, M. Wang. *Interfacial phonon transport through Si/Ge multilayer film using Monte Carlo scheme with spectral transmissivity.* Frontiers in Energy Research **6**, 28 (2018). [doi:10.3389/fenrg.2018.00028](https://doi.org/10.3389/fenrg.2018.00028)
33. I. Savić, D. Donadio, F. Gygi, G. Galli. *Dimensionality and heat transport in Si-Ge superlattices.* Applied Physics Letters **102** (2013). [doi:10.1063/1.4792748](https://doi.org/10.1063/1.4792748), [arXiv:1903.09855](https://arxiv.org/abs/1903.09855)
34. A. Beardo, P. Desmarchelier, C.-N. Tsai, P. Rawte, K. Termentzidis, M. I. Hussein. *Resonant phonons: localization in a structurally ordered crystal.* Physical Review B **110**, 195438 (2024). [arXiv:2406.04097](https://arxiv.org/abs/2406.04097)
35. Z. Zheng, Y. Li, X. Chen, Y. Chen. *Efficient perturbation-tracking method for directly probing the spectral phonon properties from molecular dynamics simulations.* Physical Review E **102**, 053311 (2020). [doi:10.1103/PhysRevE.102.053311](https://doi.org/10.1103/PhysRevE.102.053311)
36. J. Carrete, B. Vermeersch, A. Katre, A. van Roekeghem, T. Wang, G. K. H. Madsen, N. Mingo. *almaBTE: A solver of the space-time dependent Boltzmann transport equation for phonons in structured materials.* Computer Physics Communications **220**, 351 (2017). [arXiv:1704.04142](https://arxiv.org/abs/1704.04142)
37. Sources of the force constants, as given in the files. Silicon: W. Li, J. Carrete, N. A. Katcho, N. Mingo. *ShengBTE: A solver of the Boltzmann transport equation for phonons.* Computer Physics Communications **185**, 1747 (2014), [doi:10.1016/j.cpc.2014.02.015](https://doi.org/10.1016/j.cpc.2014.02.015). Germanium: Physical Review B **91**, 085202 (2015), [doi:10.1103/PhysRevB.91.085202](https://doi.org/10.1103/PhysRevB.91.085202)
38. A. Fiorentino, P. Pegolo, S. Baroni, D. Donadio. *Effects of colored disorder on the heat conductivity of SiGe alloys from first principles.* Materials Cloud Archive **2025.59** (2025). [doi:10.24435/materialscloud:az-f5](https://doi.org/10.24435/materialscloud:az-f5), [arXiv:2408.05155](https://arxiv.org/abs/2408.05155)
39. M. Poulos, D. Surblys, K. Termentzidis. *Exact heat flux formula and its spectral decomposition in molecular dynamics for arbitrary many-body potentials.* [arXiv:2509.26044](https://arxiv.org/abs/2509.26044)

## License

The code has the [MIT license](LICENSE). Two kinds of files come from others:

- The silicon spectra in `src/interfacephonons/data` and Example 13 and the lifetimes in Example 14 were computed from an example of phono3py, which has a [BSD license](src/interfacephonons/data/LICENSE-phono3py.txt).
- `SiCGe.tersoff` in Example 1 is the potential file that comes with [LAMMPS](https://www.lammps.org). It is not part of the installed package.
