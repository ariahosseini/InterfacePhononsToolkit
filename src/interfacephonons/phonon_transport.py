"""
Heat across pores with the full phonon spectrum of a crystal: the main entry to the ray tracing

    from interfacephonons.phonon_spectrum import load_phono3py, load_silicon
    from interfacephonons.phonon_transport import transport
    from interfacephonons.pore_ray_tracing import PoreLattice

    silicon = load_silicon(300)                              # or load_phono3py("kappa-m313131.hdf5", 300)
    pores = PoreLattice(54.3e-9, 13.03e-9, 5.43e-9)          # [m]
    run = transport(pores, silicon)                          # every phonon has its own speed and lifetime
    one = transport(pores, silicon.gray())                   # option: one mean free path for all phonons
    edges, bulk, left = run.redistribution("frequency")      # which phonons carry the heat, without and with the pores
    rough = transport(pores, silicon, roughness=0.3e-9)      # option: long waves see a smooth pore, short ones a rough one

phonon_spectrum.py describes the model. phonon_ensemble.simulate_ensemble and pore_ray_tracing.simulate_pores trace a gas
with one speed and one lifetime in any consistent units, which is enough to study how the result depends on the Knudsen
number.

Units: SI, frequencies in THz.
"""

from dataclasses import dataclass, replace

import numpy as np

from .phonon_spectrum import (
    PhononSpectrum,
    RoughnessTable,
    SuppressionTable,
    distribution,
    mode_suppression,
    multigray_conductivity,
    roughness_table,
    spectrum_acf,
    spectrum_k_eta,
    suppression_table,
)
from .pore_cell import PoreCell
from .pore_ray_tracing import PoreLattice, pore_spectrum_acf, pore_suppression_table


@dataclass(frozen=True)
class PoreRows:

    """
    Rows of scatterers in the mean-field models of phonon_ensemble.py, for pores much closer to each other than the rows are

    mode: "SpecWall", "DiffWall", "SpecCyli" or "DiffCyli"
    alpha: reflection probability of a wall, or pore diameter over pore spacing of a palisade [unit-less], 0 to 1
    spacing: distance d between the rows [m]
    """

    mode: str
    alpha: float
    spacing: float


@dataclass
class TransportResult:

    """
    Conductivity along x, across the rows of pores, per volume of solid. Multiply it by 1 - PoreLattice.porosity for that of
    the porous material

    spectrum: the phonons
    spacing: distance d between the rows of pores [m]
    table: result of the ray tracing against the Knudsen number. It serves every spectrum, and every size of the same shape.
        With a roughness it is a RoughnessTable, which serves every roughness too
    kappa, kappa_se: conductivity and its standard error [W/(m K)]
    time, acf, acf_se: correlation time [s], heat current auto-correlation and its standard error [W/(m K s)], shape (n,). None
        if transport was not asked for them
    roughness: rms roughness of the pores [m], None without
    """

    spectrum: PhononSpectrum
    spacing: float
    table: SuppressionTable | RoughnessTable
    kappa: float
    kappa_se: float
    time: np.ndarray | None = None
    acf: np.ndarray | None = None
    acf_se: np.ndarray | None = None
    roughness: float | None = None

    @property
    def kappa_bulk(self) -> float:
        """Conductivity without pores [W/(m K)]"""
        return float(self.spectrum.kappa.sum())

    @property
    def suppression(self) -> np.ndarray:
        """Heat that each mode carries over what it carries in the bulk [unit-less], shape (number of modes,)"""
        return mode_suppression(self.spectrum, self.table, self.spacing, self.roughness)

    @property
    def mean_free_path(self) -> np.ndarray:
        """Effective mean free path of each mode between the pores: that of the bulk times the suppression [m]"""
        return self.spectrum.mean_free_path*self.suppression

    def redistribution(self, over: str = "frequency", edges=None):

        """
        How the pores redistribute the heat over the spectrum

        :arg
            over: str
                "frequency" [THz] or "mean_free_path", that in the bulk [m]
            edges: array_like
                Limits of the bins, see phonon_spectrum.distribution
        :returns
            edges: np.ndarray
                shape (n + 1,)
            bulk, left: np.ndarray
                Conductivity of the modes in each bin, without and with the pores [W/(m K)], shape (n,)
        """

        edges, bulk = distribution(self.spectrum, over, edges)
        return edges, bulk, distribution(self.spectrum, over, edges, self.table, self.spacing, self.roughness)[1]

    def scaled(self, spacing: float | None = None, roughness: float | None = None) -> "TransportResult":

        """
        The same pores with another size or roughness, without tracing again

        :arg
            spacing: float
                Distance d between the rows [m]. The width of the pores and all other distances change with it, but not the
                roughness. Default: as before
            roughness: float
                Rms roughness of the pores [m], if "transport" was given one. Default: as before
        """

        spacing = self.spacing if spacing is None else spacing
        roughness = self.roughness if roughness is None else roughness
        kappa, kappa_se = multigray_conductivity(self.spectrum, self.table, spacing, roughness)
        return replace(self, spacing=spacing, roughness=roughness, kappa=kappa, kappa_se=kappa_se, time=None, acf=None,
                       acf_se=None)


def transport(pores: PoreLattice | PoreCell | PoreRows, spectrum: PhononSpectrum, time=None, num_phonons: int = 20000,
              acf_phonons: int = 5000, rng=None, roughness: float | None = None, **options) -> TransportResult:

    """
    Trace the phonons of a crystal between pores

    The energy of a phonon that scatters inside the crystal is emitted again in a mode of the whole spectrum, so the modes
    share one temperature field. ray_tracing.PUBLISHED restores the model of the papers for the conductivity.

    :arg
        pores: PoreLattice, PoreCell or PoreRows
            Resolved pores in a lattice, resolved pores at any places and membranes, see pore_cell.py, or rows of scatterers in
            a mean-field model. Lengths in m
        spectrum: PhononSpectrum
            From load_phono3py or load_silicon. "spectrum.gray()" has one mean free path for all phonons
        time: array_like
            Correlation times, evenly spaced from 0 [s], shape (n,). Default: no auto-correlation, which takes longer and has
            more noise than the conductivity
        num_phonons: int
            Number of phonons for each Knudsen number of the table
        acf_phonons: int
            Number of phonons for the auto-correlation
        rng: None, int or np.random.Generator
            Generator or its seed
        roughness: float
            Rms roughness eta of the pores [m]. Each phonon is then reflected like by a mirror with its own probability
            exp(-4 k^2 eta^2 cos^2(theta)), else diffusely, see rough_surface.py. The spectrum must have wave numbers, and the
            tracing takes 12 times as long. Default: every collision is diffuse, or as "options" say
        options:
            For pore_suppression_table (specularity, thermalization, ...) or suppression_table (emission, ...). "kn" sets the
            Knudsen numbers of the table. Default: those of the table that the spectrum needs, or for a single mean free path
            exactly its own
    :returns
        result: TransportResult
    """

    rng = np.random.default_rng(rng)
    published = not options.get("re_emission", True)
    if time is not None and published:
        raise ValueError("the auto-correlation here conserves the energy. Use phonon_spectrum.multigray_acf")
    if roughness is not None:
        spectrum_k_eta(spectrum, roughness)  # Raises an error before the long part if something is missing
        if published:
            raise ValueError("a roughness needs re_emission=True and the cosine law")
    if "kn" not in options:
        options["kn"] = _knudsen_numbers(spectrum, pores.spacing)
    if published:
        options.setdefault("correlation", False)
    resolved = isinstance(pores, (PoreLattice, PoreCell))

    def trace(**surface):
        if resolved:
            return pore_suppression_table(pores, num_phonons=num_phonons, rng=rng, **options, **surface)
        return suppression_table(pores.mode, pores.alpha, num_phonons=num_phonons, rng=rng, **options, **surface)

    table = trace() if roughness is None else roughness_table(lambda k_eta: trace(k_eta=k_eta))
    kappa, kappa_se = multigray_conductivity(spectrum, table, pores.spacing, roughness)
    result = TransportResult(spectrum, pores.spacing, table, kappa, kappa_se, roughness=roughness)
    if time is None:
        return result

    names = ("emission", "second_collision", *(("specularity", "thermalization") if resolved else ()))
    options = {name: options[name] for name in names if name in options}
    if resolved:
        options.pop("second_collision", None)  # Resolved pores have all collisions
        acf, acf_se = pore_spectrum_acf(spectrum, pores, time, acf_phonons, rng=rng, roughness=roughness, **options)
    else:
        acf, acf_se = spectrum_acf(spectrum, pores.mode, pores.alpha, pores.spacing, time, acf_phonons, rng=rng,
                                   roughness=roughness, **options)
    return replace(result, time=np.asarray(time, dtype=float), acf=acf, acf_se=acf_se)


def _knudsen_numbers(spectrum: PhononSpectrum, spacing: float) -> np.ndarray:

    """
    Knudsen numbers for a table, 8 for each factor of 10 [unit-less]

    They cover the modes that carry all but 0.1 % of the heat in the bulk on either side, as far as they lie between 0.01 and
    100. Beyond that the table is extrapolated with the right limits, and flights get expensive.
    """

    if not spacing > 0:
        raise ValueError(f"spacing must be positive, not {spacing}")
    carries = spectrum.kappa > 0
    if not carries.any():
        raise ValueError("this spectrum carries no heat")
    kn, kappa = spectrum.mean_free_path[carries]/spacing, spectrum.kappa[carries]
    if np.ptp(kn) < 1e-9*kn[0]:
        return kn[:1]
    order = np.argsort(kn)
    share = np.cumsum(kappa[order])/kappa.sum()
    low, high = np.log10(np.clip(kn[order][np.searchsorted(share, (1e-3, 1 - 1e-3))], 0.01, 100))
    return 10**(np.arange(np.floor(8*low), np.ceil(8*high) + 1)/8)
