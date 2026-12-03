"""Telnov-2014-style fixed-nuclei H2+ propagation at R=2 bohr.

This example follows the fixed-nuclei calculation underlying Fig. 4 of
Telnov et al., Phys. Rev. A 90, 063412 (2014), as closely as the current
finite-element prolate implementation permits.  It uses a ten-cycle,
800-nm sine-square pulse at 2e14 W/cm^2, 4096 steps per optical cycle,
an 88-by-24 active FEM grid, and the second-order field-free energy-
representation split operator with an electronic-energy cutoff of 10 hartree.

The reference specifies an absorber between 23 and 43 bohr but not its
functional form.  This example therefore uses the explicitly documented
grid-tdse cubic CAP over the same interval.  The carrier-envelope phase is
also not reported by the reference and is set to zero here.

One length-gauge propagation samples the unnormalized dipole and axial
momentum. Postprocessing produces length- and momentum-form HHG spectra
from the same trajectory, using both an unwindowed transform and a Hann
window. The momentum form serves as a comparison diagnostic. The CAP adds
a dipole-loss term to the time derivative of the dipole, and a finite-time
Fourier transform introduces endpoint or window-derivative terms. All
quantities are in atomic units unless stated otherwise.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from electromagnetic_fields import SineSquareLaser
from matter_field_params import wavelength_nm_to_omega_au
from scipy.constants import physical_constants

from grid_tdse.prolate_spheroidal import (
    OneElectronDiatomicSystem,
    ProlateSpheroidalAbsorbingBoundaries,
    ProlateSpheroidalCubicCAP,
    ProlateSpheroidalDynamicsObservables,
    ProlateSpheroidalFixedMSpectralSplitOperator,
    ProlateSpheroidalFixedMTimeDependentHamiltonian,
    ProlateSpheroidalOneElectronHamiltonian,
    windowed_positive_frequency_spectrum,
)
from grid_tdse.real_time import RealTimePropagator


REFERENCE = "Telnov et al., Phys. Rev. A 90, 063412 (2014)"
INTENSITY_W_CM2 = 2.0e14
INTENSITY_PER_FIELD_SQUARED = 3.5094452e16
FIELD_STRENGTH = np.sqrt(INTENSITY_W_CM2 / INTENSITY_PER_FIELD_SQUARED)
WAVELENGTH_NM = 800.0
CODATA_SET = "2018"
N_CYCLES = 10.0
STEPS_PER_CYCLE = 4096
PHASE = 0.0
ENERGY_CUTOFF = 10.0
ABSORBER_ONSET = 23.0
BOX_MAXIMUM = 43.0
CAP_ETA = 1.0
SPEED_OF_LIGHT_AU = physical_constants[
    "inverse fine-structure constant"
][0]

# Eleven 9-point right-Radau FEM elements give 89 assembled xi nodes.  The
# outer Dirichlet condition removes the last node, leaving the reference's
# 88 active xi values.  The eta discretization has 24 active values.
XI_BOUNDARIES = np.array(
    [1.0, 2.0, 6.0, 10.0, 14.0, 18.0, 22.0, 26.0, 30.0, 34.0, 38.0, 43.0]
)
XI_POINTS_PER_ELEMENT = 9
ETA_DEGREE = 24


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cycles",
        type=float,
        default=N_CYCLES,
        help="pulse duration in optical cycles (default: 10)",
    )
    parser.add_argument(
        "--steps-per-cycle",
        type=int,
        default=STEPS_PER_CYCLE,
        help="uniform propagation steps per optical cycle (default: 4096)",
    )
    parser.add_argument(
        "--cap-eta",
        type=float,
        default=CAP_ETA,
        help="cubic-CAP strength; the reference does not report this value",
    )
    parser.add_argument(
        "--progress-interval",
        type=int,
        default=STEPS_PER_CYCLE,
    )
    parser.add_argument(
        "--maximum-harmonic",
        type=float,
        default=58.0,
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path("output/telnov_2014_h2plus_r2_prolate_fem"),
    )
    return parser.parse_args()


def build_problem(cap_eta):
    system = OneElectronDiatomicSystem(
        nuclear_charge1=1.0,
        nuclear_charge2=1.0,
        half_bond_length=1.0,
        particle_mass=1.0,
        name="H2+",
    )
    hamiltonian = ProlateSpheroidalOneElectronHamiltonian(
        system,
        xi_boundaries=XI_BOUNDARIES,
        xi_points_per_element=XI_POINTS_PER_ELEMENT,
        eta_degree=ETA_DEGREE,
        m_max=0,
    )
    boundaries = ProlateSpheroidalAbsorbingBoundaries(
        hamiltonian.representation,
        cap=ProlateSpheroidalCubicCAP(
            alpha=ABSORBER_ONSET / BOX_MAXIMUM,
            eta=cap_eta,
        ),
    )
    return hamiltonian, boundaries


def dipole_velocity_sampler(hamiltonian):
    """Sample the unnormalized charge-weighted axial momentum divided by mass."""

    charge_over_mass = (
        hamiltonian.system.electron_charge
        / hamiltonian.system.particle_mass
    )

    def sample(state, time=None):
        del time
        momentum_state = hamiltonian.apply_pz_fixed_m(state, m=0)
        momentum = hamiltonian.inner_product(
            state,
            momentum_state,
            m=0,
        )
        tolerance = 1.0e-10 * max(1.0, abs(momentum.real))
        if abs(momentum.imag) > tolerance:
            raise ValueError("axial momentum has a significant imaginary part")
        return charge_over_mass * float(momentum.real)

    return sample


def hhg_forms(times, dipole, dipole_velocity, omega):
    """Return unwindowed and Hann-windowed length/velocity spectra."""

    prefactor = 2.0 / (3.0 * np.pi * SPEED_OF_LIGHT_AU**3)
    spectra = {}
    for window in ("none", "hann"):
        length_transform = windowed_positive_frequency_spectrum(
            times,
            dipole,
            window=window,
            remove_initial=True,
        )
        velocity_transform = windowed_positive_frequency_spectrum(
            times,
            dipole_velocity,
            window=window,
            remove_initial=True,
        )
        np.testing.assert_allclose(
            length_transform.angular_frequencies,
            velocity_transform.angular_frequencies,
            rtol=0.0,
            atol=0.0,
        )
        frequencies = length_transform.angular_frequencies
        spectra[window] = {
            "angular_frequency": frequencies,
            "harmonic_order": frequencies / omega,
            "length": (
                prefactor
                * frequencies**4
                * np.abs(length_transform.transform) ** 2
            ),
            "velocity": (
                prefactor
                * frequencies**2
                * np.abs(velocity_transform.transform) ** 2
            ),
        }
    return spectra


def classical_cutoff(electronic_energy, omega):
    ionization_potential = -float(electronic_energy)
    ponderomotive_energy = FIELD_STRENGTH**2 / (4.0 * omega**2)
    energy = ionization_potential + 3.17 * ponderomotive_energy
    return {
        "ionization_potential": ionization_potential,
        "ponderomotive_energy": ponderomotive_energy,
        "cutoff_energy": energy,
        "cutoff_harmonic_order": energy / omega,
    }


def plot_spectra(destination, spectra, maximum_harmonic, cutoff):
    figure, axes = plt.subplots(2, 1, figsize=(10.5, 7.4), sharex=True)
    floor = np.finfo(float).tiny
    for axis, window in zip(axes, ("none", "hann"), strict=True):
        values = spectra[window]
        selected = (
            (values["harmonic_order"] > 0.0)
            & (values["harmonic_order"] <= maximum_harmonic)
        )
        axis.semilogy(
            values["harmonic_order"][selected],
            np.maximum(values["length"][selected], floor),
            label="length form",
        )
        axis.semilogy(
            values["harmonic_order"][selected],
            np.maximum(values["velocity"][selected], floor),
            linestyle="--",
            label="velocity form",
        )
        axis.axvline(
            cutoff["cutoff_harmonic_order"],
            color="tab:red",
            linestyle=":",
            linewidth=1.2,
            label=(
                r"$I_p+3.17U_p$ "
                f"(H{cutoff['cutoff_harmonic_order']:.1f})"
            ),
        )
        title = "No Fourier window" if window == "none" else "Hann window"
        axis.set_title(title)
        axis.set_ylabel(r"$S(\omega)$ (a.u.)")
        axis.set_ylim(1.0e-17, 1.0e-7)
        axis.set_yticks((1.0e-16, 1.0e-14, 1.0e-12, 1.0e-10, 1.0e-8))
        axis.grid(alpha=0.25)
        axis.legend(loc="best")
    axes[-1].set_xlim(0.0, maximum_harmonic)
    axes[-1].set_xticks(
        np.arange(1.0, maximum_harmonic + np.finfo(float).eps, 2.0)
    )
    axes[-1].set_xlabel("Harmonic order")
    figure.suptitle(
        r"Fixed-nuclei H$_2^+$, $R=2a_0$, 800 nm, "
        r"$2\times10^{14}$ W/cm$^2$"
    )
    figure.tight_layout()
    figure.savefig(destination)
    plt.close(figure)


def main():
    arguments = parse_arguments()
    if arguments.cycles <= 0.0:
        raise ValueError("cycles must be positive")
    if arguments.steps_per_cycle <= 0:
        raise ValueError("steps-per-cycle must be positive")
    if arguments.progress_interval <= 0:
        raise ValueError("progress-interval must be positive")

    output_directory = arguments.output_directory
    output_directory.mkdir(parents=True, exist_ok=True)
    archive_path = output_directory / "trajectory_and_spectra.npz"
    summary_path = output_directory / "summary.json"
    plot_path = output_directory / "hhg_length_velocity.pdf"
    png_path = output_directory / "hhg_length_velocity.png"

    omega = wavelength_nm_to_omega_au(
        WAVELENGTH_NM,
        codata_set=CODATA_SET,
    )
    optical_period = 2.0 * np.pi / omega
    pulse = SineSquareLaser(
        E0=FIELD_STRENGTH,
        omega=omega,
        ncycles=arguments.cycles,
        gauge="length",
        phase=PHASE,
        t0=0.0,
    )
    hamiltonian, absorbing_boundaries = build_problem(arguments.cap_eta)
    action = ProlateSpheroidalFixedMTimeDependentHamiltonian(
        hamiltonian,
        m=0,
        fields=pulse,
        field_gauge="length",
        absorbing_boundaries=absorbing_boundaries,
    )

    setup_started = perf_counter()
    spectral_split = ProlateSpheroidalFixedMSpectralSplitOperator(
        action,
        energy_cutoff=ENERGY_CUTOFF,
    )
    setup_wall_time = perf_counter() - setup_started
    symmetric_ground_state = spectral_split.symmetric_eigenvectors[
        :, 0
    ].reshape(hamiltonian.fixed_m_shape(0))
    ground_state = hamiltonian.from_symmetric_fixed_m(
        symmetric_ground_state,
        m=0,
    )
    ground_norm = hamiltonian.inner_product(ground_state, ground_state, m=0)
    ground_state = ground_state / np.sqrt(ground_norm.real)
    ground_electronic_energy = float(spectral_split.electronic_energies[0])
    ground_total_energy = (
        ground_electronic_energy
        + hamiltonian.system.nuclear_repulsion_energy
    )

    observables = ProlateSpheroidalDynamicsObservables(
        hamiltonian,
        m=0,
        absorbing_boundaries=absorbing_boundaries,
        reference_states={"ground": ground_state},
    )
    samplers = {
        **observables.samplers,
        "electronic_dipole_velocity_numerator": dipole_velocity_sampler(
            hamiltonian
        ),
    }
    propagator = RealTimePropagator(
        initial_time=0.0,
        final_time=pulse.tprime,
        time_step=optical_period / arguments.steps_per_cycle,
        integrator=spectral_split,
        progress_interval=arguments.progress_interval,
        progress_bar=False,
    )

    print(f"Reference:                 {REFERENCE}", flush=True)
    print(f"Active state shape:        {hamiltonian.fixed_m_shape(0)}", flush=True)
    print(f"Finite-grid dimension:     {spectral_split.dimension}", flush=True)
    print(
        f"Retained spectral states:  {spectral_split.retained_dimension}",
        flush=True,
    )
    print(f"Ground electronic energy:  {ground_electronic_energy:.12f}", flush=True)
    print(f"Ground total energy:       {ground_total_energy:.12f}", flush=True)
    print(f"Pulse duration:            {pulse.tprime:.12f}", flush=True)
    print(f"Time step:                 {propagator.time_step:.12f}", flush=True)
    print(f"Number of steps:           {propagator.n_steps}", flush=True)

    propagation_started = perf_counter()
    result = action.propagate(
        propagator,
        ground_state,
        samplers=samplers,
    )
    propagation_wall_time = perf_counter() - propagation_started

    dipole = result.samples["total_dipole_numerator"]
    dipole_velocity = result.samples[
        "electronic_dipole_velocity_numerator"
    ]
    spectra = hhg_forms(
        result.times,
        dipole,
        dipole_velocity,
        omega,
    )
    cutoff = classical_cutoff(ground_electronic_energy, omega)

    metadata = {
        "reference": REFERENCE,
        "reference_target": "fixed-nuclei result at R=2 in Fig. 4",
        "documented_reference_parameters": {
            "internuclear_distance": 2.0,
            "intensity_w_cm2": INTENSITY_W_CM2,
            "wavelength_nm": WAVELENGTH_NM,
            "cycles": arguments.cycles,
            "steps_per_cycle": arguments.steps_per_cycle,
            "box_maximum": BOX_MAXIMUM,
            "absorber_onset": ABSORBER_ONSET,
            "xi_points": 88,
            "eta_points": 24,
            "energy_cutoff": ENERGY_CUTOFF,
        },
        "assumptions_and_deviations": {
            "carrier_phase": (
                "not reported by the reference; phase=0 was used"
            ),
            "absorber": (
                "the reference gives only the interval 23--43 bohr; "
                "a cubic CAP with eta=" + f"{arguments.cap_eta:g} was used"
            ),
            "xi_discretization": (
                "current 11-element right-Radau FEM with 9 local points; "
                "88 active xi nodes after the outer Dirichlet condition"
            ),
            "particle_mass": (
                "infinite-nuclear-mass clamped-nuclei convention, "
                "electronic mass=1"
            ),
            "spectrum": (
                "length and velocity forms rather than the reference's "
                "direct acceleration form"
            ),
        },
        "field": {
            "type": "SineSquareLaser",
            "gauge": "length",
            "field_strength": FIELD_STRENGTH,
            "angular_frequency": omega,
            "wavelength_nm": WAVELENGTH_NM,
            "codata_set": CODATA_SET,
            "cycles": arguments.cycles,
            "phase": PHASE,
            "duration": pulse.tprime,
        },
        "system_and_grid": hamiltonian.archive_metadata(),
        "xi_boundaries": XI_BOUNDARIES.tolist(),
        "xi_points_per_element": XI_POINTS_PER_ELEMENT,
        "eta_degree": ETA_DEGREE,
        "active_state_shape": list(hamiltonian.fixed_m_shape(0)),
        "absorber": absorbing_boundaries.metadata,
        "propagator": propagator.integrator_metadata,
        "spectral_eigensolver": {
            "maximum_eigenpair_residual": spectral_split.maximum_eigenpair_residual,
        },
        "ground_state": {
            "electronic_energy": ground_electronic_energy,
            "total_energy": ground_total_energy,
        },
        "timing_seconds": {
            "spectral_setup": setup_wall_time,
            "propagation": propagation_wall_time,
            "mean_step": float(np.mean(result.step_wall_times)),
        },
        "final_norm": result.norm,
        "classical_cutoff": cutoff,
        "spectrum_definitions": {
            "length": "2/(3*pi*c**3) * omega**4 * abs(d(omega))**2",
            "velocity": "2/(3*pi*c**3) * omega**2 * abs(v(omega))**2",
            "fourier_transform": (
                "dt * sum_j signal(t_j) * exp(-i*omega*t_j); "
                "the final endpoint is omitted"
            ),
            "windows": ["none", "hann"],
        },
    }

    np.savez_compressed(
        archive_path,
        metadata_json=np.array(json.dumps(metadata, sort_keys=True)),
        times=result.times,
        electric_field=pulse(result.times),
        norm=result.norm_history,
        total_dipole_numerator=dipole,
        electronic_dipole_velocity_numerator=dipole_velocity,
        ground_state_population=result.samples["state_populations"][:, 0],
        absorber_region_probability=(
            result.samples["absorber_region_probability"]
        ),
        cap_norm_loss_rate=result.samples["cap_norm_loss_rate"],
        angular_frequency=spectra["none"]["angular_frequency"],
        harmonic_order=spectra["none"]["harmonic_order"],
        hhg_length_no_window=spectra["none"]["length"],
        hhg_velocity_no_window=spectra["none"]["velocity"],
        hhg_length_hann=spectra["hann"]["length"],
        hhg_velocity_hann=spectra["hann"]["velocity"],
        final_state=result.state,
    )
    summary_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    plot_spectra(
        plot_path,
        spectra,
        arguments.maximum_harmonic,
        cutoff,
    )
    plot_spectra(
        png_path,
        spectra,
        arguments.maximum_harmonic,
        cutoff,
    )

    print(f"Final norm:                {result.norm:.12e}")
    print(f"Spectral setup wall time:  {setup_wall_time:.3f} s")
    print(f"Propagation wall time:     {propagation_wall_time:.3f} s")
    print(f"Archive:                   {archive_path}")
    print(f"Summary:                   {summary_path}")
    print(f"Plot:                      {plot_path}")


if __name__ == "__main__":
    main()
