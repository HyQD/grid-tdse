"""Propagate a vibrating diatomic ion along a fixed laboratory z axis.

The small default problem demonstrates the serial Davidson and TDSE workflow.
Optional clamped spacings use the same electronic grid, pulse, and reduced mass.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from grid_lib.spherical_coordinates import CubicCAP, RadialCosineMask

from grid_tdse.spherical.one_radial import (
    OneElectronDiatomicHamiltonian,
    OneElectronDiatomicSystem,
    OneElectronDiatomicTDSE,
    diagonalize_fixed_m,
)
from grid_tdse.spherical.two_radial import (
    FEMDVRGridSpec,
    FixedAxisDiatomicIonSpec,
    NonBornOppenheimerDiatomicIonGroundState,
    NonBornOppenheimerDiatomicIonTDSE,
)


ELECTRONIC_NODES = (0.0, 1.0, 2.0, 4.0, 8.0, 12.0)
INTERNUCLEAR_NODES = (0.0, 1.0, 2.0, 4.0, 8.0)
POINTS_PER_ELEMENT = 5
ABSORBER_ONSET = 0.8
CUBIC_STRENGTH = 1.0e-4
MASK_EXPONENT = 4
ABSORBERS = ("none", "cosine", "cubic")


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=("H2+", "HD+", "D2+"), default="H2+")
    parser.add_argument("--gauge", choices=("length", "velocity"), default="length")
    parser.add_argument("--l-max", type=int, default=4)
    parser.add_argument(
        "--duration", type=float, default=8.0, help="Pulse duration (a.u.)"
    )
    parser.add_argument(
        "--peak-vector-potential", type=float, default=0.05,
        help="Peak of the sine-square vector potential (a.u.)",
    )
    parser.add_argument("--time-step", type=float, default=0.125)
    parser.add_argument(
        "--coulomb-method", choices=("poisson", "analytic"), default="poisson"
    )
    parser.add_argument("--r-absorber", choices=ABSORBERS, default="none")
    parser.add_argument("--R-absorber", choices=ABSORBERS, default="none")
    parser.add_argument("--integrator", choices=("sil", "sia", "crank-nicolson"))
    parser.add_argument(
        "--sample-interval", type=int, default=4,
        help="Accepted steps between radial marginal samples",
    )
    parser.add_argument(
        "--clamped-R", type=float, nargs="+", default=(), metavar="BOHR",
        help="Also propagate independent clamped ground states at these spacings",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.l_max < 0:
        parser.error("--l-max must be nonnegative")
    if args.sample_interval < 1:
        parser.error("--sample-interval must be positive")
    for name in ("duration", "peak_vector_potential", "time_step"):
        value = getattr(args, name)
        if not np.isfinite(value) or value <= 0.0:
            parser.error(f"--{name.replace('_', '-')} must be positive and finite")
    if any(not np.isfinite(R) or R <= 0.0 for R in args.clamped_R):
        parser.error("--clamped-R requires positive finite spacings")

    has_cap = "cubic" in (args.r_absorber, args.R_absorber)
    if args.integrator is None:
        args.integrator = "sia" if has_cap else "sil"
    if args.integrator == "sil" and has_cap:
        parser.error("a CAP requires --integrator sia or crank-nicolson")
    return args


def pulse_profiles(duration, peak):
    """Return the matched electric field and vector potential callables."""

    angular_factor = np.pi / duration

    def electric_field(time):
        if 0.0 < time < duration:
            return -peak * angular_factor * np.sin(2.0 * angular_factor * time)
        return 0.0

    def vector_potential(time):
        if 0.0 < time < duration:
            return peak * np.sin(angular_factor * time) ** 2
        return 0.0

    return electric_field, vector_potential


def absorbing_profiles(kind, edge):
    """Return one (mask, CAP) pair on the coordinate's outer layer."""

    onset = ABSORBER_ONSET * edge
    if kind == "cosine":
        return RadialCosineMask(r0=onset, n=MASK_EXPONENT), None
    if kind == "cubic":
        return None, CubicCAP(alpha=ABSORBER_ONSET, eta=CUBIC_STRENGTH)
    return None, None


def radial_grid(nodes):
    return FEMDVRGridSpec(nodes, [POINTS_PER_ELEMENT] * (len(nodes) - 1))


def clamped_system(parameters, R):
    return OneElectronDiatomicSystem.from_nuclear_positions(
        parameters.reference_charge,
        parameters.partner_charge,
        (0.0, 0.0, parameters.reference_center_scale * R),
        (0.0, 0.0, parameters.partner_center_scale * R),
        particle_mass=parameters.electronic_reduced_mass,
        name=parameters.name,
    )


def electronic_grid_for(systems):
    """Use a common grid whose internal boundaries include the source radii."""

    nodes = list(ELECTRONIC_NODES)
    tolerance = 64.0 * np.finfo(float).eps
    for system in systems:
        for position in system.nuclear_positions:
            radius = abs(position[2])
            if radius >= nodes[-1] - tolerance * nodes[-1]:
                raise ValueError(
                    "clamped nuclear radii must lie inside the electronic box"
                )
            if not np.any(
                np.isclose(radius, nodes, atol=tolerance * nodes[-1], rtol=tolerance)
            ):
                nodes.insert(-1, radius)
    return radial_grid(sorted(nodes))


def clamped_trajectory(
    system, parameters, electronic_grid, pulse, propagation, mask, cap
):
    basis = {
        "nodes": electronic_grid.nodes,
        "n_points": electronic_grid.n_points,
        "l_max": propagation["l_max"],
        "m_max": 0,
        "nuclear_L_max": 2 * propagation["l_max"],
        "nuclear_M_max": 0,
        "nuclear_method": propagation["radial_coulomb_method"],
    }
    hamiltonian = OneElectronDiatomicHamiltonian(system, **basis)
    ground = diagonalize_fixed_m(hamiltonian, m=0)
    # Keep the physical Coulomb charge and match the Jacobi field coupling.
    scale = parameters.electronic_reduced_charge / system.electron_charge
    dynamics = OneElectronDiatomicTDSE(
        system,
        **basis,
        m=0,
        initial_state=ground.orbital,
        fields=lambda time: scale * pulse(time),
        field_gauge=propagation["field_gauge"],
        integrator=propagation["integrator"],
        time_step=propagation["time_step"],
        final_time=propagation["final_time"],
        progress_interval=None,
        radial_probability_interval=None,
        mask=mask,
        cap=cap,
    )
    result = dynamics.run(progress=False)
    return ground.total_energy, result.norm_history, (
        scale * result.samples["induced_dipole_numerator"]
    )


def main():
    args = parse_arguments()
    label = args.system.replace("+", "p")
    directory = args.output_dir or Path(f"fixed-axis-{label}-{args.gauge}")
    directory.mkdir(parents=True, exist_ok=True)
    trajectory_path = directory / "trajectory.npz"
    state_path = directory / "final_state.npz"
    for path in (trajectory_path, state_path):
        if path.exists() and not args.overwrite:
            raise FileExistsError(
                f"{path} already exists. Pass --overwrite to replace it."
            )

    internuclear_grid = radial_grid(INTERNUCLEAR_NODES)
    specification = FixedAxisDiatomicIonSpec(
        args.system, radial_grid(ELECTRONIC_NODES), internuclear_grid
    )
    parameters = specification.parameters
    systems = [clamped_system(parameters, R) for R in args.clamped_R]
    electronic_grid = electronic_grid_for(systems)
    model = {
        "electronic_grid": electronic_grid,
        "internuclear_grid": internuclear_grid,
        "l_max": args.l_max,
        "radial_coulomb_method": args.coulomb_method,
        "progress_interval": None,
    }
    ground = NonBornOppenheimerDiatomicIonGroundState(
        args.system, nuclear_motion="fixed_axis", **model
    ).solve()
    if not ground.converged:
        raise RuntimeError(
            f"Davidson did not converge. Residual {ground.residual_norm:.3e}"
        )

    electric_field, vector_potential = pulse_profiles(
        args.duration, args.peak_vector_potential
    )
    pulse = electric_field if args.gauge == "length" else vector_potential
    mask_r, cap_r = absorbing_profiles(args.r_absorber, electronic_grid.nodes[-1])
    mask_R, cap_R = absorbing_profiles(args.R_absorber, internuclear_grid.nodes[-1])
    propagation = {
        **model,
        "field_gauge": args.gauge,
        "integrator": args.integrator,
        "time_step": args.time_step,
        "final_time": args.duration,
    }
    tdse = NonBornOppenheimerDiatomicIonTDSE(
        args.system,
        nuclear_motion="fixed_axis",
        initial_state=ground,
        fields=pulse,
        mask_r=mask_r,
        mask_R=mask_R,
        cap_r=cap_r,
        cap_R=cap_R,
        radial_probability_interval=args.sample_interval,
        final_state_path=state_path,
        final_state_overwrite=args.overwrite,
        **propagation,
    )
    result = tdse.run(progress=False)
    representation = tdse.representation
    metadata = {
        "model": representation.specification.to_metadata(),
        "ground_state_energy": ground.energy,
        "ground_state_residual": ground.residual_norm,
        "ground_state_iterations": ground.iterations,
        "gauge": args.gauge,
        "integrator": tdse.propagator.integrator_metadata,
        "time_step": result.time_step,
        "pulse_duration": args.duration,
        "peak_vector_potential": args.peak_vector_potential,
        "radial_sample_interval": args.sample_interval,
        "absorbers": tdse.absorbing_boundaries.metadata,
    }
    comparison = {}
    if systems:
        energies, norms, dipoles = zip(*(
            clamped_trajectory(
                system, parameters, electronic_grid, pulse, propagation, mask_r, cap_r
            )
            for system in systems
        ))
        comparison = {
            "clamped_R": args.clamped_R,
            "clamped_ground_state_energy": energies,
            "clamped_norm": np.asarray(norms),
            "clamped_induced_dipole_numerator": np.asarray(dipoles),
        }

    times = result.times
    with trajectory_path.open("wb" if args.overwrite else "xb") as stream:
        np.savez_compressed(
            stream,
            metadata_json=json.dumps(metadata, sort_keys=True),
            times=times,
            electric_field=[electric_field(time) for time in times],
            vector_potential=[vector_potential(time) for time in times],
            norm=result.norm_history,
            energy_numerator=result.energy_numerator,
            electronic_dipole_numerator=result.electronic_dipole_numerator,
            total_dipole_numerator=result.total_dipole_numerator,
            induced_dipole_numerator=result.induced_dipole_numerator,
            radial_density_times=result.radial_density_times,
            radial_density_steps=result.sample_steps("radial_marginals"),
            r=representation.grid1.r,
            R=representation.grid2.r,
            r_weights=representation.grid1.weights,
            R_weights=representation.grid2.weights,
            P_r=result.radial_density_r,
            P_R=result.radial_density_R,
            **comparison,
        )
    print(f"{args.system} | {args.gauge} gauge | {args.integrator}")
    print(
        f"Davidson energy {ground.energy:.12f} Eh, "
        f"residual {ground.residual_norm:.3e}"
    )
    print(f"{result.n_steps} steps, dt={result.time_step:.8g} a.u.")
    print(f"Final norm {result.norm:.12f}")
    print(f"Saved {trajectory_path} and {state_path}")


if __name__ == "__main__":
    main()
