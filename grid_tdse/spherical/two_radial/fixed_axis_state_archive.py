"""Self-describing final states for fixed-axis diatomic propagation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np

from grid_tdse.real_time import (
    RealTimeStateSnapshot,
    load_real_time_snapshot,
    real_time_state_data_id,
    save_real_time_snapshot,
)

from .fixed_axis import FixedAxisDiatomicIonSystem
from .observables import validated_state
from .state_archive import _representation_id


def fixed_axis_compatibility_metadata(
    representation: FixedAxisDiatomicIonSystem,
) -> dict[str, Any]:
    """Describe a fixed-axis state independently of its propagation stage."""

    if not isinstance(representation, FixedAxisDiatomicIonSystem):
        raise TypeError("representation must be a FixedAxisDiatomicIonSystem")
    model = representation.specification.to_metadata()
    parameters = model.pop("parameters")
    physical_state = {
        "system_family": "non_bo_diatomic_ion",
        "system": parameters["name"],
        "nuclear_motion": model["nuclear_motion"],
        "axis": model["axis"],
        "parameters": parameters,
    }
    model.update(
        electronic_channels=[
            list(channel) for channel in representation.electronic_basis.states
        ],
        electronic_parity=representation.electronic_basis.coordinate_parity,
        radial_coulomb_representation=representation.radial_multipoles.representation,
    )
    realized_grids = {
        "radial_points1": representation.grid1.r,
        "radial_weights1": representation.grid1.weights,
        "radial_points2": representation.grid2.r,
        "radial_weights2": representation.grid2.weights,
    }
    return {
        "physical_state": physical_state,
        "representation": model,
        "representation_id": _representation_id(model, realized_grids),
        "state_shape": list(representation.psi_shape),
    }


@dataclass(frozen=True)
class FixedAxisDiatomicIonState:
    """A saved fixed-axis state with its stage and representation metadata."""

    snapshot: RealTimeStateSnapshot

    def __post_init__(self) -> None:
        if not isinstance(self.snapshot, RealTimeStateSnapshot):
            raise TypeError("snapshot must be a RealTimeStateSnapshot")
        compatibility = self.snapshot.compatibility
        for name in ("physical_state", "representation"):
            section = compatibility.get(name)
            if (
                not isinstance(section, Mapping)
                or section.get("nuclear_motion") != "fixed_axis"
            ):
                raise ValueError(
                    "snapshot does not contain a fixed-axis diatomic state"
                )
        if compatibility.get("state_shape") != list(self.state.shape):
            raise ValueError(
                "fixed-axis snapshot state shape does not match its metadata"
            )

    @property
    def state(self) -> np.ndarray:
        """Return the stored read-only wavefunction."""

        return self.snapshot.state

    def state_copy(self) -> np.ndarray:
        """Return a writable copy of the stored wavefunction."""

        return self.snapshot.state_copy()

    def validate_representation(
        self, representation: FixedAxisDiatomicIonSystem
    ) -> None:
        """Require the physical model and realized representation to match."""

        self.snapshot.validate_compatibility(
            fixed_axis_compatibility_metadata(representation)
        )

    def state_for(self, representation: FixedAxisDiatomicIonSystem) -> np.ndarray:
        """Return a copy only for an exactly compatible fixed-axis representation."""

        self.validate_representation(representation)
        return self.state_copy()


def save_fixed_axis_diatomic_state(
    path: str | PathLike[str],
    representation: FixedAxisDiatomicIonSystem,
    state: np.ndarray,
    *,
    time: float = 0.0,
    accepted_step: int = 0,
    dynamics: Mapping[str, Any] | None = None,
    integrator: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
    parent_state_data_id: str | None = None,
    overwrite: bool = False,
) -> Path:
    """Atomically save a fixed-axis state at the specified path."""

    compatibility = fixed_axis_compatibility_metadata(representation)
    values = validated_state(representation._system, state)
    snapshot = RealTimeStateSnapshot(
        state=values,
        accepted_step=accepted_step,
        time=time,
        norm=float(representation.inner_product(values, values).real),
        compatibility=compatibility,
        dynamics={} if dynamics is None else dict(dynamics),
        integrator={} if integrator is None else dict(integrator),
        metadata={} if metadata is None else dict(metadata),
        parent_state_data_id=(
            real_time_state_data_id(values)
            if parent_state_data_id is None
            else parent_state_data_id
        ),
    )
    return save_real_time_snapshot(path, snapshot, overwrite=overwrite)


def load_fixed_axis_diatomic_state(
    path: str | PathLike[str],
) -> FixedAxisDiatomicIonState:
    """Load a checksum-verified fixed-axis state and validate its model tag."""

    return FixedAxisDiatomicIonState(load_real_time_snapshot(path))
