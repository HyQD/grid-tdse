"""Round-trip and representation checks for fixed-axis state archives."""

import numpy as np
import pytest

from grid_tdse.real_time import (
    RealTimeStateSnapshot,
    real_time_state_data_id,
    save_real_time_snapshot,
)
from grid_tdse.spherical.two_radial import (
    FEMDVRGridSpec,
    FixedAxisDiatomicIonSpec,
    NonBornOppenheimerDiatomicIonTDSE,
    load_two_radial_state,
    save_two_radial_state,
)
from grid_tdse.spherical.two_radial.fixed_axis_state_archive import (
    fixed_axis_compatibility_metadata,
    load_fixed_axis_diatomic_state,
    save_fixed_axis_diatomic_state,
)


ELECTRONIC_GRID = FEMDVRGridSpec([0.0, 2.0, 5.0], [3, 3])
INTERNUCLEAR_GRID = FEMDVRGridSpec([0.0, 1.0, 4.0], [3, 3])


def test_fixed_axis_state_round_trip_checks_physical_and_realized_representation(
    tmp_path,
):
    specification = FixedAxisDiatomicIonSpec(
        "HD+", ELECTRONIC_GRID, INTERNUCLEAR_GRID, l_max=1
    )
    representation = specification.build()
    shape = representation.psi_shape
    state = (0.5 + 1j) * np.arange(np.prod(shape)).reshape(shape)
    path = tmp_path / "final-state.npz"

    saved = save_fixed_axis_diatomic_state(
        path,
        representation,
        state,
        time=1.25,
        accepted_step=5,
        dynamics={"field_gauge": "velocity"},
        metadata={"user": "roundtrip"},
    )
    assert saved == path
    archived = load_fixed_axis_diatomic_state(path)
    np.testing.assert_array_equal(archived.state, state)
    assert not archived.state.flags.writeable
    snapshot = archived.snapshot
    assert snapshot.time == 1.25
    assert snapshot.accepted_step == 5
    assert snapshot.norm == pytest.approx(
        representation.inner_product(state, state).real
    )
    assert snapshot.dynamics == {"field_gauge": "velocity"}
    assert snapshot.metadata == {"user": "roundtrip"}
    assert snapshot.state_data_id == real_time_state_data_id(state)
    assert snapshot.parent_state_data_id == snapshot.state_data_id
    assert snapshot.compatibility == fixed_axis_compatibility_metadata(representation)
    physical_state = snapshot.compatibility["physical_state"]
    assert physical_state["nuclear_motion"] == "fixed_axis"
    assert physical_state["axis"] == [0.0, 0.0, 1.0]
    assert physical_state["parameters"]["particles"] == [
        "deuteron", "proton", "electron"
    ]
    model = snapshot.compatibility["representation"]
    assert model["nuclear_motion"] == "fixed_axis"
    assert model["electronic_channels"] == [[0, 0], [1, 0]]
    assert (
        model["internuclear_grid"] == specification.to_metadata()["internuclear_grid"]
    )
    assert model["radial_coulomb_method"] == "poisson"
    np.testing.assert_array_equal(archived.state_for(representation), state)
    assert archived.state_for(representation).flags.writeable

    different_isotope = FixedAxisDiatomicIonSpec(
        "D2+", ELECTRONIC_GRID, INTERNUCLEAR_GRID, l_max=1
    ).build()
    assert different_isotope.psi_shape == representation.psi_shape
    with pytest.raises(ValueError, match="compatibility metadata"):
        archived.state_for(different_isotope)

    with pytest.raises(FileExistsError):
        save_fixed_axis_diatomic_state(path, representation, state)


def test_state_archives_reject_cross_model_loading_for_equal_array_shapes(tmp_path):
    fixed = FixedAxisDiatomicIonSpec(
        "HD+", ELECTRONIC_GRID, INTERNUCLEAR_GRID, l_max=0
    ).build()
    state = np.ones(fixed.psi_shape, dtype=complex)
    rotating = NonBornOppenheimerDiatomicIonTDSE(
        "HD+",
        electronic_grid=ELECTRONIC_GRID,
        internuclear_grid=INTERNUCLEAR_GRID,
        l_max=0,
        pair_exchange_parity=None,
        initial_state=state,
        final_time=0.1,
        time_step=0.1,
        progress_interval=None,
    )
    assert rotating.representation.psi_shape == fixed.psi_shape

    fixed_path = save_fixed_axis_diatomic_state(tmp_path / "fixed.npz", fixed, state)
    with pytest.raises(ValueError, match="missing required arrays"):
        load_two_radial_state(fixed_path)

    rotating_path = save_two_radial_state(
        tmp_path / "rotating.npz",
        state,
        rotating.representation,
        physical_state=rotating.compatibility_metadata["physical_state"],
    )
    with pytest.raises(ValueError, match="not a grid-tdse real-time snapshot"):
        load_fixed_axis_diatomic_state(rotating_path)

    snapshot = RealTimeStateSnapshot(
        state=state,
        accepted_step=0,
        time=0.0,
        norm=1.0,
        compatibility=rotating.compatibility_metadata,
        dynamics={},
        integrator={},
        metadata={},
        parent_state_data_id=real_time_state_data_id(state),
    )
    snapshot_path = save_real_time_snapshot(
        tmp_path / "rotating-snapshot.npz", snapshot
    )
    with pytest.raises(ValueError, match="does not contain a fixed-axis"):
        load_fixed_axis_diatomic_state(snapshot_path)


def test_state_archive_records_realized_parity_reduced_channels():
    specification = FixedAxisDiatomicIonSpec(
        "H2+", ELECTRONIC_GRID, INTERNUCLEAR_GRID, l_max=2
    )
    full = fixed_axis_compatibility_metadata(specification.build())
    even = fixed_axis_compatibility_metadata(specification.build(electronic_parity=1))
    assert full["representation_id"] != even["representation_id"]
    assert even["representation"]["electronic_parity"] == 1
    assert even["representation"]["electronic_channels"] == [[0, 0], [2, 0]]
