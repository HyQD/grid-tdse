import json

import pytest

from grid_tdse.spherical.two_radial import (
    FEMDVRGridSpec,
    FixedAxisDiatomicIonSpec,
    RadialSincDVRGridSpec,
)


ELECTRONIC_GRID = FEMDVRGridSpec([0, 2, 8], [5, 7])
INTERNUCLEAR_GRID = FEMDVRGridSpec([0, 1, 4], [6, 8])


@pytest.mark.parametrize(
    ("system", "canonical", "nuclei", "lambdas"),
    [
        ("h2p", "H2+", ("proton", "proton"), (0, 2, 4)),
        ("HD+", "HD+", ("deuteron", "proton"), (0, 1, 2, 3, 4)),
        ("d2+", "D2+", ("deuteron", "deuteron"), (0, 2, 4)),
    ],
)
def test_fixed_axis_model_uses_jacobi_geometry_and_axial_channels(
    system, canonical, nuclei, lambdas
):
    spec = FixedAxisDiatomicIonSpec(
        system, ELECTRONIC_GRID, INTERNUCLEAR_GRID, codata_set="2018"
    )
    parameters = spec.parameters

    assert spec.system == canonical
    assert parameters.particles == (*nuclei, "electron")
    assert parameters.codata_set == "2018"
    assert spec.axis == (0.0, 0.0, 1.0)
    assert spec.electronic_grid is ELECTRONIC_GRID
    assert spec.internuclear_grid is INTERNUCLEAR_GRID
    assert spec.electronic_basis.states == ((0, 0), (1, 0), (2, 0))
    assert spec.multipoles.components == tuple((value, 0) for value in lambdas)
    assert (
        parameters.partner_center_scale - parameters.reference_center_scale
    ) == pytest.approx(1.0)
    assert (
        parameters.reference_mass * parameters.reference_center_scale
        + parameters.partner_mass * parameters.partner_center_scale
    ) == pytest.approx(0.0, abs=1.0e-12)
    if canonical == "HD+":
        assert -0.5 < parameters.reference_center_scale < 0
        assert 0.5 < parameters.partner_center_scale < 1
        assert parameters.internuclear_reduced_charge > 0
    else:
        assert parameters.reference_center_scale == -0.5
        assert parameters.partner_center_scale == 0.5
        assert parameters.internuclear_reduced_charge == 0


def test_fixed_axis_model_metadata_records_orientation_and_resolved_cutoff():
    spec = FixedAxisDiatomicIonSpec(
        "hdp", ELECTRONIC_GRID, INTERNUCLEAR_GRID, l_max=2, lambda_max=3
    )
    metadata = spec.to_metadata()

    assert json.loads(json.dumps(metadata, allow_nan=False)) == metadata
    assert metadata["nuclear_motion"] == "fixed_axis"
    assert metadata["axis"] == [0, 0, 1]
    assert metadata["internuclear_coordinate"] == "physical_separation"
    assert metadata["parameters"]["particles"] == ["deuteron", "proton", "electron"]
    assert metadata["internuclear_grid"]["nodes"] == [0, 1, 4]
    assert metadata["electronic_channels"] == [[0, 0], [1, 0], [2, 0]]
    assert metadata["lambda_max"] == 3
    assert metadata["mu_max"] == 0
    assert metadata["lambdas"] == [0, 1, 2, 3]


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({"m": 1}, ValueError, "m=0"),
        ({"m": False}, TypeError, "m must be"),
        ({"l_max": -1}, ValueError, "l_max"),
        ({"lambda_max": 5}, ValueError, "lambda_max"),
    ],
)
def test_fixed_axis_model_rejects_unsupported_channels(options, error, message):
    with pytest.raises(error, match=message):
        FixedAxisDiatomicIonSpec("H2+", ELECTRONIC_GRID, INTERNUCLEAR_GRID, **options)


def test_fixed_axis_model_requires_femdvr_for_both_radial_coordinates():
    sinc = RadialSincDVRGridSpec(r_max=5, n_points=10)
    with pytest.raises(TypeError, match="electronic_grid"):
        FixedAxisDiatomicIonSpec("H2+", sinc, INTERNUCLEAR_GRID)
    with pytest.raises(TypeError, match="internuclear_grid"):
        FixedAxisDiatomicIonSpec("H2+", ELECTRONIC_GRID, sinc)
