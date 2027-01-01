"""Mechanism contracts on small inputs, independent of baked performances."""

from types import SimpleNamespace

import numpy as np

from formlab import bake, clearance, joints, kinematics, pawl, stroke


def test_link_basis_is_a_rotation():
    # A leaning link must rotate its mesh without mirroring or stretching it.
    basis = kinematics.link_basis([0, 0, 0], [.002, .3, .4])
    # Allow roundoff in the projections, normalizations and 3-term dot products.
    np.testing.assert_allclose(basis.T @ basis, np.eye(3), rtol=0, atol=8*np.finfo(float).eps)
    assert np.linalg.det(basis) > 0


def test_clearance_reports_a_transient_collision():
    # Parallel bars with 50 mm combined radius overlap only in the middle pose.
    a = np.zeros((3, 3))
    b = np.array([[0, .2, 0], [0, .04, 0], [0, .1, 0]])
    caps = {"fixed": (a, a + [1, 0, 0], .03), "moving": (b, b + [1, 0, 0], .02)}
    gap, pose = clearance.pairwise_clearance(caps)["fixed", "moving"]
    assert gap < 0
    assert pose == 1


def test_mallet_contact_belongs_to_the_rebound():
    hit = stroke.HitIn(t=1, point=(0, 0, 0), a=.5, go=0)
    arm = stroke.ArmIn([hit], home=hit.point, hover=.22, sigma=1)
    path = stroke.plan(arm)
    # The mallet travels down into contact and up from the same instant.
    assert path.v(hit.t, side=-1)[1] < 0 < path.v(hit.t)[1]


def test_pawl_ride_is_per_pose():
    # Under the same tooth gap, only the dropping roller rises into the gap.
    roots = np.zeros((2, 3))
    roots[:, 0] = pawl.PITCH / 2
    start, end, _ = pawl.capsules(roots, ride=[0, 1])["pawl_roller"]
    dropping_y, riding_y = (start[:, 1] + end[:, 1]) / 2
    assert dropping_y > riding_y


def test_section_dimensions_do_not_depend_on_the_first_ring():
    path = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    controls = [(path[0], .1, .2), (path[2], .2, .1)]
    original = joints.section_field(path, controls)
    shifted = joints.section_field(np.roll(path, 1, axis=0), controls)
    # Unit edges give exact half-intervals. Allow roundoff in the width and depth blends.
    np.testing.assert_allclose(shifted, np.roll(original, 1, axis=1), rtol=8*np.finfo(float).eps)


def test_bake_keeps_the_hit_when_merging_a_nearby_knot():
    knot = stroke.Knot(t=1, kind="smooth")
    hit = knot.t + bake.MERGE_S / 2
    rig = SimpleNamespace(
        score={"total_s": 2}, plans=["arm"],
        schedule=lambda _: [{"event": {"t": hit, "strings": ["s"]}}],
        stroke=lambda _: SimpleNamespace(ride_times=list),
        declared=lambda _: SimpleNamespace(knots=[knot], segments=[]),
    )
    times = bake.sample_times(rig, hz=24)
    # The grid point, knot and hit merge to one row at the exact scored time.
    assert times[abs(times - hit) < bake.MERGE_S].tolist() == [hit]
