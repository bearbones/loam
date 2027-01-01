"""Mechanism contracts on small inputs, independent of baked performances."""

import numpy as np

from formlab import clearance, kinematics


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
