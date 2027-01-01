"""Mechanism contracts on small inputs, independent of baked performances."""

import numpy as np

from formlab import kinematics


def test_link_basis_is_a_rotation():
    # A leaning link must rotate its mesh without mirroring or stretching it.
    basis = kinematics.link_basis([0, 0, 0], [.002, .3, .4])
    # Allow roundoff in the projections, normalizations and 3-term dot products.
    np.testing.assert_allclose(basis.T @ basis, np.eye(3), rtol=0, atol=8*np.finfo(float).eps)
    assert np.linalg.det(basis) > 0
