"""Capsule centre-line distances used by the arm clearance rulers."""

import numpy as np

from formlab.clearance import segment_distance


def test_segment_distance_in_both_orders():
    # The spherical hammer head projects onto the interior of the bar.
    # The other two segments cross it, one nearly parallel and one very short.
    a = np.zeros(3)
    b = np.array([1., 0., 0.])
    height = .03
    p = np.array([[.5, height, 0], [.25, -1e-8, 0], [.5, -1e-8, 0]])
    q = np.array([[.5, height, 0], [.75,  1e-8, 0], [.5,  1e-8, 0]])
    # Allow roundoff on metre-scale coordinates, well below the short segment.
    for args in ((a, b, p, q), (p, q, a, b)):
        np.testing.assert_allclose(segment_distance(*args), [height, 0, 0],
                                   rtol=0, atol=1e-12)
