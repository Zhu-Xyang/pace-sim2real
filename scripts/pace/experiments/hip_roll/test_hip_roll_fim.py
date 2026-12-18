"""Numerical invariants for HIP_ROLL identifiability, without Isaac Sim."""
import unittest
import numpy as np

if not __package__:
    import _bootstrap  # noqa: F401

from experiments.hip_roll.hip_roll_fim import attribution, conditional


class TestInformation(unittest.TestCase):
    def test_schur(self):
        j = np.random.default_rng(4).normal(size=(40, 2, 8))
        j[:, :, 2] += 2 * j[:, :, 0]
        f, cos, independent, fraction = conditional(j)
        np.testing.assert_allclose(independent, 1 / np.diag(np.linalg.inv(f)))
        np.testing.assert_allclose(fraction, independent / np.diag(f))
        _, cos2, _, fraction2 = conditional(j * np.arange(1, 9))
        np.testing.assert_allclose(cos2, cos, atol=1e-12)
        np.testing.assert_allclose(fraction2, fraction)

    def test_dependent(self):
        _, _, info, fraction = conditional(np.array([[1., 3., 0.], [0., 0., 1.]]))
        np.testing.assert_allclose(info, [0, 0, 1], atol=1e-12)
        np.testing.assert_allclose(fraction, [0, 0, 1], atol=1e-12)

    def test_signed_swaps(self):
        # Group 0 corrects 2 units, group 1 increases error by 1, the joint
        # effect of groups 2 and 3 splits equally. Group 4 has no effect.
        mse = [10 - 2 * bool(i & 1) + bool(i & 2) - 6 * ((i & 12) == 12) for i in range(32)]
        np.testing.assert_allclose(attribution(mse), [2, -1, 3, 3, 0])


if __name__ == '__main__':
    unittest.main()
