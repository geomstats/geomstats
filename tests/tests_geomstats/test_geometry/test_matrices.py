import random

import pytest

import geomstats.backend as gs
from geomstats.geometry.euclidean import Euclidean
from geomstats.geometry.general_linear import SquareMatrices
from geomstats.geometry.lower_triangular_matrices import LowerTriangularMatrices
from geomstats.geometry.matrices import (
    BasisRepresentationDiffeo,
    FlattenDiffeo,
    Matrices,
    MatricesDiagMetric,
    MatricesMetric,
)
from geomstats.geometry.skew_symmetric_matrices import SkewSymmetricMatrices
from geomstats.geometry.spd_matrices import SPDMatrices
from geomstats.geometry.symmetric_matrices import SymmetricMatrices
from geomstats.test.parametrizers import DataBasedParametrizer
from geomstats.test.test_case import assert_allclose, autodiff_only
from geomstats.test_cases.geometry.diffeo import DiffeoTestCase
from geomstats.test_cases.geometry.matrices import (
    MatricesMetricTestCase,
    MatricesTestCase,
    MatrixOperationsTestCase,
)

from .data.diffeo import DiffeoTestData
from .data.matrices import (
    MatricesMetric22TestData,
    MatricesMetricTestData,
    MatricesTestData,
    MatrixOperationsSmokeTestData,
    MatrixOperationsTestData,
)


class TestFlattenDiffeo(DiffeoTestCase, metaclass=DataBasedParametrizer):
    _m = random.randint(3, 5)
    _n = random.randint(3, 5)

    space = Matrices(m=_m, n=_n, equip=False)
    image_space = Euclidean(dim=_m * _n, equip=False)
    diffeo = FlattenDiffeo(_m, _n)
    testing_data = DiffeoTestData()


class TestBasisRepresentationDiffeo(DiffeoTestCase, metaclass=DataBasedParametrizer):
    _m = random.randint(3, 5)
    _n = random.randint(3, 5)

    space = Matrices(m=_m, n=_n, equip=False)
    image_space = Euclidean(dim=_m * _n, equip=False)
    diffeo = BasisRepresentationDiffeo(space)
    testing_data = DiffeoTestData()


class MatrixOperationsDataGenerator:
    def __init__(self, m_bounds=(2, 4), n_bounds=(2, 4)):
        self.m_bounds = m_bounds
        self.n_bounds = n_bounds

        self._n_shape_trials = 20

    def _random_shape(self):
        return (random.randint(*self.m_bounds), random.randint(*self.n_bounds))

    def _random_square_shape(self):
        return (random.randint(*self.m_bounds),)

    def _random_non_square_shape(self):
        m = random.randint(*self.m_bounds)
        for _ in range(self._n_shape_trials):
            n = random.randint(*self.n_bounds)
            if n != m:
                break

        return (m, n)

    def random_mat(self, n_points=1, shape=None):
        if shape is None:
            shape = self._random_shape()

        return Matrices(*shape, equip=False).random_point(n_points)

    def random_square_mat(self, n_points=1, shape=None):
        if shape is None:
            shape = self._random_square_shape()

        return SquareMatrices(*shape).random_point(n_points)

    def random_non_square_mat(self, n_points=1, shape=None):
        if shape is None:
            shape = self._random_non_square_shape()

        return self.random_mat(n_points, shape)

    def random_symmetric_mat(self, n_points=1, shape=None):
        if shape is None:
            shape = self._random_square_shape()

        return SymmetricMatrices(*shape, equip=False).random_point(n_points)

    def random_diagonal_mat(self, n_points=1, shape=None):
        if shape is None:
            shape = self._random_square_shape()

        n = shape[0]
        identity = gs.eye(n)
        batch_shape = (n_points,) if n_points > 1 else ()
        coeffs = gs.random.uniform(size=batch_shape + (n,))
        return gs.einsum("...,ij->...ij", coeffs, identity)

    def random_lower_triangular_mat(self, n_points=1, shape=None):
        if shape is None:
            shape = self._random_square_shape()

        return LowerTriangularMatrices(*shape).random_point(n_points)

    def random_upper_triangular_mat(self, n_points=1, shape=None):
        return gs.matrix_transpose(self.random_lower_triangular_mat(n_points, shape))

    def random_spd_mat(self, n_points=1, shape=None):
        if shape is None:
            shape = self._random_square_shape()

        return SPDMatrices(*shape).random_point(n_points)

    def random_skew_symmetric_mat(self, n_points=1, shape=None):
        if shape is None:
            shape = self._random_square_shape()

        return SkewSymmetricMatrices(*shape).random_point(n_points)


class TestMatrixOperations(MatrixOperationsTestCase, metaclass=DataBasedParametrizer):
    data_generator = MatrixOperationsDataGenerator()
    testing_data = MatrixOperationsTestData()


@pytest.mark.smoke
class TestMatrixOperationsSmokeTestData(
    MatrixOperationsTestCase, metaclass=DataBasedParametrizer
):
    testing_data = MatrixOperationsSmokeTestData()


class TestMatrices(MatricesTestCase, metaclass=DataBasedParametrizer):
    _m = random.randint(2, 5)
    _n = random.randint(2, 5)
    space = Matrices(m=_m, n=_n, equip=False)
    testing_data = MatricesTestData()


class TestMatricesMetric(MatricesMetricTestCase, metaclass=DataBasedParametrizer):
    _m = random.randint(2, 5)
    _n = random.randint(2, 5)
    space = Matrices(m=_m, n=_n)
    testing_data = MatricesMetricTestData()


@pytest.mark.smoke
class TestMatricesMetric22(MatricesMetricTestCase, metaclass=DataBasedParametrizer):
    space = Matrices(2, 2, equip=False)
    space.equip_with_metric(MatricesMetric)
    testing_data = MatricesMetric22TestData()


class TestMatricesDiagMetric(MatricesMetricTestCase, metaclass=DataBasedParametrizer):
    _m = random.randint(2, 5)
    _n = random.randint(2, 5)
    space = Matrices(m=_m, n=_n, equip=False).equip_with_metric(MatricesDiagMetric)
    testing_data = MatricesMetricTestData()

    def test_flat_and_sharp(self):
        """Check flat weights by the coefficients, and sharp inverts it."""
        tangent_vec_a, tangent_vec_b = self.space.random_point(2)
        metric = self.space.metric

        cotangent_vec = metric.flat(tangent_vec_a)
        self.assertAllClose(cotangent_vec, metric.metric_coeffs * tangent_vec_a)
        self.assertAllClose(metric.sharp(cotangent_vec), tangent_vec_a)
        self.assertAllClose(
            gs.sum(cotangent_vec * tangent_vec_b, axis=(-2, -1)),
            metric.inner_product(tangent_vec_a, tangent_vec_b),
        )


@autodiff_only
def test_squared_dist_gradient_at_same_point():
    """Check the squared distance is differentiable where it vanishes."""
    space = Matrices(2, 3)
    point = gs.array([[1.0, -2.0, 0.5], [0.0, 3.0, -1.0]])

    _, grad = gs.autodiff.value_and_grad(
        lambda point_: space.metric.squared_dist(point_, point), point_ndims=2
    )(point)

    assert_allclose(grad, gs.zeros((2, 3)))
