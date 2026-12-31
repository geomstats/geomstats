import numpy as np
import pytest
from sklearn.gaussian_process.kernels import RBF, ConstantKernel

import geomstats.backend as gs
from geomstats.geometry.euclidean import Euclidean
from geomstats.geometry.hypersphere import Hypersphere
from geomstats.geometry.matrices import Matrices
from geomstats.learning.wrapped_gaussian_process import WrappedGaussianProcess
from geomstats.test.parametrizers import DataBasedParametrizer
from geomstats.test_cases.learning.wrapped_gaussian_process import (
    WrappedGaussianProcessTestCase,
)

from .data.wrapped_gaussian_process import WrappedGaussianProcessTestData


def _get_params():
    space = Hypersphere(dim=2)

    intercept_sphere_true = gs.array([0.0, -1.0, 0.0])
    coef_sphere_true = gs.array([1.0, 0.0, 0.5])

    prior = lambda x: space.metric.exp(
        x * coef_sphere_true,
        base_point=intercept_sphere_true,
    )

    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(10.0, (1e-2, 1e2))

    return space, prior, kernel


@pytest.fixture(
    scope="class",
    params=[
        _get_params(),
    ],
)
def estimators(request):
    space, prior, kernel = request.param
    request.cls.estimator = WrappedGaussianProcess(space, prior).set(kernel=kernel)


@pytest.mark.usefixtures("estimators")
class TestWrappedGaussianProcess(
    WrappedGaussianProcessTestCase,
    metaclass=DataBasedParametrizer,
):
    testing_data = WrappedGaussianProcessTestData()


class ObjectKernel(RBF):
    """Apply an RBF kernel to the lengths of string descriptors."""

    @property
    def requires_vector_input(self):
        return False

    def __call__(self, X, Y=None, eval_gradient=False):
        X = [[len(item)] for item in X]
        Y = None if Y is None else [[len(item)] for item in Y]
        return super().__call__(X, Y, eval_gradient=eval_gradient)

    def diag(self, X):
        return np.ones(len(X))


@pytest.mark.parametrize("object_queries", [False, True])
@pytest.mark.parametrize("space", [Euclidean(dim=2), Matrices(m=2, n=2)])
def test_list_queries(object_queries, space):
    prior = lambda X: gs.zeros((len(X), *space.shape))
    kernel = ObjectKernel() if object_queries else RBF()
    estimator = WrappedGaussianProcess(space, prior).set(kernel=kernel, optimizer=None)
    X_train = ["a", "bbb", "ccccc"] if object_queries else [[1.0], [3.0], [5.0]]
    X_query = ["aa", "cccc"] if object_queries else [[2.0], [4.0]]
    y_train = gs.reshape(gs.arange(3 * space.dim) / 10.0, (3, *space.shape))
    estimator.fit(X_train, y_train)

    for option in ({}, {"return_tangent_std": True}, {"return_tangent_cov": True}):
        result = estimator.predict(X_query, **option)
        gp_option = {
            key.replace("tangent_", ""): value for key, value in option.items()
        }
        expected = estimator.euclidean_gpr.predict(X_query, **gp_option)
        result = result if option else (result,)
        expected = expected if option else (expected,)
        expected = (expected[0].reshape((len(X_query), *space.shape)), *expected[1:])
        for actual, reference in zip(result, expected):
            np.testing.assert_allclose(actual, reference)

        if not object_queries:
            array_result = estimator.predict(gs.array(X_query), **option)
            array_result = array_result if option else (array_result,)
            for actual, reference in zip(result, array_result):
                np.testing.assert_allclose(actual, reference)

    for n_samples in (1, 3):
        samples = estimator.sample_y(X_query, n_samples=n_samples, random_state=0)
        expected = estimator.euclidean_gpr.sample_y(X_query, n_samples, random_state=0)
        expected = expected.reshape((len(X_query), *space.shape, n_samples))
        assert samples.shape == (len(X_query), *space.shape, n_samples)
        np.testing.assert_allclose(samples, expected)
        if not object_queries:
            array_samples = estimator.sample_y(
                gs.array(X_query), n_samples, random_state=0
            )
            np.testing.assert_allclose(samples, array_samples)
