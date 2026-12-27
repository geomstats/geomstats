import math
import random

import pytest
from scipy.integrate import quad

import geomstats.backend as gs
from geomstats.geometry.hypersphere import Hypersphere
from geomstats.geometry.poincare_ball import PoincareBall
from geomstats.learning.expectation_maximization import (
    GaussianMixtureModel,
    RiemannianEM,
)
from geomstats.test.parametrizers import DataBasedParametrizer
from geomstats.test.test_case import assert_allclose, autograd_backend, autograd_only
from geomstats.test_cases.learning.expectation_maximization import (
    GaussianMixtureModelTestCase,
    RiemannianEMTestCase,
)

from .data.expectation_maximization import (
    GaussianMixtureModelTestData,
    RiemannianEMTestData,
)


@pytest.fixture(
    scope="class",
    params=[
        (PoincareBall(dim=2), "random"),
        (PoincareBall(dim=2), "kmeans"),
    ],
)
def estimators(request):
    space, initialisation_method = request.param

    request.cls.estimator = RiemannianEM(
        space,
        initialisation_method=initialisation_method,
        n_gaussians=random.randint(2, 4),
    )


@pytest.mark.usefixtures("estimators")
class TestRiemannianEM(RiemannianEMTestCase, metaclass=DataBasedParametrizer):
    testing_data = RiemannianEMTestData()


@autograd_only
class TestRiemannianEMHypersphere(
    RiemannianEMTestCase, metaclass=DataBasedParametrizer
):
    space = Hypersphere(dim=2)
    if autograd_backend():
        estimator = RiemannianEM(
            space,
            initialisation_method="random",
            n_gaussians=random.randint(2, 4),
        )

    testing_data = RiemannianEMTestData()


@pytest.mark.smoke
class TestGaussianMixtureModel(
    GaussianMixtureModelTestCase, metaclass=DataBasedParametrizer
):
    space = PoincareBall(dim=2)
    model = GaussianMixtureModel(
        space,
        zeta_lower_bound=5e-2,
        zeta_upper_bound=2.0,
        zeta_step=0.001,
        variances=gs.array([0.8, 1.2]),
    )

    testing_data = GaussianMixtureModelTestData()


def test_riemannian_em_warns_when_max_iter_reached(caplog):
    """Check that RiemannianEM logs a warning when max_iter is reached."""
    space = PoincareBall(dim=2)
    X = space.random_point(10)
    estimator = RiemannianEM(space, n_gaussians=2, max_iter=1)

    with caplog.at_level("INFO", logger="geomstats.learning"):
        estimator.fit(X)

    record = caplog.records[-1]
    assert record.levelname == "WARNING"
    assert "Maximum number of iterations 1 reached" in record.getMessage()


@pytest.mark.parametrize("dim", [2, 3, 4])
def test_poincare_ball_normalization_factor_is_integral(dim):
    """Check the normalization factor against radial quadrature."""
    metric = PoincareBall(dim).metric
    sphere_area = 2 * math.pi ** (dim / 2) / math.gamma(dim / 2)
    sigmas = [0.5, 1.0, 1.5]

    expected = [
        sphere_area
        * quad(
            lambda radius: (
                math.exp(-(radius**2) / (2 * sigma**2)) * math.sinh(radius) ** (dim - 1)
            ),
            0.0,
            30.0,
            points=[(dim - 1) * sigma**2],
        )[0]
        for sigma in sigmas
    ]

    norm_factor = metric.normalization_factor(gs.array(sigmas))
    norm_factor_, _ = metric.norm_factor_gradient(gs.array(sigmas))
    assert_allclose(norm_factor, gs.array(expected), rtol=1e-6)
    assert_allclose(norm_factor_, gs.array(expected), rtol=1e-6)


def test_weighted_pdf_integrates_to_mixture_coefficients():
    """Check the mass of each component, with quadrature in polar coordinates."""
    space = PoincareBall(2)
    mixture_coefficients = gs.array([0.3, 0.7])
    model = GaussianMixtureModel(
        space,
        means=gs.array([[0.0, 0.0], [0.3, -0.2]]),
        variances=gs.array([0.5, 1.0]),
    )

    n_radii, n_angles = 100, 64
    radius_step = 10.0 / n_radii
    angle_step = 2 * math.pi / n_angles
    radii = radius_step * (gs.arange(n_radii) + 0.5)
    angles = angle_step * gs.arange(n_angles)
    radii, angles = [
        gs.flatten(coord) for coord in gs.meshgrid(radii, angles, indexing="ij")
    ]
    points = gs.tanh(radii / 2)[:, None] * gs.stack(
        [gs.cos(angles), gs.sin(angles)], axis=-1
    )
    volumes = gs.sinh(radii) * radius_step * angle_step

    densities = model.weighted_pdf(mixture_coefficients, points)

    masses = gs.sum(volumes[:, None] * densities, axis=0)
    assert_allclose(masses, mixture_coefficients, atol=2e-3)


def test_expectation_with_small_densities():
    """Check that points with a small density keep their component."""
    space = PoincareBall(2)
    data = gs.array([[0.92, 0.0], [-0.92, 0.0], [0.93, 0.0]])

    estimator = RiemannianEM(space, n_gaussians=2)
    estimator._model = GaussianMixtureModel(
        space,
        means=gs.array([[-0.3, 0.0], [0.3, 0.0]]),
        variances=gs.array([0.5, 0.5]),
    )
    estimator.mixture_coefficients_ = gs.array([0.5, 0.5])

    posterior_probabilities = estimator._expectation(data)
    assert_allclose(
        posterior_probabilities,
        gs.array([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]),
        atol=1e-3,
    )
