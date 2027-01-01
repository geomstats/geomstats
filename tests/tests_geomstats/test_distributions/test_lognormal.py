import pytest

import geomstats.backend as gs
from geomstats.distributions.lognormal import LogNormal
from geomstats.geometry.euclidean import Euclidean
from geomstats.geometry.spd_matrices import SPDLogEuclideanMetric, SPDMatrices
from geomstats.learning.frechet_mean import FrechetMean
from geomstats.test.parametrizers import DataBasedParametrizer
from geomstats.test_cases.distributions.lognormal import LogNormalTestCase

from .data.lognormal import LogNormalTestData


@pytest.fixture(
    scope="class",
    params=[
        (Euclidean(dim=3), gs.zeros(3), gs.eye(3)),
        (SPDMatrices(n=3), 2 * gs.eye(3), gs.eye((3 * (3 + 1)) // 2)),
        (
            SPDMatrices(n=3, equip=False).equip_with_metric(SPDLogEuclideanMetric),
            2 * gs.eye(3),
            gs.eye((3 * (3 + 1)) // 2),
        ),
    ],
)
def distributions(request):
    space, mean, cov = request.param

    request.cls.distribution = LogNormal(
        space,
        mean,
        cov,
    )
    request.cls.mean_estimator = FrechetMean(space)


@pytest.mark.usefixtures("distributions")
class TestLogNormal(LogNormalTestCase, metaclass=DataBasedParametrizer):
    testing_data = LogNormalTestData()


def test_lognormal_spd_affine_invariant_centered_at_mean():
    space = SPDMatrices(n=3)
    mean = 2.0 * gs.eye(3)
    samples = LogNormal(space, mean, gs.zeros((6, 6))).sample(5)
    assert gs.allclose(samples, gs.broadcast_to(mean, samples.shape))

    mean_non_id = gs.array([[3.0, 0.5, 0.2], [0.5, 2.0, -0.3], [0.2, -0.3, 1.5]])
    gs.random.seed(42)
    sample_set = LogNormal(space, mean_non_id, 0.05 * gs.eye(6)).sample(500)
    estimate = FrechetMean(space).fit(sample_set).estimate_
    assert space.metric.dist(estimate, mean_non_id) < 0.1
