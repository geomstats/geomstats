import pytest

import geomstats.backend as gs
from geomstats.geometry.discrete_curves import DiscreteCurvesStartingAtOrigin
from geomstats.geometry.nfold_manifold import NFoldManifold
from geomstats.geometry.spd_matrices import SPDMatrices
from geomstats.geometry.special_euclidean import SpecialEuclidean
from geomstats.geometry.special_orthogonal import SpecialOrthogonal
from geomstats.learning.pca import TangentPCA
from geomstats.test.parametrizers import DataBasedParametrizer
from geomstats.test.test_case import np_and_autograd_only
from geomstats.test_cases.learning.pca import TangentPCATestCase

from .data.pca import TangentPCATestData


@pytest.fixture(
    scope="class",
    params=[
        SpecialOrthogonal(n=3, point_type="vector", equip=False),
        SPDMatrices(3),
        SpecialEuclidean(n=3, equip=False),
        DiscreteCurvesStartingAtOrigin(ambient_dim=3, k_sampling_points=5),
    ],
)
def estimators(request):
    space = request.param
    request.cls.estimator = TangentPCA(space)


@np_and_autograd_only
@pytest.mark.usefixtures("estimators")
class TestTangentPCA(
    TangentPCATestCase,
    metaclass=DataBasedParametrizer,
):
    testing_data = TangentPCATestData()


@np_and_autograd_only
def test_tangent_pca_symmetric_base_point_non_symmetric_tangent():
    space = SpecialOrthogonal(n=3, equip=False)
    base_point = gs.eye(3)
    X = space.random_point(6)

    pca = TangentPCA(space)
    projected = pca.fit_transform(X, base_point=base_point)
    reconstructed = pca.inverse_transform(projected)
    assert gs.allclose(reconstructed, X, atol=1e-5)

    origin = pca.transform(gs.expand_dims(base_point, axis=0))
    assert gs.shape(origin) == (1, pca.n_components_)
    assert gs.allclose(pca.inverse_transform(origin)[0], base_point, atol=1e-5)


@np_and_autograd_only
def test_tangent_pca_higher_point_ndim():
    space = NFoldManifold(SPDMatrices(3), 2)
    X = space.random_point(6)

    pca = TangentPCA(space)
    projected = pca.fit_transform(X)
    assert gs.allclose(pca.transform(X), projected, atol=1e-5)
    assert gs.allclose(pca.inverse_transform(projected), X, atol=1e-5)
