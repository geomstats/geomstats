import random

import pytest

import geomstats.backend as gs
from geomstats.geometry.invariant_metric import (
    BiInvariantMetric,
    InvariantMetric,
    _InvariantMetricMatrix,
    _InvariantMetricVector,
)
from geomstats.geometry.matrices import MatrixOperations
from geomstats.geometry.positive_lower_triangular_matrices import (
    InvariantPositiveLowerTriangularMatricesMetric,
    PositiveLowerTriangularMatrices,
)
from geomstats.geometry.special_euclidean import SpecialEuclidean
from geomstats.geometry.special_orthogonal import SpecialOrthogonal
from geomstats.test.parametrizers import DataBasedParametrizer
from geomstats.test.random import RandomDataGenerator
from geomstats.test_cases.geometry.invariant_metric import (
    BiInvariantMetricTestCase,
    InvariantMetricMatrixTestCase,
    InvariantMetricVectorTestCase,
)

from .data.invariant_metric import (
    BiInvariantMetricMatrixTestData,
    BiInvariantMetricVectorsSOTestData,
    InvariantMetricMatrixSETestData,
    InvariantMetricMatrixSO3TestData,
    InvariantMetricMatrixSOTestData,
    InvariantMetricVectorTestData,
)


class _NearbyRandomDataGenerator(RandomDataGenerator):
    def random_point(self, n_points=1):
        return self.space.exp(self.space.lie_algebra.random_point(n_points) / 2.0)


@pytest.fixture(
    scope="class",
    params=[
        (SpecialOrthogonal(random.randint(2, 3), equip=False), True),
        (SpecialOrthogonal(random.randint(2, 3), equip=False), False),
    ],
)
def equipped_SO_matrix_groups_left_right(request):
    space, left = request.param
    request.cls.space = space
    space.equip_with_metric(_InvariantMetricMatrix, left=left)

    request.cls.data_generator = _NearbyRandomDataGenerator(space, amplitude=10.0)


@pytest.mark.slow
@pytest.mark.usefixtures("equipped_SO_matrix_groups_left_right")
class TestInvariantMetricMatrixSO(
    InvariantMetricMatrixTestCase, metaclass=DataBasedParametrizer
):
    testing_data = InvariantMetricMatrixSOTestData()


@pytest.mark.smoke
class TestInvariantMetricMatrixSO3(
    InvariantMetricMatrixTestCase, metaclass=DataBasedParametrizer
):
    space = SpecialOrthogonal(3, equip=False)
    space.equip_with_metric(_InvariantMetricMatrix, left=True)
    testing_data = InvariantMetricMatrixSO3TestData()

    def test_connection_translation_map(self, n_points, atol):
        # TODO: simplify code or apply to other quantities
        # e.g. sectional_curvature, curvature, curvature derivative
        base_point = self.data_generator.random_point()

        x, y, z = self.space.metric.normal_basis(self.space.lie_algebra.basis)
        expected = 1.0 / 2**0.5 / 2.0 * z

        translation_map = self.space.tangent_translation_map(base_point)
        tan_a = translation_map(x)
        tan_b = translation_map(y)

        res = self.space.metric.connection(tan_a, tan_b, base_point)
        expected = translation_map(expected)
        self.assertAllClose(res, expected, atol=atol)

    def test_connection_smoke(self, atol):
        base_point = self.space.identity
        x, y, z = self.space.metric.normal_basis(self.space.lie_algebra.basis)
        expected = 1.0 / 2**0.5 / 2.0 * z
        self.test_connection(x, y, base_point, expected, atol)

    def test_sectional_curvature_smoke(self, atol):
        base_point = self.space.identity
        x, y, z = self.space.metric.normal_basis(self.space.lie_algebra.basis)

        self.test_sectional_curvature(x, y, base_point, 1.0 / 8, atol)
        self.test_sectional_curvature(y, y, base_point, 0.0, atol)
        self.test_sectional_curvature(
            gs.stack([y, y]),
            gs.stack([z] * 2),
            base_point,
            gs.array([1.0 / 8, 1.0 / 8]),
            atol,
        )
        # Non-unit and non-orthogonal pairs spanning the same 2-plane
        self.test_sectional_curvature(x, 2.0 * y, base_point, 1.0 / 8, atol)
        self.test_sectional_curvature(x, x + y, base_point, 1.0 / 8, atol)
        self.test_sectional_curvature(x, 2.0 * x + y, base_point, 1.0 / 8, atol)
        self.test_sectional_curvature(3.0 * x, 2.0 * y, base_point, 1.0 / 8, atol)

    def test_curvature_smoke(self, atol):
        base_point = self.space.identity
        x, y, z = self.space.metric.normal_basis(self.space.lie_algebra.basis)

        self.test_curvature(x, y, x, base_point, 1.0 / 8 * y, atol)
        self.test_curvature(
            tangent_vec_a=gs.stack([x, x]),
            tangent_vec_b=gs.stack([y] * 2),
            tangent_vec_c=gs.stack([x, x]),
            base_point=base_point,
            expected=gs.array([1.0 / 8 * y] * 2),
            atol=atol,
        )
        self.test_curvature(
            tangent_vec_a=y,
            tangent_vec_b=y,
            tangent_vec_c=z,
            base_point=base_point,
            expected=gs.zeros_like(z),
            atol=atol,
        )

    def test_structure_constant_smoke(self, atol):
        # TODO: simplify by testing properties
        x, y, z = self.space.metric.normal_basis(self.space.lie_algebra.basis)

        self.test_structure_constant(
            tangent_vec_a=x,
            tangent_vec_b=y,
            tangent_vec_c=z,
            expected=2.0**0.5 / 2.0,
            atol=atol,
        )
        self.test_structure_constant(
            tangent_vec_a=y,
            tangent_vec_b=x,
            tangent_vec_c=z,
            expected=-(2.0**0.5 / 2.0),
            atol=atol,
        )
        self.test_structure_constant(
            tangent_vec_a=y,
            tangent_vec_b=z,
            tangent_vec_c=x,
            expected=2.0**0.5 / 2.0,
            atol=atol,
        )
        self.test_structure_constant(
            tangent_vec_a=z,
            tangent_vec_b=y,
            tangent_vec_c=x,
            expected=-(2.0**0.5 / 2.0),
            atol=atol,
        )
        self.test_structure_constant(
            tangent_vec_a=z,
            tangent_vec_b=x,
            tangent_vec_c=y,
            expected=2.0**0.5 / 2.0,
            atol=atol,
        )
        self.test_structure_constant(
            tangent_vec_a=x,
            tangent_vec_b=z,
            tangent_vec_c=y,
            expected=-(2.0**0.5 / 2.0),
            atol=atol,
        )
        self.test_structure_constant(
            tangent_vec_a=x,
            tangent_vec_b=x,
            tangent_vec_c=y,
            expected=0.0,
            atol=atol,
        )

    def test_curvature_derivative_at_identity_smoke(self, atol):
        x, y, z = self.space.metric.normal_basis(self.space.lie_algebra.basis)

        self.test_curvature_derivative_at_identity(
            tangent_vec_a=x,
            tangent_vec_b=y,
            tangent_vec_c=z,
            tangent_vec_d=x,
            expected=gs.zeros_like(x),
            atol=atol,
        )

    def test_inner_product_from_vec_representation(
        self, tangent_vec_a, tangent_vec_b, expected, atol
    ):
        algebra = self.space.lie_algebra
        tangent_vec_a = algebra.matrix_representation(tangent_vec_a)
        tangent_vec_b = algebra.matrix_representation(tangent_vec_b)

        res = self.space.metric.inner_product(tangent_vec_a, tangent_vec_b)
        self.assertAllClose(res, expected, atol=atol)


@pytest.fixture(
    scope="class",
    params=[
        SpecialEuclidean(random.randint(2, 3), equip=False),
    ],
)
def equipped_SE_matrix_groups(request):
    space = request.cls.space = request.param
    space.equip_with_metric(_InvariantMetricMatrix, left=False)

    request.cls.data_generator = _NearbyRandomDataGenerator(space, amplitude=10.0)


@pytest.mark.slow
@pytest.mark.usefixtures("equipped_SE_matrix_groups")
class TestInvariantMetricMatrixSE(
    InvariantMetricMatrixTestCase, metaclass=DataBasedParametrizer
):
    testing_data = InvariantMetricMatrixSETestData()


@pytest.fixture(
    scope="class",
    params=[
        (SpecialOrthogonal(3, point_type="vector", equip=False), True),
        (SpecialOrthogonal(3, point_type="vector", equip=False), False),
        (SpecialEuclidean(2, point_type="vector", equip=False), True),
        (SpecialEuclidean(2, point_type="vector", equip=False), False),
        (SpecialEuclidean(3, point_type="vector", equip=False), True),
        (SpecialEuclidean(3, point_type="vector", equip=False), False),
    ],
)
def equipped_vector_groups_left_right(request):
    space, left = request.param
    request.cls.space = space
    space.equip_with_metric(_InvariantMetricVector, left=left)


@pytest.mark.slow
@pytest.mark.usefixtures("equipped_vector_groups_left_right")
class TestInvariantMetricVector(
    InvariantMetricVectorTestCase, metaclass=DataBasedParametrizer
):
    testing_data = InvariantMetricVectorTestData()


@pytest.fixture(
    scope="class",
    params=[
        # TODO: uncomment
        # SpecialOrthogonal(2, point_type="vector", equip=False),
        SpecialOrthogonal(3, point_type="vector", equip=False),
    ],
)
def equipped_vector_groups(request):
    request.cls.space = space = request.param
    space.equip_with_metric(BiInvariantMetric)


@pytest.mark.usefixtures("equipped_vector_groups")
class TestBiInvariantMetricVectorsSO(
    BiInvariantMetricTestCase, metaclass=DataBasedParametrizer
):
    testing_data = BiInvariantMetricVectorsSOTestData()


@pytest.fixture(
    scope="class",
    params=[
        SpecialOrthogonal(3, equip=False),
    ],
)
def equipped_SO_matrix_groups(request):
    request.cls.space = space = request.param
    space.equip_with_metric(BiInvariantMetric)


@pytest.mark.usefixtures("equipped_SO_matrix_groups")
class TestBiInvariantMetricMatrixSO(
    BiInvariantMetricTestCase, metaclass=DataBasedParametrizer
):
    testing_data = BiInvariantMetricMatrixTestData()


def _make_nondiagonal_metric_mat(dim, scale=1.0):
    diag = gs.arange(1, dim + 1, dtype=gs.float64)
    mat = gs.einsum("i,ij->ij", diag, gs.eye(dim))
    off = 0.2 * scale
    for i in range(dim - 1):
        mat = mat + off * (
            gs.outer(gs.eye(dim)[i], gs.eye(dim)[i + 1])
            + gs.outer(gs.eye(dim)[i + 1], gs.eye(dim)[i])
        )
    return mat


@pytest.mark.parametrize(
    "space_cls,n,metric_cls",
    [
        (SpecialOrthogonal, 3, InvariantMetric),
        (SpecialEuclidean, 3, InvariantMetric),
        (
            PositiveLowerTriangularMatrices,
            3,
            InvariantPositiveLowerTriangularMatricesMetric,
        ),
    ],
)
@pytest.mark.parametrize("left", [True, False])
def test_nondiagonal_invariant_metric_axioms(space_cls, n, metric_cls, left):
    """Verify inner product, dual adjoint, connection, and curvature axioms."""
    space = space_cls(n=n, equip=False)
    metric_mat = _make_nondiagonal_metric_mat(space.dim)
    space.equip_with_metric(metric_cls, metric_mat_at_identity=metric_mat, left=left)
    metric = space.metric
    alg = space.lie_algebra

    # Deterministic tangent vectors at identity covering all basis directions
    d = space.dim
    c_x = gs.linspace(0.3, 1.1, d)
    c_y = gs.linspace(-0.7, 0.9, d)
    c_z = gs.linspace(0.5, -0.4, d)
    c_w = gs.linspace(-0.2, 0.8, d)
    x = alg.matrix_representation(c_x)
    y = alg.matrix_representation(c_y)
    z = alg.matrix_representation(c_z)
    w = alg.matrix_representation(c_w)

    # 1. Inner product matches exact Frobenius-normalized quadratic form & symmetry
    basis_norms = gs.sqrt(MatrixOperations.frobenius_product(alg.basis, alg.basis))
    expected_xy = gs.einsum(
        "i,ij,j->", c_x * basis_norms, metric_mat, c_y * basis_norms
    )
    ip_xy = metric.inner_product_at_identity(x, y)
    ip_yx = metric.inner_product_at_identity(y, x)
    assert gs.allclose(ip_xy, expected_xy, atol=1e-10)
    assert gs.allclose(ip_xy, ip_yx, atol=1e-10)
    assert metric.inner_product_at_identity(x, x) > 0.0

    # Batched & broadcast inner product and dual_adjoint
    batch_x = gs.stack([x, y])
    batch_ip = metric.inner_product_at_identity(batch_x, z)
    assert batch_ip.shape == (2,)
    assert gs.allclose(batch_ip[0], metric.inner_product_at_identity(x, z), atol=1e-10)
    assert gs.allclose(batch_ip[1], metric.inner_product_at_identity(y, z), atol=1e-10)

    # 2. Left/right invariance of inner product at non-identity group elements
    p = space.exp(0.2 * x)
    q = space.exp(0.15 * y)
    dtrans_p = space.tangent_translation_map(p, left=left, inverse=False)
    dtrans_q = space.tangent_translation_map(q, left=left, inverse=False)
    v_p = dtrans_p(y)
    w_p = dtrans_p(z)
    pq = space.compose(q, p) if left else space.compose(p, q)
    assert gs.allclose(
        metric.inner_product(v_p, w_p, p),
        metric.inner_product(dtrans_q(v_p), dtrans_q(w_p), pq),
        atol=1e-10,
    )

    # 3. Dual adjoint defining axiom: <ad*_x(y), z> == <[x, z], y>
    ad_xy = metric.dual_adjoint(x, y)
    lhs = metric.inner_product_at_identity(ad_xy, z)
    rhs = metric.structure_constant(x, z, y)
    assert gs.allclose(lhs, rhs, atol=1e-10)

    # Batched dual_adjoint matches elementwise results
    batch_ad = metric.dual_adjoint(batch_x, y)
    assert batch_ad.shape == batch_x.shape
    assert gs.allclose(batch_ad[0], ad_xy, atol=1e-10)
    assert gs.allclose(batch_ad[1], metric.dual_adjoint(y, y), atol=1e-10)

    # 4. Levi-Civita connection axioms: torsion-free and metric-compatible
    nabla_xy = metric.connection_at_identity(x, y)
    nabla_yx = metric.connection_at_identity(y, x)
    nabla_xz = metric.connection_at_identity(x, z)
    sign = 1.0 if left else -1.0
    assert gs.allclose(
        nabla_xy - nabla_yx, sign * MatrixOperations.bracket(x, y), atol=1e-10
    )
    assert gs.allclose(
        metric.inner_product_at_identity(nabla_xy, z)
        + metric.inner_product_at_identity(y, nabla_xz),
        0.0,
        atol=1e-10,
    )

    # 5. Curvature algebraic symmetries & first Bianchi identity
    r_xyz = metric.curvature_at_identity(x, y, z)
    r_yxz = metric.curvature_at_identity(y, x, z)
    r_yzx = metric.curvature_at_identity(y, z, x)
    r_zxy = metric.curvature_at_identity(z, x, y)
    r_xyw = metric.curvature_at_identity(x, y, w)
    r_zwx = metric.curvature_at_identity(z, w, x)
    assert gs.allclose(r_xyz, -r_yxz, atol=1e-10)
    assert gs.allclose(r_xyz + r_yzx + r_zxy, gs.zeros_like(r_xyz), atol=1e-10)
    assert gs.allclose(
        metric.inner_product_at_identity(r_xyz, w),
        -metric.inner_product_at_identity(r_xyw, z),
        atol=1e-10,
    )
    assert gs.allclose(
        metric.inner_product_at_identity(r_xyz, w),
        metric.inner_product_at_identity(r_zwx, y),
        atol=1e-10,
    )

    # 6. Euler-Poincare energy conservation: <ad*_x(x), x> == 0
    state = gs.stack([space.identity, x], axis=-3)
    dstate = metric.geodesic_equation(state)
    assert gs.allclose(
        metric.inner_product_at_identity(dstate[..., 1, :, :], x), 0.0, atol=1e-10
    )


@pytest.mark.parametrize("space_cls", [SpecialOrthogonal, SpecialEuclidean])
def test_nondiagonal_metric_continuous_at_diagonal(space_cls):
    """Unified inner product matches diagonal shortcut and perturbs smoothly."""
    space_diag = space_cls(n=3, equip=False)
    space_pert = space_cls(n=3, equip=False)
    space_tiny = space_cls(n=3, equip=False)
    d = space_diag.dim
    diag_mat = gs.einsum("i,ij->ij", gs.arange(1, d + 1, dtype=gs.float64), gs.eye(d))
    pert_mat = _make_nondiagonal_metric_mat(d, scale=1e-4)
    tiny_mat = _make_nondiagonal_metric_mat(d, scale=1e-10)
    assert not MatrixOperations.is_diagonal(pert_mat)

    space_diag.equip_with_metric(InvariantMetric, metric_mat_at_identity=diag_mat)
    space_pert.equip_with_metric(InvariantMetric, metric_mat_at_identity=pert_mat)
    space_tiny.equip_with_metric(InvariantMetric, metric_mat_at_identity=tiny_mat)

    x = space_diag.lie_algebra.matrix_representation(gs.linspace(0.2, 1.0, d))
    y = space_diag.lie_algebra.matrix_representation(gs.linspace(-0.5, 0.7, d))

    # Exact agreement with reshaped_metric_matrix on diagonal metrics
    ip_diag = space_diag.metric.inner_product_at_identity(x, y)
    ip_reshaped = MatrixOperations.frobenius_product(
        x, y * space_diag.metric.reshaped_metric_matrix
    )
    assert gs.allclose(ip_diag, ip_reshaped, atol=1e-12)

    # Smooth perturbation above is_diagonal tolerance
    assert gs.allclose(
        ip_diag,
        space_pert.metric.inner_product_at_identity(x, y),
        atol=1e-3,
    )
    assert gs.allclose(
        space_diag.metric.dual_adjoint(x, y),
        space_pert.metric.dual_adjoint(x, y),
        atol=1e-3,
    )
    assert gs.allclose(
        space_diag.metric.connection_at_identity(x, y),
        space_pert.metric.connection_at_identity(x, y),
        atol=1e-3,
    )

    # Tiny off-diagonal below gs.atol is NOT snapped to zero (smooth everywhere)
    ip_tiny = space_tiny.metric.inner_product_at_identity(x, y)
    assert gs.abs(ip_tiny - ip_diag) > 1e-13
    assert gs.allclose(ip_tiny, ip_diag, atol=1e-8)


@pytest.mark.parametrize("left", [True, False])
def test_so3_nondiagonal_geodesics_depend_on_metric(left):
    """Regression test for issue #1884: distinct non-diagonal metrics yield distinct geodesics."""
    so3_a = SpecialOrthogonal(n=3, point_type="matrix", equip=False)
    so3_b = SpecialOrthogonal(n=3, point_type="matrix", equip=False)
    so3_int = SpecialOrthogonal(n=3, point_type="matrix", equip=False)

    mat_a = gs.array([[1.0, 0.3, 0.1], [0.3, 2.0, 0.4], [0.1, 0.4, 3.0]])
    mat_b = gs.array([[1.0, -0.5, 0.2], [-0.5, 2.0, -0.6], [0.2, -0.6, 3.0]])
    mat_int = gs.array([[2, 1, 0], [1, 3, 1], [0, 1, 4]])

    so3_a.equip_with_metric(InvariantMetric, metric_mat_at_identity=mat_a, left=left)
    so3_b.equip_with_metric(InvariantMetric, metric_mat_at_identity=mat_b, left=left)
    so3_int.equip_with_metric(
        InvariantMetric, metric_mat_at_identity=mat_int, left=left
    )

    rot1 = gs.eye(3)
    v0 = so3_a.lie_algebra.matrix_representation(gs.array([0.4, -0.3, 0.5]))
    rot2 = so3_a.exp(v0)
    times = gs.linspace(0.0, 1.0, 5)

    # Distinct non-diagonal metrics produce distinct exp and geodesics
    exp_a = so3_a.metric.exp(v0, rot1)
    exp_b = so3_b.metric.exp(v0, rot1)
    assert not gs.allclose(exp_a, exp_b, atol=1e-3)

    geo_a = so3_a.metric.geodesic(initial_point=rot1, end_point=rot2)(times)
    geo_b = so3_b.metric.geodesic(initial_point=rot1, end_point=rot2)(times)
    assert gs.allclose(geo_a[0], rot1, atol=1e-4)
    assert gs.allclose(geo_a[-1], rot2, atol=1e-4)
    assert gs.allclose(geo_b[0], rot1, atol=1e-4)
    assert gs.allclose(geo_b[-1], rot2, atol=1e-4)
    assert not gs.allclose(geo_a, geo_b, atol=1e-3)

    # Parallel transport along non-diagonal geodesic preserves metric norm
    u = so3_a.lie_algebra.matrix_representation(gs.array([-0.2, 0.6, 0.1]))
    u_t, end_pt = so3_a.metric.parallel_transport(
        u, rot1, direction=v0, n_steps=40, return_endpoint=True
    )
    assert gs.allclose(
        so3_a.metric.squared_norm(u, rot1),
        so3_a.metric.squared_norm(u_t, end_pt),
        atol=1e-4,
    )

    # Integer-typed non-diagonal metric matrix works cleanly
    assert so3_int.metric.inner_product_at_identity(v0, v0) > 0.0
    assert gs.allclose(
        so3_int.metric.inner_product_at_identity(
            so3_int.metric.dual_adjoint(v0, u), v0
        ),
        so3_int.metric.structure_constant(v0, v0, u),
        atol=1e-10,
    )
