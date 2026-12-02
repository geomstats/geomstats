"""Riemannian and pseudo-Riemannian metrics.

Lead author: Nina Miolane.
"""

from abc import ABC

import joblib

import geomstats.backend as gs
import geomstats.geometry as geometry
from geomstats.geometry.connection import (
    Connection,
    CoordinateConnection,
    ZeroChristoffelsMixin,
)
from geomstats.vectorization import check_is_batch, repeat_out

EPSILON = 1e-4


class RiemannianMetric(Connection, ABC):
    """Class for Riemannian and pseudo-Riemannian metrics.

    The associated Levi-Civita connection on the tangent bundle.
    """

    def __init__(self, space, signature=None):
        super().__init__(space=space)
        if signature is None:
            real_dim = 2 * space.dim if space.field == "complex" else space.dim
            signature = (real_dim, 0)
        self.signature = signature

    def __mul__(self, scalar):
        """Multiply the metric by a scalar.

        This method multiplies the (0,2) metric tensor by a scalar. Note that this does
        not scale distances by the scalar. That would require multiplication by the
        square of the scalar.

        Parameters
        ----------
        scalar : float
            The number by which to multiply the metric.

        Returns
        -------
        metric : ScalarProductMetric
            The metric multiplied by the scalar
        """
        from geomstats.geometry.scalar_product_metric import ScalarProductMetric

        if not isinstance(scalar, float):
            return NotImplemented
        if self != self._space.metric:
            raise ValueError(
                "A space must be equipped with this metric before it is scaled."
            )
        return ScalarProductMetric(self._space, scalar)

    def __rmul__(self, scalar):
        """Multiply the metric by a scalar.

        This method multiplies the (0,2) metric tensor by a scalar. Note that this does
        not scale distances by the scalar. That would require multiplication by the
        square of the scalar.

        Parameters
        ----------
        scalar : float
            The number by which to multiply the metric.

        Returns
        -------
        metric : ScalarProductMetric
            The metric multiplied by the scalar.
        """
        return self * scalar

    def metric_matrix(self, base_point=None):
        """Metric matrix at the tangent space at a base point.

        Matrix of the inner product in the representation of tangent vectors.
        If points are not represented in a chart (e.g. they live in an
        ambient space), only its action on tangent vectors is meaningful:
        it is not unique, and its derivatives do not describe the metric.

        Parameters
        ----------
        base_point : array-like, shape=[..., dim]
            Base point.

        Returns
        -------
        mat : array-like, shape=[..., dim, dim]
            Inner-product matrix.
        """
        raise NotImplementedError(
            "The computation of the metric matrix is not implemented."
        )

    def cometric_matrix(self, base_point=None):
        """Inner co-product matrix at the cotangent space at a base point.

        This represents the cometric matrix, i.e. the inverse of the
        metric matrix.

        Parameters
        ----------
        base_point : array-like, shape=[..., dim]
            Base point.

        Returns
        -------
        cometric_matrix : array-like, shape=[..., dim, dim]
            Inverse of inner-product matrix.
        """
        metric_matrix = self.metric_matrix(base_point)
        return gs.linalg.inv(metric_matrix)

    def inner_product(self, tangent_vec_a, tangent_vec_b, base_point=None):
        """Inner product between two tangent vectors at a base point.

        Parameters
        ----------
        tangent_vec_a: array-like, shape=[..., dim]
            Tangent vector at base point.
        tangent_vec_b: array-like, shape=[..., dim]
            Tangent vector at base point.
        base_point: array-like, shape=[..., dim]
            Base point.

        Returns
        -------
        inner_product : array-like, shape=[...,]
            Inner-product.
        """
        inner_prod_mat = self.metric_matrix(base_point)
        return gs.real(
            gs.vecdot(tangent_vec_a, gs.matvec(inner_prod_mat, tangent_vec_b))
        )

    def inner_coproduct(self, cotangent_vec_a, cotangent_vec_b, base_point=None):
        """Compute inner coproduct between two cotangent vectors at base point.

        This is the inner product associated to the cometric matrix.

        Parameters
        ----------
        cotangent_vec_a : array-like, shape=[..., dim]
            Cotangent vector at ``base_point``.
        cotangent_vec_b : array-like, shape=[..., dim]
            Cotangent vector at ``base_point``.
        base_point : array-like, shape=[..., dim]
            Point on the manifold.

        Returns
        -------
        inner_coproduct : float
            Inner coproduct between the two cotangent vectors.
        """
        cometric_mat = self.cometric_matrix(base_point)
        return gs.real(
            gs.vecdot(cotangent_vec_a, gs.matvec(cometric_mat, cotangent_vec_b))
        )

    def hamiltonian(self, state):
        r"""Compute the hamiltonian energy associated to the cometric.

        The Hamiltonian at state :math:`(q, p)` is defined by

        .. math::
            H(q, p) = \frac{1}{2} <p, p>_q

        where :math:`<\cdot, \cdot>_q` is the cometric at :math:`q`.

        Parameters
        ----------
        state : tuple of arrays
            Position and momentum variables. The position is a point on the
            manifold, while the momentum is cotangent vector.

        Returns
        -------
        energy : float
            Hamiltonian energy at `state`.
        """
        position, momentum = state
        return 1.0 / 2 * self.inner_coproduct(momentum, momentum, position)

    def squared_norm(self, vector, base_point=None):
        """Compute the square of the norm of a vector.

        Squared norm of a vector associated to the inner product
        at the tangent space at a base point.

        Parameters
        ----------
        vector : array-like, shape=[..., dim]
            Vector.
        base_point : array-like, shape=[..., dim]
            Base point.

        Returns
        -------
        sq_norm : array-like, shape=[...,]
            Squared norm.
        """
        return self.inner_product(vector, vector, base_point)

    def norm(self, vector, base_point=None):
        """Compute norm of a vector.

        Norm of a vector associated to the inner product
        at the tangent space at a base point.

        Note: This only works for positive-definite
        Riemannian metrics and inner products.

        Parameters
        ----------
        vector : array-like, shape=[..., dim]
            Vector.
        base_point : array-like, shape=[..., dim]
            Base point.

        Returns
        -------
        norm : array-like, shape=[...,]
            Norm.
        """
        sq_norm = self.squared_norm(vector, base_point)
        return gs.sqrt(sq_norm)

    def normalize(self, vector, base_point=None):
        """Normalize tangent vector at a given point.

        Parameters
        ----------
        vector : array-like, shape=[..., dim]
            Tangent vector at base_point.
        base_point : array-like, shape=[..., dim]
            Point.

        Returns
        -------
        normalized_vector : array-like, shape=[..., dim]
            Unit tangent vector at base_point.
        """
        norm = self.norm(vector, base_point)
        norm = gs.where(norm == 0, gs.ones(norm.shape), norm)
        indices = "ijk"[: self._space.point_ndim]
        return gs.einsum(f"...{indices},...->...{indices}", vector, 1 / norm)

    def random_unit_tangent_vec(self, base_point=None, n_vectors=1):
        """Generate a random unit tangent vector at a given point.

        Parameters
        ----------
        base_point : array-like, shape=[..., dim]
            Point.
        n_vectors : float
            Number of vectors to be generated at base_point.
            For vectorization purposes n_vectors can be greater than 1 iff
            base_point consists of a single point.

        Returns
        -------
        normalized_vector : array-like, shape=[..., n_vectors, dim]
            Random unit tangent vector at base_point.
        """
        is_batch = check_is_batch(self._space.point_ndim, base_point)
        if is_batch and n_vectors > 1:
            raise ValueError(
                "Several tangent vectors is only applicable to a single base point."
            )
        random_vector = self._space.random_tangent_vec(
            base_point=base_point, n_samples=n_vectors
        )
        return self.normalize(random_vector, base_point)

    def squared_dist(self, point_a, point_b):
        """Squared geodesic distance between two points.

        Parameters
        ----------
        point_a : array-like, shape=[..., dim]
            Point.
        point_b : array-like, shape=[..., dim]
            Point.

        Returns
        -------
        sq_dist : array-like, shape=[...,]
            Squared distance.
        """
        log = self.log(point=point_b, base_point=point_a)

        return self.squared_norm(vector=log, base_point=point_a)

    def dist(self, point_a, point_b):
        """Geodesic distance between two points.

        Note: It only works for positive definite
        Riemannian metrics.

        Parameters
        ----------
        point_a : array-like, shape=[..., dim]
            Point.
        point_b : array-like, shape=[..., dim]
            Point.

        Returns
        -------
        dist : array-like, shape=[...,]
            Distance.
        """
        sq_dist = self.squared_dist(point_a, point_b)
        return gs.sqrt(sq_dist)

    def dist_broadcast(self, point_a, point_b):
        """Compute the geodesic distance between points.

        If n_samples_a == n_samples_b then dist is the element-wise
        distance result of a point in points_a with the point from
        points_b of the same index. If n_samples_a not equal to
        n_samples_b then dist is the result of applying geodesic
        distance for each point from points_a to all points from
        points_b.

        Parameters
        ----------
        point_a : array-like, shape=[n_samples_a, dim]
            Set of points in the Poincare ball.
        point_b : array-like, shape=[n_samples_b, dim]
            Second set of points in the Poincare ball.

        Returns
        -------
        dist : array-like, \
            shape=[n_samples_a, dim] or [n_samples_a, n_samples_b, dim]
            Geodesic distance between the two points.
        """
        ndim = len(self._space.shape)

        if point_a.shape[-ndim:] != point_b.shape[-ndim:]:
            raise ValueError("Manifold dimensions not equal")

        if ndim in (point_a.ndim, point_b.ndim) or (point_a.shape == point_b.shape):
            return self.dist(point_a, point_b)

        n_samples = point_a.shape[0] * point_b.shape[0]
        point_a_broadcast, point_b_broadcast = gs.broadcast_arrays(
            point_a[:, None], point_b[None, ...]
        )

        point_a_flatten = gs.reshape(
            point_a_broadcast, (n_samples,) + point_a.shape[-ndim:]
        )
        point_b_flatten = gs.reshape(
            point_b_broadcast, (n_samples,) + point_a.shape[-ndim:]
        )

        dist = self.dist(point_a_flatten, point_b_flatten)
        dist = gs.reshape(dist, (point_a.shape[0], point_b.shape[0]))
        return gs.squeeze(dist)

    def dist_pairwise(self, points, n_jobs=1, **joblib_kwargs):
        """Compute the pairwise distance between points.

        Parameters
        ----------
        points : array-like, shape=[n_samples, dim]
            Set of points in the manifold.
        n_jobs : int
            Number of jobs to run in parallel, using joblib. Note that a
            higher number of jobs may not be beneficial when one computation
            of a geodesic distance is cheap.
            Optional. Default: 1.
        **joblib_kwargs : dict
            Keyword arguments to joblib.Parallel

        Returns
        -------
        dist : array-like, shape=[n_samples, n_samples]
            Pairwise distance matrix between all the points.

        See Also
        --------
        `joblib documentations <https://joblib.readthedocs.io/en/latest/>`_
        """
        n_samples = points.shape[0]
        rows, cols = gs.triu_indices(n_samples)

        @joblib.delayed
        @joblib.wrap_non_picklable_objects
        def pickable_dist(x, y):
            """Wrap distance function to make it pickable."""
            return self.dist(x, y)

        pool = joblib.Parallel(n_jobs=n_jobs, **joblib_kwargs)
        out = pool(pickable_dist(points[i], points[j]) for i, j in zip(rows, cols))

        return geometry.symmetric_matrices.SymmetricMatrices.matrix_representation(
            gs.array(out)
        )

    def diameter(self, points):
        """Give the distance between two farthest points.

        Distance between the two points that are farthest away from each other
        in points.

        Parameters
        ----------
        points : array-like, shape=[..., dim]
            Points.

        Returns
        -------
        diameter : float
            Distance between two farthest points.
        """
        diameter = 0.0
        n_points = points.shape[0]

        for i in range(n_points - 1):
            dist_to_neighbors = self.dist(points[i, :], points[i + 1 :, :])
            dist_to_farthest_neighbor = gs.amax(dist_to_neighbors)
            diameter = gs.maximum(diameter, dist_to_farthest_neighbor)

        return diameter

    def closest_neighbor_index(self, point, neighbors):
        """Closest neighbor of point among neighbors.

        Parameters
        ----------
        point : array-like, shape=[..., dim]
            Point.
        neighbors : array-like, shape=[n_neighbors, dim]
            Neighbors.

        Returns
        -------
        closest_neighbor_index : int
            Index of closest neighbor.
        """
        n_points = point.shape[0] if gs.ndim(point) == gs.ndim(neighbors) else 1
        n_neighbors = neighbors.shape[0]

        if n_points > 1 and n_neighbors > 1:
            neighbors = gs.repeat(neighbors, n_points, axis=0)

            point = gs.concatenate([point for _ in range(n_neighbors)])

        closest_neighbor_index = gs.argmin(
            gs.matrix_transpose(
                gs.reshape(self.dist(point, neighbors), (n_neighbors, n_points)),
            ),
            axis=1,
        )

        if n_points == 1:
            return closest_neighbor_index[0]

        return closest_neighbor_index

    def normal_basis(self, basis, base_point=None):
        """Normalize the basis with respect to the metric.

        This corresponds to a renormalization of each basis vector.

        Parameters
        ----------
        basis : array-like, shape=[..., n_vectors, *point_shape]
            Basis of tangent vectors to normalize.
        base_point : array-like, shape=[..., *point_shape]
            Base point. Its leading axes must broadcast with those of basis.

        Returns
        -------
        basis : array-like, shape=[..., n_vectors, *point_shape]
            Basis with each vector normalized using the metric at base_point.
        """
        norms = self.squared_norm(basis, base_point)
        scales = gs.reshape(
            1.0 / gs.sqrt(norms), norms.shape + (1,) * self._space.point_ndim
        )
        return scales * basis

    def sectional_curvature(self, tangent_vec_a, tangent_vec_b, base_point=None):
        r"""Compute the sectional curvature.

        In the literature sectional curvature is noted K.

        For two orthonormal tangent vectors :math:`x,y` at a base point,
        the sectional curvature is defined by :math:`K(x,y) = <R(x, y)x, y>`.

        For non-orthonormal vectors, it is
        :math:`K(x,y) = <R(x, y)y, x> / (<x, x><y, y> - <x, y>^2)`.

        sectional_curvature(X, Y, P) = K(X,Y) where X, Y are tangent vectors
        at base point P.

        The information manifold of multinomial distributions has constant
        sectional curvature given by :math:`K = 2 \sqrt{n}`.

        Parameters
        ----------
        tangent_vec_a : array-like, shape=[..., dim]
            Tangent vector at ``base_point``.
        tangent_vec_b : array-like, shape=[..., dim]
            Tangent vector at ``base_point``.
        base_point : array-like, shape=[..., dim]
            Point in the manifold.

        Returns
        -------
        sectional_curvature : array-like, shape=[...,]
            Sectional curvature at ``base_point``.
        """
        if self._space.dim == 1:
            raise ValueError(
                "Sectional curvature is not defined for 1-dimensional manifolds."
            )

        curvature = self.curvature(
            tangent_vec_a, tangent_vec_b, tangent_vec_b, base_point
        )
        sectional = self.inner_product(curvature, tangent_vec_a, base_point)
        norm_a = self.squared_norm(tangent_vec_a, base_point)
        norm_b = self.squared_norm(tangent_vec_b, base_point)
        inner_ab = self.inner_product(tangent_vec_a, tangent_vec_b, base_point)
        normalization_factor = norm_a * norm_b - inner_ab**2
        return gs.divide(sectional, normalization_factor, ignore_div_zero=True)

    def scalar_curvature(self, base_point=None):
        r"""Compute scalar curvature at base_point.

        In the literature scalar_curvature is noted S and writes:
        :math:`S = g^{ij} Ric_{ij}`,
        with Einstein notation, where we recognize the trace of the Ricci
        tensor according to the Riemannian metric :math:`g`.

        Parameters
        ----------
        base_point :  array-like, shape=[..., dim]
            Point on the manifold.

        Returns
        -------
        curvature : array-like, shape=[...,]
            Scalar curvature.
        """
        raise NotImplementedError("The scalar curvature is not implemented.")

    def injectivity_radius(self, base_point=None):
        """Compute the radius of the injectivity domain.

        This is is the supremum of radii r for which the exponential map is a
        diffeomorphism from the open ball of radius r centered at the base
        point onto its image.

        Parameters
        ----------
        base_point : array-like, shape=[..., {dim, [n, m]}]
            Point on the manifold.

        Returns
        -------
        radius : array-like, shape=[...,]
            Injectivity radius.
        """
        raise NotImplementedError("The injectivity range is not implemented yet.")

    def flat(self, tangent_vec, base_point=None):
        """Map a tangent vector to a covector.

        Parameters
        ----------
        tangent_vec : array-like, shape=[..., *shape]
            Tangent vector at base point.
        base_point : array-like, shape=[..., *shape]
            Base point.

        Returns
        -------
        cotangent_vec : array-like, shape=[..., *shape]
            Covector at base point.
        """
        raise NotImplementedError("The flat map is not implemented.")

    def sharp(self, cotangent_vec, base_point=None):
        """Map a covector to a tangent vector.

        Inverse of :meth:`flat`.

        Parameters
        ----------
        cotangent_vec : array-like, shape=[..., *shape]
            Covector at base point.
        base_point : array-like, shape=[..., *shape]
            Base point.

        Returns
        -------
        tangent_vec : array-like, shape=[..., *shape]
            Tangent vector at base point.
        """
        raise NotImplementedError("The sharp map is not implemented.")


class CoordinateRiemannianMetric(RiemannianMetric, CoordinateConnection, ABC):
    """Class for Riemannian and pseudo-Riemannian metrics given in a chart.

    Points are represented by their ``dim`` coordinates, and the metric matrix
    is computed in these coordinates. The Christoffel symbols of the
    Levi-Civita connection follow from the derivatives of the metric matrix.
    """

    def inner_product_derivative_matrix(self, base_point=None):
        r"""Compute derivative of the inner prod matrix at base point.

        Writing :math:`g_{ij}` the inner-product matrix at base point,
        this computes :math:`mat_{ijk} = \partial_k g_{ij}`, where the
        index k of the derivation is put last.

        Parameters
        ----------
        base_point : array-like, shape=[..., dim]
            Base point.

        Returns
        -------
        metric_derivative : array-like, shape=[..., dim, dim, dim]
            Derivative of the inner-product matrix, where the index
            k of the derivation is last: :math:`mat_{ijk} = \partial_k g_{ij}`.
        """
        return gs.autodiff.jacobian(self.metric_matrix)(base_point)

    def christoffels(self, base_point=None):
        r"""Compute Christoffel symbols of the Levi-Civita connection.

        The Koszul formula defining the Levi-Civita connection gives the
        expression of the Christoffel symbols with respect to the metric:
        :math:`\Gamma^k_{ij}(p) = \frac{1}{2} g^{lk}(
        \partial_i g_{jl} + \partial_j g_{li} - \partial_l g_{ij})`,
        where:

        - :math:`p` represents the base point, and
        - :math:`g` represents the Riemannian metric tensor.

        Note that the function computing the derivative of the metric matrix
        puts the index of the derivation last.

        Parameters
        ----------
        base_point: array-like, shape=[..., dim]
            Base point.

        Returns
        -------
        christoffels: array-like, shape=[..., dim, dim, dim]
            Christoffel symbols, where the contravariant index is first.
        """
        cometric_mat_at_point = self.cometric_matrix(base_point)
        metric_derivative_at_point = self.inner_product_derivative_matrix(base_point)

        term_1 = gs.einsum(
            "...lk,...jli->...kij", cometric_mat_at_point, metric_derivative_at_point
        )
        term_2 = gs.einsum(
            "...lk,...lij->...kij", cometric_mat_at_point, metric_derivative_at_point
        )
        term_3 = -gs.einsum(
            "...lk,...ijl->...kij", cometric_mat_at_point, metric_derivative_at_point
        )

        return 0.5 * (term_1 + term_2 + term_3)

    def covariant_riemann_tensor(self, base_point=None):
        r"""Compute purely covariant version of Riemannian tensor at base_point.

        In the literature the covariant riemannian tensor is noted :math:`R_{ijkl}`.

        Convention used in the literature (tensor index notation, ref. Wikipedia) is:
        :math:`R_{ijkl} = <R(x_k, x_l)x_j, x_i>`
        where :math:`x_i` is the i-th basis vector of the tangent space at base point.

        In other words:
        [cov_riemann_tensor]_{ijkl} = [metric_matrix]_{im} [riemann_tensor]_{jkl}^m

        Parameters
        ----------
        base_point :  array-like, shape=[..., dim]
            Point on the manifold.

        Returns
        -------
        covariant_tensor : array-like, shape=[..., dim, dim, dim, dim]
            covariant_riemann_tensor[..., i, j, k, l] = R_{ijkl}
            Covariant version of Riemannian curvature tensor.
        """
        riemann_tensor = self.riemann_tensor(base_point)
        metric = self.metric_matrix(base_point)
        return gs.einsum("...ij, ...klmj->...iklm", metric, riemann_tensor)

    def scalar_curvature(self, base_point=None):
        r"""Compute scalar curvature at base_point.

        In the literature scalar_curvature is noted S and writes:
        :math:`S = g^{ij} Ric_{ij}`,
        with Einstein notation, where we recognize the trace of the Ricci
        tensor according to the Riemannian metric :math:`g`.

        Parameters
        ----------
        base_point :  array-like, shape=[..., dim]
            Point on the manifold.

        Returns
        -------
        curvature : array-like, shape=[...,]
            Scalar curvature.
        """
        ricci_tensor = self.ricci_tensor(base_point)
        cometric_matrix = self.cometric_matrix(base_point)
        return gs.einsum("...ij, ...ij -> ...", cometric_matrix, ricci_tensor)

    def flat(self, tangent_vec, base_point=None):
        """Map a tangent vector to a covector.

        This is the multiplication by the metric matrix.

        Parameters
        ----------
        tangent_vec : array-like, shape=[..., dim]
            Tangent vector at base point.
        base_point : array-like, shape=[..., dim]
            Base point.

        Returns
        -------
        cotangent_vec : array-like, shape=[..., dim]
            Covector at base point.
        """
        return gs.einsum(
            "...ij,...j->...i", self.metric_matrix(base_point), tangent_vec
        )

    def sharp(self, cotangent_vec, base_point=None):
        """Map a covector to a tangent vector.

        This is the multiplication by the cometric matrix. Inverse of
        :meth:`flat`.

        Parameters
        ----------
        cotangent_vec : array-like, shape=[..., dim]
            Covector at base point.
        base_point : array-like, shape=[..., dim]
            Base point.

        Returns
        -------
        tangent_vec : array-like, shape=[..., dim]
            Tangent vector at base point.
        """
        return gs.einsum(
            "...ij,...j->...i", self.cometric_matrix(base_point), cotangent_vec
        )


class ConstantMetricMatrixRiemannianMetric(
    ZeroChristoffelsMixin, CoordinateRiemannianMetric
):
    """Class for metrics whose matrix is constant in the chart.

    The Christoffel symbols of the Levi-Civita connection vanish, and the
    metric is flat.

    Parameters
    ----------
    space : Manifold object
        M in the tuple (M, g).
    metric_matrix : array-like, shape=[dim, dim]
        Metric matrix.
        Optional, default: identity.
    signature : tuple
        Signature of the metric.
        Optional, default: (dim, 0).
    """

    def __init__(self, space, metric_matrix=None, signature=None):
        super().__init__(space, signature=signature)
        if metric_matrix is None:
            metric_matrix = gs.eye(space.dim)

        expected_shape = (space.dim, space.dim)
        if metric_matrix.shape != expected_shape:
            raise ValueError(
                f"metric_matrix shape is {metric_matrix.shape};"
                f"expected: {expected_shape}"
            )
        self.metric_matrix_ = metric_matrix

    def metric_matrix(self, base_point=None):
        """Metric matrix at the tangent space at a base point.

        Parameters
        ----------
        base_point : array-like, shape=[..., dim]
            Base point.

        Returns
        -------
        mat : array-like, shape=[..., dim, dim]
            Inner-product matrix.
        """
        dim = self._space.dim
        return repeat_out(
            self._space.point_ndim,
            gs.copy(self.metric_matrix_),
            base_point,
            out_shape=(dim, dim),
        )

    def cometric_matrix(self, base_point=None):
        """Inner co-product matrix at the cotangent space at a base point.

        Parameters
        ----------
        base_point : array-like, shape=[..., dim]
            Base point.

        Returns
        -------
        cometric_matrix : array-like, shape=[..., dim, dim]
            Inverse of inner-product matrix.
        """
        dim = self._space.dim
        return repeat_out(
            self._space.point_ndim,
            gs.linalg.inv(self.metric_matrix_),
            base_point,
            out_shape=(dim, dim),
        )

    def inner_product_derivative_matrix(self, base_point=None):
        r"""Compute derivative of the inner prod matrix at base point.

        Parameters
        ----------
        base_point : array-like, shape=[..., dim]
            Base point.

        Returns
        -------
        metric_derivative : array-like, shape=[..., dim, dim, dim]
            Derivative of the inner-product matrix, where the index
            k of the derivation is last: :math:`mat_{ijk} = \partial_k g_{ij}`.
        """
        dim = self._space.dim
        shape = (dim, dim, dim)
        return repeat_out(
            self._space.point_ndim, gs.zeros(shape), base_point, out_shape=shape
        )

    def flat(self, tangent_vec, base_point=None):
        """Map a tangent vector to a covector.

        The metric matrix is independent of the base point, so it is not
        repeated along the batch.

        Parameters
        ----------
        tangent_vec : array-like, shape=[..., dim]
            Tangent vector at base point.
        base_point : array-like, shape=[..., dim]
            Base point.
            Optional, default: None.

        Returns
        -------
        cotangent_vec : array-like, shape=[..., dim]
            Covector at base point.
        """
        cotangent_vec = gs.matvec(self.metric_matrix_, tangent_vec)

        return repeat_out(
            self._space.point_ndim,
            cotangent_vec,
            tangent_vec,
            base_point,
            out_shape=self._space.shape,
        )

    def sharp(self, cotangent_vec, base_point=None):
        """Map a covector to a tangent vector.

        Inverse of :meth:`flat`.

        Parameters
        ----------
        cotangent_vec : array-like, shape=[..., dim]
            Covector at base point.
        base_point : array-like, shape=[..., dim]
            Base point.
            Optional, default: None.

        Returns
        -------
        tangent_vec : array-like, shape=[..., dim]
            Tangent vector at base point.
        """
        tangent_vec = gs.matvec(gs.linalg.inv(self.metric_matrix_), cotangent_vec)

        return repeat_out(
            self._space.point_ndim,
            tangent_vec,
            cotangent_vec,
            base_point,
            out_shape=self._space.shape,
        )


class MetricAtPoint:
    """Geometry of a Riemannian metric at a distinguished point.

    The operations are only defined at the distinguished point, so they do
    not receive a base point. Operations that are not implemented raise a
    ``NotImplementedError``.

    Parameters
    ----------
    space : Manifold
        Manifold.
    point : array-like, shape=[*point_shape]
        Distinguished point at which the geometry is known.
    """

    def __init__(self, space, point):
        self._space = space
        self.point = point

    def inner_product(self, tangent_vec_a, tangent_vec_b):
        """Compute the inner product at the distinguished point.

        Parameters
        ----------
        tangent_vec_a : array-like, shape=[..., *point_shape]
            Tangent vector at the distinguished point.
        tangent_vec_b : array-like, shape=[..., *point_shape]
            Tangent vector at the distinguished point.

        Returns
        -------
        inner_product : array-like, shape=[...,]
            Inner product.
        """
        raise NotImplementedError("The inner product is not implemented.")

    def squared_norm(self, vector):
        """Compute the squared norm of a vector at the distinguished point.

        Parameters
        ----------
        vector : array-like, shape=[..., *point_shape]
            Tangent vector at the distinguished point.

        Returns
        -------
        sq_norm : array-like, shape=[...,]
            Squared norm.
        """
        return self.inner_product(vector, vector)

    def norm(self, vector):
        """Compute the norm of a vector at the distinguished point.

        Parameters
        ----------
        vector : array-like, shape=[..., *point_shape]
            Tangent vector at the distinguished point.

        Returns
        -------
        norm : array-like, shape=[...,]
            Norm.
        """
        return gs.sqrt(self.squared_norm(vector))

    def exp(self, tangent_vec):
        """Compute the exponential map at the distinguished point.

        Parameters
        ----------
        tangent_vec : array-like, shape=[..., *point_shape]
            Tangent vector at the distinguished point.

        Returns
        -------
        exp : array-like, shape=[..., *point_shape]
            Point on the manifold.
        """
        raise NotImplementedError("The exponential map is not implemented.")

    def log(self, point):
        """Compute the logarithm map at the distinguished point.

        Parameters
        ----------
        point : array-like, shape=[..., *point_shape]
            Point on the manifold.

        Returns
        -------
        log : array-like, shape=[..., *point_shape]
            Tangent vector at the distinguished point.
        """
        raise NotImplementedError("The logarithm map is not implemented.")

    def squared_dist(self, point):
        """Compute the squared distance from the distinguished point.

        It is the squared norm of the logarithm map.

        Parameters
        ----------
        point : array-like, shape=[..., *point_shape]
            Point on the manifold.

        Returns
        -------
        sq_dist : array-like, shape=[...,]
            Squared distance between the distinguished point and the point.
        """
        return self.squared_norm(self.log(point))

    def dist(self, point):
        """Compute the distance from the distinguished point.

        Parameters
        ----------
        point : array-like, shape=[..., *point_shape]
            Point on the manifold.

        Returns
        -------
        dist : array-like, shape=[...,]
            Distance between the distinguished point and the point.
        """
        return gs.sqrt(self.squared_dist(point))

    def curvature(self, tangent_vec_a, tangent_vec_b, tangent_vec_c):
        r"""Compute the Riemann curvature map at the distinguished point.

        For three tangent vectors :math:`X, Y, Z`, the curvature is
        :math:`R(X, Y)Z = \nabla_{[X,Y]}Z - \nabla_X\nabla_Y Z
        + \nabla_Y\nabla_X Z`.

        Parameters
        ----------
        tangent_vec_a : array-like, shape=[..., *point_shape]
            Tangent vector at the distinguished point.
        tangent_vec_b : array-like, shape=[..., *point_shape]
            Tangent vector at the distinguished point.
        tangent_vec_c : array-like, shape=[..., *point_shape]
            Tangent vector at the distinguished point.

        Returns
        -------
        curvature : array-like, shape=[..., *point_shape]
            Tangent vector at the distinguished point.
        """
        raise NotImplementedError("The curvature is not implemented.")

    def curvature_derivative(
        self, tangent_vec_a, tangent_vec_b, tangent_vec_c, tangent_vec_d
    ):
        r"""Compute the covariant derivative of the curvature at the point.

        For four tangent vectors :math:`H, X, Y, Z`, it is
        :math:`(\nabla_H R)(X, Y)Z`.

        Parameters
        ----------
        tangent_vec_a : array-like, shape=[..., *point_shape]
            Tangent vector at the distinguished point.
        tangent_vec_b : array-like, shape=[..., *point_shape]
            Tangent vector at the distinguished point.
        tangent_vec_c : array-like, shape=[..., *point_shape]
            Tangent vector at the distinguished point.
        tangent_vec_d : array-like, shape=[..., *point_shape]
            Tangent vector at the distinguished point.

        Returns
        -------
        curvature_derivative : array-like, shape=[..., *point_shape]
            Tangent vector at the distinguished point.
        """
        raise NotImplementedError(
            "The covariant derivative of the curvature is not implemented."
        )

    def sectional_curvature(self, tangent_vec_a, tangent_vec_b):
        """Compute the sectional curvature at the distinguished point.

        Parameters
        ----------
        tangent_vec_a : array-like, shape=[..., *point_shape]
            Tangent vector at the distinguished point.
        tangent_vec_b : array-like, shape=[..., *point_shape]
            Tangent vector at the distinguished point.

        Returns
        -------
        sectional_curvature : array-like, shape=[...,]
            Sectional curvature at the distinguished point.
        """
        raise NotImplementedError("The sectional curvature is not implemented.")

    def injectivity_radius(self):
        """Compute the injectivity radius at the distinguished point.

        Returns
        -------
        radius : array-like, shape=[]
            Injectivity radius.
        """
        raise NotImplementedError("The injectivity radius is not implemented.")
