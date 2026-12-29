import math as _math

from numpy import pi


def comb(n, k):
    return _math.factorial(n) // _math.factorial(k) // _math.factorial(n - k)


def matmul_diagonal(a, b):
    """Compute the diagonal of a matrix product.

    The leading dimensions are broadcast as in matrix multiplication. Only
    entries on the main diagonal are computed.

    Parameters
    ----------
    a : array, shape=[..., m, k]
        Left matrix.
    b : array, shape=[..., k, n]
        Right matrix.

    Returns
    -------
    diagonal : array, shape=[..., min(m, n)]
        Main diagonal of the matrix product.
    """
    from geomstats import backend as gs

    if a.ndim < 2 or b.ndim < 2:
        raise ValueError("Both inputs must have at least two dimensions.")
    if a.shape[-1] != b.shape[-2]:
        raise ValueError("The inner matrix dimensions must match.")

    size = min(a.shape[-2], b.shape[-1])
    return gs.einsum("...ij,...ji->...i", a[..., :size, :], b[..., :, :size])
