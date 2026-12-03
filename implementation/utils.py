import  numpy                           as np
from    scipy.sparse                    import dia_matrix

from    psydac.linalg.basic             import LinearOperator
from    psydac.linalg.block             import BlockVectorSpace
from    psydac.linalg.direct_solvers    import BandedSolver
from    psydac.linalg.stencil           import StencilVectorSpace

def get_unit_vector_2d(v, n1, n2, pads1, pads2):

    v *= 0.0
    v._data[pads1+n1, pads2+n2] = 1.

    return v

def get_unit_vector_3d(v, n1, n2, n3, pads1, pads2, pads3):

    v *= 0.0
    v._data[pads1+n1, pads2+n2, pads3+n3] = 1.

    return v

def toarray(A):
    """Obtain a numpy array representation of a LinearOperator (2d or 3d domain, not 1d) (which has not implemented toarray())."""

    assert isinstance(A, LinearOperator)

    W = A.codomain

    W_is_block = True if isinstance(W, BlockVectorSpace) else False
    if not W_is_block:
        assert isinstance(W, StencilVectorSpace)

    A_arr = np.zeros(A.shape, dtype="float64")
    w = W.zeros()
    At = A.T

    if W_is_block:
        codomain_blocks = [W[i] for i in range(W.n_blocks)]
    else:
        codomain_blocks = (W, )

    start_index = 0
    for k, Wk in enumerate(codomain_blocks):
        w *= 0.
        v = Wk.zeros()
        dim = Wk.ndim
        if dim == 2:
            npts1, npts2 = Wk.npts
            pads1, pads2 = Wk.pads
            for n1 in range(npts1):
                for n2 in range(npts2):
                    e_n1_n2 = get_unit_vector_2d(v, n1, n2, pads1, pads2)
                    if W_is_block:
                        w[k] = e_n1_n2
                        e_n1_n2 = w
                    A_n1_n2 = At @ e_n1_n2
                    A_arr[start_index + n1*npts2+n2, :] = A_n1_n2.toarray()
            start_index += Wk.dimension
        else:
            npts1, npts2, npts3 = Wk.npts
            pads1, pads2, pads3 = Wk.pads
            for n1 in range(npts1):
                for n2 in range(npts2):
                    for n3 in range(npts3):
                        e_n1_n2_n3 = get_unit_vector_3d(v, n1, n2, n3, pads1, pads2, pads3)
                        if W_is_block:
                            w[k] = e_n1_n2_n3
                            e_n1_n2_n3 = w
                        A_n1_n2_n3 = At @ e_n1_n2_n3
                        A_arr[start_index + n1*npts2*npts3+n2*npts3+n3, :] = A_n1_n2_n3.toarray()
            start_index += Wk.dimension

    return A_arr

def toarray_1d(A):
    """
    Obtain a numpy array representation of a (1D) LinearOperator (which has not implemented toarray()).

    We fill an empty numpy array row by row by repeatedly applying unit vectors
    to the transpose of A. In order to obtain those unit vectors in Stencil format,
    we make use of an auxiliary function that takes periodicity into account.
    """

    assert isinstance(A, LinearOperator)
    W = A.codomain
    assert isinstance(W, StencilVectorSpace)

    def get_unit_vector_1d(v, periodic, n1, npts1, pads1):

        v *= 0.0
        v._data[pads1+n1] = 1.

        if periodic:
            if n1 < pads1:
                v._data[-pads1+n1] = 1.
            if n1 >= npts1-pads1:
                v._data[n1-npts1+pads1] = 1.

        return v

    periods  = W.periods
    periodic = periods[0]

    w = W.zeros()
    At = A.T

    A_arr = np.zeros(A.shape, dtype=A.dtype)

    npts1,  = W.npts
    pads1,  = W.pads
    for n1 in range(npts1):
        e_n1 = get_unit_vector_1d(w, periodic, n1, npts1, pads1)
        A_n1 = At @ e_n1
        A_arr[n1, :] = A_n1.toarray()

    return A_arr

def M_0_1d_to_bandsolver(A):
    """
    Converts the M0_0_1d StencilMatrix to a BandedSolver.

    Closely resembles BandedSolver.from_stencil_mat_1d,
    the difference being that M0_0_1d neither has a
    remove_spurious_entries() nor a toarray() function.

    """

    dmat = dia_matrix(toarray_1d(A), dtype=A.dtype)
    la   = abs(dmat.offsets.min())
    ua   = dmat.offsets.max()
    cmat = dmat.tocsr()

    A_bnd = np.zeros((1+ua+2*la, cmat.shape[1]), A.dtype)

    for i,j in zip(*cmat.nonzero()):
        A_bnd[la+ua+i-j, j] = cmat[i,j]

    return BandedSolver(ua, la, A_bnd)
