import  os
import  numpy                        as np
from    scipy.sparse                 import dia_matrix

from    pyccel                       import epyccel

from    sympde.calculus              import inner
from    sympde.expr                  import BilinearForm, integral
from    sympde.topology              import ScalarFunctionSpace, VectorFunctionSpace, Line, elements_of

from    psydac.api.discretization    import discretize
from    psydac.ddm.cart              import DomainDecomposition
from    psydac.fem.projectors        import DirichletProjector
from    psydac.fem.splines           import SplineSpace
from    psydac.fem.tensor            import TensorFemSpace
from    psydac.fem.vector            import VectorFemSpace
from    psydac.linalg.basic          import IdentityOperator
from    psydac.linalg.block          import BlockLinearOperator
from    psydac.linalg.direct_solvers import BandedSolver
from    psydac.linalg.kron           import KroneckerLinearSolver
from    psydac.linalg.stencil        import StencilMatrix

from    implementation.utils         import M_0_1d_to_bandsolver

def to_bnd(A):

    dmat = dia_matrix(A.toarray(), dtype=A.dtype)
    la   = abs(dmat.offsets.min())
    ua   = dmat.offsets.max()
    cmat = dmat.tocsr()

    A_bnd = np.zeros((1+ua+2*la, cmat.shape[1]), A.dtype)

    for i,j in zip(*cmat.nonzero()):
        A_bnd[la+ua+i-j, j] = cmat[i,j]

    return A_bnd, la, ua

def matrix_to_bandsolver(A):
    A.remove_spurious_entries()
    A_bnd, la, ua = to_bnd(A)
    return BandedSolver(ua, la, A_bnd)

def get_scalar_space_pairing_matrix_inverse(domain_space, codomain_space, pairing_matrices_1d):
    block_solvers       = [matrix_to_bandsolver(W_1d) if isinstance(W_1d, StencilMatrix) else M_0_1d_to_bandsolver(W_1d) for W_1d in pairing_matrices_1d]
    pairing_matrix_inv  = KroneckerLinearSolver(domain_space, codomain_space, block_solvers)
    return pairing_matrix_inv

def get_vector_space_pairing_matrix_inverse(domain_space, codomain_space, pairing_matrices_1d):    
    block_solvers           = [[matrix_to_bandsolver(W_1d) if isinstance(W_1d, StencilMatrix) else M_0_1d_to_bandsolver(W_1d) for W_1d in pms_1d_i] for pms_1d_i in pairing_matrices_1d]
    pairing_matrix_inverses = [KroneckerLinearSolver(ds_i, cds_i, bs_i) for ds_i, cds_i, bs_i in zip(domain_space, codomain_space, block_solvers)]

    blocks           = [[None for _ in pairing_matrix_inverses] for _ in pairing_matrix_inverses]
    for i, pmi_i in enumerate(pairing_matrix_inverses):
        blocks[i][i] = pmi_i

    pairing_matrix_inverse  = BlockLinearOperator(domain_space, codomain_space, blocks)
    return pairing_matrix_inverse

def _get_W1_assembly_text():
    code = \
        '''def assemble_W1(global_test_basis : "float64[:,:,:,:]", 
                global_trial_basis : "float64[:,:,:,:]", 
                global_span_v : "int64[:]", 
                test_p : "int64", 
                trial_p : "int64", 
                n_element : "int64", 
                nq : "int64", 
                pad : "int64", 
                g_mat : "float64[:,:]"):

    from numpy import zeros

    l_mat = zeros((test_p+1, 2 * trial_p + 1), dtype='float64')

    for k in range(n_element):
        l_mat[:] = 0.0
        local_span_v = global_span_v[k]

        for i in range(test_p+1):
            for j in range(trial_p+1):
                c = 0.0
                for q in range(nq):
                    v1 = global_test_basis [k, i, 0, q]
                    u1 = global_trial_basis[k, j, 0, q]
                    c += u1*v1

                l_mat[i, trial_p - i + j] = c
        g_mat[pad + local_span_v - test_p:1 + pad + local_span_v,:] += l_mat[:,:]

    return'''
    return code

def create_pairing_matrix_assembly_files():

    if not os.path.isdir('__psydac__'):
        os.makedirs('__psydac__')
        f = open('__psydac__/__init__.py', 'w')
        f.close()

    code = _get_W1_assembly_text()
    filename = f'__psydac__/assemble_W1.py'
    f = open(filename, 'w')
    f.writelines(code)
    f.close()

def get_dual_space_kind(space_kind):

    if space_kind in ('h1', 'l2'):
        out = 'l2' if space_kind == 'h1' else 'h1'
    elif space_kind in ('hcurl', 'hdiv'):
        out = 'hdiv' if space_kind == 'hcurl' else 'hcurl'
    else:
        raise ValueError(f'{space_kind = } not understood.')
    
    return out

def get_1d_W1_d(domain_h, xi, dual_degree, hom_bc=False):
    """
    Assemble the pairing matrix mapping from the dual V1 (L2, degree p-1) to the primal V0 (H1, degree p-1).

    Parameters
    ----------
    domain_h: ...Geometry
        Corresponding to the discrete physical 2D or 3D domain

    xi: int
        0, 1, or 2. Corresponding to x1, x2 or x3 (respectively x, y or z)

    dual_degree: list | tuple
        of ints. Degrees of first space in dual sequence

    hom_bc : bool
        Set to True if you want to obtain a WHAM preconditioner for the regularized mass matrix M_0 = DP @ M @ DP + (I - DP).
    
    """

    ncells,     = domain_h.ncells.values()
    periodic,   = domain_h.periodic.values()

    n           = ncells[xi]
    P           = periodic[xi]
    d           = dual_degree[xi]

    try:
        from __psydac__.assemble_W1 import assemble_W1
    except:
        create_pairing_matrix_assembly_files()
        from __psydac__.assemble_W1 import assemble_W1
    assemble       = epyccel(assemble_W1, language='fortran')

    domain         = domain_h.domain
    logical_domain = domain.logical_domain
    if xi == 0:
        bounds = logical_domain.bounds1
    else:
        bounds = logical_domain.bounds2 if xi == 1 else logical_domain.bounds3
    domain_1d      = Line('L', bounds=bounds)
    V1             = ScalarFunctionSpace('V1', domain_1d, kind='l2')        # V1 of dual sequence
    V0             = ScalarFunctionSpace('V0', domain_1d, kind='h1')        # V0 of primal sequence
    u1, v1         = elements_of(V1, names='u1, v1')
    u0, v0         = elements_of(V0, names='u0, v0')
    m1             = BilinearForm((u1, v1), integral(domain_1d, u1*v1))     # will be used to obtain basis function values only
    w1             = BilinearForm((u0, v0), integral(domain_1d, u0*v0))     # will be used to write into (and for most of its args)

    domain_1d_h    = discretize(domain_1d, ncells=[n, ], periodic=[P,])
    V0h            = discretize(V0, domain_1d_h, degree=[d-1, ])            # primal degree = p-1
    V1h            = discretize(V1, domain_1d_h, degree=[d, ], basis='M')   # dual degree = p, also M-splines for l2 space
    m1h            = discretize(m1, domain_1d_h, (V1h, V1h))
    w1h            = discretize(w1, domain_1d_h, (V0h, V0h))

    trial_basis    = m1h._args[1]

    S              = StencilMatrix(V0h.coeff_space, V0h.coeff_space)
    w1h._matrix    = S

    args           = w1h._args
    new_args       = (args[0], trial_basis, args[2], args[4], np.int64(d-1), args[6], np.int64(d), args[8], S._data)
    w1h._args      = new_args

    w1h._func      = assemble

    W1_d_xi        = w1h.assemble()

    if hom_bc:
        DP = DirichletProjector(V0h)
        I  = IdentityOperator(V0h.coeff_space)
        if DP.bcs != ():
            W1_d_xi = DP @ W1_d_xi @ DP + (I - DP)

    return W1_d_xi

# ------------------------------------------------------------------------------------

class _DirichletProjectorWithBcs(DirichletProjector):
    """
    DirichletProjector on fem_space that applies the given boundary conditions instead of those of its own space kind.

    The dual space has the logical structure of the primal space but the dual space kind, so it needs the boundary
    conditions of the primal space. PSYDAC's DirichletProjector(fem_space, bcs=...) only accepts a flat tuple of
    Boundary objects, whereas DirichletProjector.bcs returns EssentialBC objects (nested per component for vector
    spaces), so the boundary conditions of one projector cannot be passed to another. This subclass sets them directly.

    """
    def __init__(self, fem_space, bcs):
        super().__init__(fem_space)
        self._bcs = tuple(bcs)

# ------------------------------------------------------------------------------------

def get_dual_mass_matrix(domain_h, fem_space, inverse_tensor=None, hom_bc=False, backend=None):
    """
    Assemble the mass matrix of the complementary space (weighted with the inverse tensor) used to build the WHAM preconditioner.

    Parameters
    ----------
    domain_h : psydac.cad.geometry.Geometry
        The discrete domain.

    fem_space : psydac.fem.basic.FemSpace
        The fem_space corresponding to the mass matrix this preconditioner is built for (not the dual fem_space).

    inverse_tensor : sympy.Expr | sympy.Matrix
        The inverse tensor of the metric tensor of the primal mass matrix (if different from the Identity).

    hom_bc : bool
        Set to True if you want to obtain a WHAM preconditioner for the regularized mass matrix M_0 = DP @ M @ DP + (I - DP).

    backend : psydac backend
        as specified in psydac.api.settings. Used to accelerate the assembly and application of the dual mass matrix.

    Returns
    -------
    M_dual : psydac.linalg.stencil.StencilMatrix | psydac.linalg.block.BlockLinearOperator
        The dual mass matrix.
    
    """

    domain            = domain_h.domain

    Vh                = fem_space
    primal_space_kind = Vh.symbolic_space.kind.name
    dual_space_kind   = get_dual_space_kind(primal_space_kind)

    Vhd               = get_complementary_space(domain_h, Vh)
    Vd                = Vhd.symbolic_space
    dim               = len(Vh.degree)
    assert dim in (2, 3), f'The dimension of the domain must be 2 or 3, but is instead {dim}.'
    
    u, v        = elements_of(Vd, names='u, v')

    if inverse_tensor is None:
        expr         = u*v if dual_space_kind in ('h1', 'l2') else inner(u, v)
    else:
        if dual_space_kind in ('h1', 'l2'):
            expr     = v * inverse_tensor * u
        else:
            if dim == 2:
                expr = \
                (inverse_tensor[0,0]*v[0] + inverse_tensor[0,1]*v[1])*u[0] + \
                (inverse_tensor[1,0]*v[0] + inverse_tensor[1,1]*v[1])*u[1]
            else:
                expr = \
                (inverse_tensor[0,0]*v[0] + inverse_tensor[0,1]*v[1] + inverse_tensor[0, 2]*v[2])*u[0] + \
                (inverse_tensor[1,0]*v[0] + inverse_tensor[1,1]*v[1] + inverse_tensor[1, 2]*v[2])*u[1] + \
                (inverse_tensor[2,0]*v[0] + inverse_tensor[2,1]*v[1] + inverse_tensor[2, 2]*v[2])*u[2]

    m_dual = BilinearForm((u, v), integral(domain, expr), check_linearity=False)
    M_dual = discretize(m_dual, domain_h, (Vhd, Vhd), backend=backend).assemble()

    if hom_bc:
        
        DP_primal  = DirichletProjector(Vh)
        bcs_primal = DP_primal.bcs
        DP_dual    = _DirichletProjectorWithBcs(Vhd, bcs_primal)
        if bcs_primal != ():
            M_dual = DP_dual @ M_dual

    return M_dual

def get_custom_1d_spline_space(ncells, degree, bounds, basis, pads=None):
    """Construct a custom SplineSpace. Used to build the complementary fem space."""

    grid  = np.linspace(bounds[0], bounds[1], ncells+1)
    Vh_1d = SplineSpace(degree=degree, grid=grid, basis=basis, pads=pads)

    return Vh_1d

def get_complementary_space(domain_h, fem_space):
    """
    Construct the psydac.fem.basic.FemSpace that corresponds to the dual of the fem_space.

    From this complementary space we build the dual mass matrix.
    Notably, complementary_space.coeff_space and M_dual.domain are not identical. 
    Hence, we use M_dual.domain for the domain/codomain of the (inverse) pairing matrices.

    Parameters
    ----------
    domain_h : psydac.cad.geometry.Geometry
        The discrete domain.

    fem_space : psydac.fem.basic.FemSpace
        The fem_space corresponding to the mass matrix this preconditioner is built for.

    Returns
    -------
    Vh : psydac.fem.basic.FemSpace
        The complementary space of fem_space.
    
    """

    def _get_basis(space_kind, dim):
        """
        Obtain information on which basis functions are being used to build a Scalar- or VectorFunctionSpace of kind space_kind.
        
        This function only surely returns the true information for de Rham sequence function spaces.
        Psydac allows one to build custom space for which the returned output of this function is false.
        
        """
        assert dim in (2, 3), f'The dimension of the domain must be 2 or 3, but is instead {dim}.'

        if space_kind == 'h1':
            basis = ['B', 'B'] if dim == 2 else ['B', 'B', 'B']
        elif space_kind == 'hcurl':
            basis = [['M', 'B'], ['B', 'M']] if dim == 2 else [['M', 'B', 'B'], ['B', 'M', 'B'], ['B', 'B', 'M']]
        elif space_kind == 'hdiv':
            basis = [['B', 'M'], ['M', 'B']] if dim == 2 else [['B', 'M', 'M'], ['M', 'B', 'M'], ['M', 'M', 'B']]
        elif space_kind == 'l2':
            basis = ['M', 'M'] if dim == 2 else ['M', 'M', 'M']
        else:
            raise ValueError(f'{space_kind = } not understood.')

        return basis

    domain          = domain_h.domain
    logical_domain  = domain.logical_domain
    ncells,         = domain_h.ncells.values()
    periodic,       = domain_h.periodic.values()
    comm            = domain_h.comm
    dim             = len(ncells)
    assert dim in (2, 3), f'The dimension of the domain must be 2 or 3, but is instead {dim}.'

    if dim == 2:
        bounds      = [logical_domain.bounds1, logical_domain.bounds2]
    else:
        bounds      = [logical_domain.bounds1, logical_domain.bounds2, logical_domain.bounds3]

    Vh                = fem_space
    primal_degree     = Vh.degree
    primal_space_kind = Vh.symbolic_space.kind.name

    dd  = DomainDecomposition(ncells, periodic, comm=comm)

    dual_space_kind = get_dual_space_kind(primal_space_kind)
    dual_basis      = _get_basis(dual_space_kind, dim)

    if primal_space_kind in ('h1', 'l2'):
        pads              = primal_degree if primal_space_kind == 'h1' else [d+1 for d in primal_degree]
        spline_spaces     = [get_custom_1d_spline_space(ncells[i], primal_degree[i], bounds[i], dual_basis[i], pads=pads[i]) for i in range(dim)]
        Vh                = TensorFemSpace(dd, *spline_spaces)
        V                 = ScalarFunctionSpace('V', domain, kind=dual_space_kind)
        Vh.symbolic_space = V

    elif primal_space_kind in ('hcurl', 'hdiv'):
        pads              = [max([component_degree[i] for component_degree in primal_degree]) for i in range(dim)]
        spline_spaces     = [[get_custom_1d_spline_space(ncells[i], primal_degree[j][i], bounds[i], dual_basis[j][i], pads=pads[i]) 
                              for i in range(dim)] for j in range(dim)]
        Vhs               = [TensorFemSpace(dd, *spline_spaces[j]) for j in range(dim)]
        Vh                = VectorFemSpace(*Vhs)
        V                 = VectorFunctionSpace('V', domain, kind=dual_space_kind)
        Vh.symbolic_space = V

    return Vh

def get_inverse_pairing_matrices(domain_h, fem_space, Vdcs, hom_bc=False):
    """
    Assemble the two inverse pairing matrices required to build the WHAM preconditioner.

    W_d maps coefficients from dual_fem_space to fem_space, and W_p maps from fem_space to dual_fem_space.
    Together with the dual mass matrix M_dual, the WHAM preconditioner is obtained: W_p_inv @ M_dual @ W_d_inv.

    Parameters
    ----------
    domain_h : psydac.cad.geometry.Geometry
        The discrete domain.

    fem_space : psydac.fem.basic.FemSpace
        The fem_space corresponding to the mass matrix this preconditioner is built for.

    Vdcs : psydac.linalg.stencil.StencilVectorSpace | psydac.linalg.block.BlockVectorSpace
        The domain (and codomain) of the dual mass matrix, and hence the domain of W_d and the codomain of W_p.

    hom_bc : bool
        Set to True if you want to obtain a WHAM preconditioner for the regularized mass matrix M_0 = DP @ M @ DP + (I - DP).

    Returns
    -------
    inverse_pairing_matrices : tuple
        of psydac.linalg.kron.KroneckerLinearSolver, corresponding to W_d_inv and W_p_inv.
    
    """
    # For "historic reasons" (i.e. the constructing of the related Hodge-Star preconditioner), we are using the function
    # get_1d_W1_d to obtain logical 1d pairing matrices. These map degree p-1 M-splines to degree p-1 B-splines, hence 
    # the use of increased_degree below.
    # A Kronecker product of [dim] of such 1d pairing matrices (and their transposed versions) acting between coefficient spaces corresponding to
    # k-forms and (dim-k)-forms will act as a pairing matrix between the higher dimensional spaces (even on mapped domains).

    Vh                = fem_space
    primal_degree     = Vh.degree
    primal_space_kind = Vh.symbolic_space.kind.name
    Vcs               = Vh.coeff_space
    dim               = len(primal_degree)
    assert dim in (2, 3), f'The dimension of the domain must be 2 or 3, but is instead {dim}.'

    if primal_space_kind == 'h1':
        increased_degree         = [d+1 for d in primal_degree]
        if hom_bc:
            hom_bcs              = [True for _ in range(dim)]
        else:
            hom_bcs              = [False for _ in range(dim)]
        pms_1d                   = [get_1d_W1_d(domain_h, i, increased_degree, hom_bc=hbc) for i, hbc in enumerate(hom_bcs)]
        W_d_inv_pairing_matrices = pms_1d
        W_d_inv                  = get_scalar_space_pairing_matrix_inverse(Vcs, Vdcs, W_d_inv_pairing_matrices)
        
    elif primal_space_kind == 'hcurl':
        increased_degree         = [[d+1 for d in primal_degree[i]] for i in range(dim)]
        if hom_bc:
            hom_bcs              = [[True if i != j else False for j in range(dim)] for i in range(dim)]
        else:
            hom_bcs              = [[False for _ in range(dim)] for _ in range(dim)]
        pms_1d                   = [[get_1d_W1_d(domain_h, i, increased_degree[j], hom_bc=hbc) for i, hbc in enumerate(hom_bcs_component)] for j, hom_bcs_component in enumerate(hom_bcs)]
        W_d_inv_pairing_matrices = [[pms_1d[i][j].T if i==j else pms_1d[i][j] for j in range(dim)] for i in range(dim)]
        W_d_inv                  = get_vector_space_pairing_matrix_inverse(Vcs, Vdcs, W_d_inv_pairing_matrices)

    elif primal_space_kind == 'hdiv':
        increased_degree         = [[d+1 for d in primal_degree[i]] for i in range(dim)]
        if hom_bc:
            hom_bcs              = [[True if i == j else False for j in range(dim)] for i in range(dim)]
        else:
            hom_bcs              = [[False for _ in range(dim)] for _ in range(dim)]
        pms_1d                   = [[get_1d_W1_d(domain_h, i, increased_degree[j], hom_bc=hbc) for i, hbc in enumerate(hom_bcs_component)] for j, hom_bcs_component in enumerate(hom_bcs)]
        W_d_inv_pairing_matrices = [[pms_1d[i][j].T if i!=j else pms_1d[i][j] for j in range(dim)] for i in range(dim)]
        W_d_inv                  = get_vector_space_pairing_matrix_inverse(Vcs, Vdcs, W_d_inv_pairing_matrices)

    elif primal_space_kind == 'l2':
        increased_degree         = [d+1 for d in primal_degree]
        pms_1d                   = [get_1d_W1_d(domain_h, i, increased_degree) for i in range(dim)]
        W_d_inv_pairing_matrices = [pms_1d[i].T for i in range(dim)]
        W_d_inv                  = get_scalar_space_pairing_matrix_inverse(Vcs, Vdcs, W_d_inv_pairing_matrices)

    W_p_inv = W_d_inv.T

    inverse_pairing_matrices = (W_d_inv, W_p_inv)
    return inverse_pairing_matrices

def construct_wham_preconditioner(domain_h, fem_space, inverse_tensor=None, hom_bc=False, backend=None):
    """
    Construct the WHAM (weight-adjusted mass) preconditioner corresponding to the fem_space mass matrix.

    Parameters
    ----------
    domain_h : psydac.cad.geometry.Geometry
        The discrete domain.

    fem_space : psydac.fem.basic.FemSpace
        The fem_space corresponding to the mass matrix this preconditioner is built for (not the dual fem_space).

    inverse_tensor : sympy.Expr | sympy.Matrix
        The inverse tensor of the metric tensor of the primal mass matrix (if different from the Identity).

    hom_bc : bool
        Set to True if you want to obtain a WHAM preconditioner for the regularized mass matrix M_0 = DP @ M @ DP + (I - DP).

    backend : psydac backend
        as specified in psydac.api.settings. Used to accelerate the assembly and application of the dual mass matrix.

    Returns
    -------
    M_wham_pc : psydac.linalg.basic.ComposedLinearOperator
        The WHAM mass matrix preconditioner.
    
    """
    if backend is None:
        print(" ! Warning ! A backend should always be passed to the WHAM preconditioner constructor ! ")

    periodic, = domain_h.periodic.values()
    assert all(not P for P in periodic), f'The WHAM preconditioner is currently only implemented for non-periodic domains.'

    M_dual           = get_dual_mass_matrix(domain_h, fem_space, inverse_tensor=inverse_tensor, hom_bc=hom_bc, backend=backend)
    Vdcs             = M_dual.domain
    W_d_inv, W_p_inv = get_inverse_pairing_matrices(domain_h, fem_space, Vdcs, hom_bc=hom_bc)

    M_wham_pc = W_p_inv @ M_dual @ W_d_inv

    return M_wham_pc
