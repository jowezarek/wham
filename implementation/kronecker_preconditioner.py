from sympde.topology              import Line, Derham, elements_of
from sympde.expr                  import BilinearForm, integral

from psydac.api.discretization    import discretize
from psydac.fem.projectors        import DirichletProjector
from psydac.linalg.basic          import IdentityOperator
from psydac.linalg.kron           import KroneckerLinearSolver
from psydac.linalg.direct_solvers import BandedSolver
from psydac.linalg.block          import BlockLinearOperator
from psydac.linalg.stencil        import StencilMatrix

from implementation.utils         import M_0_1d_to_bandsolver

def construct_Kronecker_preconditioners(derham_h, hom_bc=False):
    """
    Construct Kronecker solvers for the logical mass matrices associated to derham_h.

    In the case of no mapping (or an Identity mapping), these Kronecker solvers are exact inverses.
    In any other case, they may be used as preconditioners for the physical (weighted) mass matrix.

    """

    domain_h = derham_h.domain_h

    is_singlepatch = len(domain_h.domain.mappings) == 1
    assert is_singlepatch

    is_logical_domain = list(domain_h.domain.mappings.values())[0] == None
    if is_logical_domain:
        logical_domain = domain_h.domain
        dim = logical_domain.dim
    else:
        logical_domain = domain_h.domain.logical_domain
        dim = logical_domain.dim
    assert dim in (2, 3), f'The dimension of the domain must be either 2 or 3, but is {dim}.'

    bounds_list = [logical_domain.bounds1, logical_domain.bounds2] if dim==2 else [logical_domain.bounds1, logical_domain.bounds2, logical_domain.bounds3]

    ncells,    = domain_h.ncells.values()
    degree     = derham_h.V0.degree
    periodic,  = domain_h.periodic.values()

    domains_1d = [Line('L', bounds=bounds) for bounds in bounds_list]
    derhams_1d = [Derham(domain_1d) for domain_1d in domains_1d]

    M0_matrices = []
    M1_matrices = []

    for (n, p, P, domain_1d, derham_1d) in zip(ncells, degree, periodic, domains_1d, derhams_1d):
    
        domain_1d_h = discretize(domain_1d, ncells=[n,], periodic=[P,])
        derham_1d_h = discretize(derham_1d, domain_1d_h, degree=[p,])

        V0, V1 = derham_1d.spaces
        V0h, V1h = derham_1d_h.spaces

        u0, v0 = elements_of(V0, names='u0, v0')
        u1, v1 = elements_of(V1, names='u1, v1')

        m0 = BilinearForm((u0, v0), integral(domain_1d, u0 * v0))
        m1 = BilinearForm((u1, v1), integral(domain_1d, u1 * v1))

        M0 = discretize(m0, domain_1d_h, (V0h, V0h)).assemble()
        M1 = discretize(m1, domain_1d_h, (V1h, V1h)).assemble()

        if hom_bc:
            DP = DirichletProjector(V0h)
            if DP.bcs != ():
                I = IdentityOperator(V0h.coeff_space)
                M0 = DP @ M0 @ DP + (I - DP)

        M0_matrices.append(M0)
        M1_matrices.append(M1)
        
    if dim == 2:
        _, V1h, _ = derham_h.spaces
        V0cs, V1cs, V2cs = [Vh.coeff_space for Vh in derham_h.spaces]

        # V0h
        M0_blocks        = [M0_matrices[0], M0_matrices[1]]
        M0_block_solvers = [BandedSolver.from_stencil_mat_1d(M) if isinstance(M, StencilMatrix) else M_0_1d_to_bandsolver(M) for M in M0_blocks]
        M0_kron_solver   = KroneckerLinearSolver(V0cs, V0cs, M0_block_solvers)

        # V1h
        space_kind = V1h.symbolic_space.kind.name
        assert space_kind in ('hdiv', 'hcurl')
        V1cs0 = V1cs[0]
        V1cs1 = V1cs[1]
        if space_kind == 'hdiv':
            M1_blocks_0 = [M0_matrices[0], M1_matrices[1]]
            M1_blocks_1 = [M1_matrices[0], M0_matrices[1]]
        else:
            M1_blocks_0 = [M1_matrices[0], M0_matrices[1]]
            M1_blocks_1 = [M0_matrices[0], M1_matrices[1]]
        M1_block_solvers_0 = [BandedSolver.from_stencil_mat_1d(M) if isinstance(M, StencilMatrix) else M_0_1d_to_bandsolver(M) for M in M1_blocks_0]
        M1_block_solvers_1 = [BandedSolver.from_stencil_mat_1d(M) if isinstance(M, StencilMatrix) else M_0_1d_to_bandsolver(M) for M in M1_blocks_1]
        M1_kron_solver_0 = KroneckerLinearSolver(V1cs0, V1cs0, M1_block_solvers_0)
        M1_kron_solver_1 = KroneckerLinearSolver(V1cs1, V1cs1, M1_block_solvers_1)
        M1_kron_solver = BlockLinearOperator(V1cs, V1cs, ((M1_kron_solver_0, None), 
                                                          (None, M1_kron_solver_1)))
        
        # V2h
        M2_blocks        = [M1_matrices[0], M1_matrices[1]]
        M2_block_solvers = [BandedSolver.from_stencil_mat_1d(M) for M in M2_blocks]
        M2_kron_solver   = KroneckerLinearSolver(V2cs, V2cs, M2_block_solvers)

        Kronecker_preconditioners = (M0_kron_solver, M1_kron_solver, M2_kron_solver)

    else:
        V0cs, V1cs, V2cs, V3cs = [Vh.coeff_space for Vh in derham_h.spaces]

        # V0h
        M0_blocks        = [M0_matrices[0], M0_matrices[1], M0_matrices[2]]
        M0_block_solvers = [BandedSolver.from_stencil_mat_1d(M) if isinstance(M, StencilMatrix) else M_0_1d_to_bandsolver(M) for M in M0_blocks]
        M0_kron_solver   = KroneckerLinearSolver(V0cs, V0cs, M0_block_solvers)

        # V1h
        V1cs0, V1cs1, V1cs2 = V1cs
        M1_blocks_0 = [M1_matrices[0], M0_matrices[1], M0_matrices[2]]
        M1_blocks_1 = [M0_matrices[0], M1_matrices[1], M0_matrices[2]]
        M1_blocks_2 = [M0_matrices[0], M0_matrices[1], M1_matrices[2]]
        M1_block_solvers_0 = [BandedSolver.from_stencil_mat_1d(M) if isinstance(M, StencilMatrix) else M_0_1d_to_bandsolver(M) for M in M1_blocks_0]
        M1_block_solvers_1 = [BandedSolver.from_stencil_mat_1d(M) if isinstance(M, StencilMatrix) else M_0_1d_to_bandsolver(M) for M in M1_blocks_1]
        M1_block_solvers_2 = [BandedSolver.from_stencil_mat_1d(M) if isinstance(M, StencilMatrix) else M_0_1d_to_bandsolver(M) for M in M1_blocks_2]
        M1_kron_solver_0 = KroneckerLinearSolver(V1cs0, V1cs0, M1_block_solvers_0)
        M1_kron_solver_1 = KroneckerLinearSolver(V1cs1, V1cs1, M1_block_solvers_1)
        M1_kron_solver_2 = KroneckerLinearSolver(V1cs2, V1cs2, M1_block_solvers_2)
        M1_kron_solver = BlockLinearOperator(V1cs, V1cs, ((M1_kron_solver_0, None, None), 
                                                          (None, M1_kron_solver_1, None),
                                                          (None, None, M1_kron_solver_2)))

        # V2h
        V2cs0, V2cs1, V2cs2 = V2cs
        M2_blocks_0 = [M0_matrices[0], M1_matrices[1], M1_matrices[2]]
        M2_blocks_1 = [M1_matrices[0], M0_matrices[1], M1_matrices[2]]
        M2_blocks_2 = [M1_matrices[0], M1_matrices[1], M0_matrices[2]]
        M2_block_solvers_0 = [BandedSolver.from_stencil_mat_1d(M) if isinstance(M, StencilMatrix) else M_0_1d_to_bandsolver(M) for M in M2_blocks_0]
        M2_block_solvers_1 = [BandedSolver.from_stencil_mat_1d(M) if isinstance(M, StencilMatrix) else M_0_1d_to_bandsolver(M) for M in M2_blocks_1]
        M2_block_solvers_2 = [BandedSolver.from_stencil_mat_1d(M) if isinstance(M, StencilMatrix) else M_0_1d_to_bandsolver(M) for M in M2_blocks_2]
        M2_kron_solver_0 = KroneckerLinearSolver(V2cs0, V2cs0, M2_block_solvers_0)
        M2_kron_solver_1 = KroneckerLinearSolver(V2cs1, V2cs1, M2_block_solvers_1)
        M2_kron_solver_2 = KroneckerLinearSolver(V2cs2, V2cs2, M2_block_solvers_2)
        M2_kron_solver = BlockLinearOperator(V2cs, V2cs, ((M2_kron_solver_0, None, None), 
                                                          (None, M2_kron_solver_1, None),
                                                          (None, None, M2_kron_solver_2)))
        
        # V3h
        M3_blocks        = [M1_matrices[0], M1_matrices[1], M1_matrices[2]]
        M3_block_solvers = [BandedSolver.from_stencil_mat_1d(M) for M in M3_blocks]
        M3_kron_solver   = KroneckerLinearSolver(V3cs, V3cs, M3_block_solvers)

        Kronecker_preconditioners = (M0_kron_solver, M1_kron_solver, M2_kron_solver, M3_kron_solver)
    
    return Kronecker_preconditioners

