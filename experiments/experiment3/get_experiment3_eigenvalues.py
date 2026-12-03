"""
Experiment 3, eigenvalue distribution: all eigenvalues of B^k M^k for the WHAM and the LST preconditioner, and how the
initial error of the PCG solves of get_experiment3_data.py is distributed over the corresponding eigenvectors.

Section 6.3 observes that PCG with the WHAM preconditioner needs considerably fewer iterations than its condition
number suggests. This script computes, for the mass matrices M^k and right-hand sides b of get_experiment3_data.py,

    lambda_n        all eigenvalues of B^k M^k (dense), sorted
    share_n         the share of ||x||_M^2 on the n-th eigenvector, where x = M^{-1} b is the exact solution, i.e., the
                    initial error of PCG with zero initial guess, and the eigenvectors are M-orthonormal (sum = 1)
    C               lambda_max(M)^{1/2} ||x||_M, the constant of the iteration bound
                    ||r_k||_2 <= lambda_max(M)^{1/2} ||e_k||_M <= 2 rho^k C,    rho = (sqrt(kappa)-1)/(sqrt(kappa)+1)

for the preconditioners

    wham     B = M_hat^{-1} M_{G^{-1}} M_hat^{-1}                                    (weight-adjusted mass preconditioner)
    lst     B = D^{-1/2} D_hat^{1/2} M_hat^{-1} D_hat^{1/2} D^{-1/2}               (Loli, Sangalli, Tani)

The eigenpairs are computed from the symmetric generalized eigenvalue problem (M B M) u = lambda M u, which has the
same eigenvalues as B M and M-orthonormal eigenvectors.

Results are written to one text file per domain, number of cells, degree and space,
data_eigenvalues/eigenvalues_<domain>_n<ncells>_p<degree>_M<k>.txt (overwritten if it exists).

Calling the script without arguments computes the 2d discretization with 16 cells and p = 6 of Sections 5.2 and 5.3
(all spaces, Colella and Kite domains), which takes about a minute. Larger cases (e.g. 64 cells and p = 3, or 3d)
take considerably longer, since the matrices are assembled column by column and the eigenpairs are computed with dense
linear algebra.

Examples
--------
    python get_experiment3_eigenvalues.py
    python get_experiment3_eigenvalues.py --domains Kite --ncells 64 --degree 3 --spaces 1

    from get_experiment3_eigenvalues import get_experiment3_eigenvalues
    get_experiment3_eigenvalues(domains=['Kite'], ncells=16, degree=6, spaces=[1])

"""
import  os
import  time
import  argparse
import  datetime
import  numpy   as np

# PSYDAC, SymPDE, SciPy and implementation are imported inside get_experiment3_eigenvalues, so that read_eigenvalues
# (used for plotting) only requires numpy.

__all__ = ('DOMAINS', 'PRECONDITIONERS', 'get_experiment3_eigenvalues', 'read_eigenvalues', 'default_eigenvalues_dir',
           'eigenvalue_filename')

DOMAINS         = {'Colella': 2, 'Kite': 2, 'Colella3D': 3, 'Blade': 3}     # domain -> dimension
PRECONDITIONERS = ('wham', 'lst')

def default_eigenvalues_dir():
    """The folder data_eigenvalues/ next to this file."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data_eigenvalues')

def eigenvalue_filename(data_dir, domain_name, ncells, degree, space):
    """Name of the data file of one domain, number of cells, degree and space."""
    return os.path.join(data_dir, f'eigenvalues_{domain_name}_n{ncells}_p{degree}_M{space}.txt')

def get_eigenpairs(M, B, x):
    """
    Sorted eigenvalues of B M and the share of ||x||_M^2 on each M-orthonormal eigenvector.

    Parameters
    ----------
    M, B : numpy.ndarray
        Dense SPD mass matrix and preconditioner.

    x : numpy.ndarray
        Vector to decompose (the exact solution).

    Returns
    -------
    eigenvalues, shares : numpy.ndarray

    """
    from scipy.linalg import eigh
    B = 0.5 * (B + B.T)                     # symmetric up to round-off
    A = M @ B @ M
    eigenvalues, U = eigh(0.5 * (A + A.T), M)
    shares = (U.T @ (M @ x))**2
    return eigenvalues, shares / shares.sum()

# ----------------------------------------------------------------------------------------------------
# Reading and writing data files
# ----------------------------------------------------------------------------------------------------

def read_eigenvalues(filename):
    """
    Read a data file written by get_experiment3_eigenvalues.

    Returns
    -------
    data : dict
        'info': dict of the '# key: value' header lines (strings), 'C': float, and per preconditioner pc in
        PRECONDITIONERS the sorted eigenvalues 'lambda_<pc>' and the shares of ||x||_M^2 'share_<pc>' (numpy arrays).

    """
    info = {}
    with open(filename, 'r') as f:
        for line in f:
            if line.startswith('#') and ': ' in line:
                key, value = line[1:].split(': ', 1)
                info[key.strip()] = value.strip()
    values = np.loadtxt(filename, comments='#', ndmin=2)
    data   = {'info': info, 'C': float(info['C'])}
    for i, pc in enumerate(PRECONDITIONERS):
        data[f'lambda_{pc}'] = values[:, 1+i]
        data[f'share_{pc}']  = values[:, 1+len(PRECONDITIONERS)+i]
    return data

def _write_eigenvalues(filename, eigenvalues, shares, header_info):
    txt  = '# Experiment 3, eigenvalue distribution: sorted eigenvalues lambda_n of B^k M^k for the WHAM (wham) and the\n'
    txt += '# LST (lst) preconditioner, and the share of ||x||_M^2 on the corresponding M-orthonormal eigenvector, where\n'
    txt += '# x = M^{-1} b is the exact solution of the PCG solve of get_experiment3_data.py (the initial error for zero\n'
    txt += '# initial guess). space = k, ncells = number of cells per direction, degree = spline degree p of V_h^0 in every\n'
    txt += '# direction, C = lambda_max(M)^{1/2} ||x||_M.\n'
    for key, value in header_info.items():
        txt += f'# {key}: {value}\n'
    txt += '#\n'
    columns = [f'lambda_{pc}' for pc in PRECONDITIONERS] + [f'share_{pc}' for pc in PRECONDITIONERS]
    txt += f'# {"n":>6}  ' + '  '.join(f'{c:>24}' for c in columns) + '\n'
    rows = zip(*[eigenvalues[pc] for pc in PRECONDITIONERS], *[shares[pc] for pc in PRECONDITIONERS])
    for n, row in enumerate(rows):
        txt += f'{n+1:>8d}  ' + '  '.join(f'{v:>24.16e}' for v in row) + '\n'
    with open(filename, 'w') as f:
        f.write(txt)

# ----------------------------------------------------------------------------------------------------
# Main function
# ----------------------------------------------------------------------------------------------------

def get_experiment3_eigenvalues(domains=None, ncells=16, degree=6, spaces=None, data_dir=None, verbose=True):
    """
    Compute all eigenvalues of B^k M^k for the WHAM and the LST preconditioner, and the distribution of the initial
    error over the eigenvectors.

    Parameters
    ----------
    domains : list of str | None
        Subset of DOMAINS.keys(). Default: Colella and Kite.

    ncells, degree : int
        Number of cells per direction and spline degree p of V_h^0 (in every direction). Default: 16 and 6.

    spaces : list of int | None
        Indices k of the spaces V_h^k. Indices that do not exist for a domain (k=3 in 2d) are skipped.
        Default: all spaces.

    data_dir : str | None
        Folder of the data files. Default: data_eigenvalues/ next to this file.

    verbose : bool
        Print progress and the condition numbers.

    Returns
    -------
    filenames : list of str
        The data files that were written.

    """
    from sympde.topology                    import Square, Cube, Derham
    from psydac.api.settings                import PSYDAC_BACKEND_GPYCCEL
    from psydac.api.discretization          import discretize
    from implementation.utils                     import toarray
    from implementation.wham_preconditioner        import construct_wham_preconditioner
    from implementation.domains                   import get_mapping
    from implementation.sympde_settings           import skip_sympde_linearity_check
    from get_experiment3_data                     import _get_forms

    skip_sympde_linearity_check()   # see implementation/sympde_settings.py

    if domains is None:
        domains = ['Colella', 'Kite']
    for domain_name in domains:
        assert domain_name in DOMAINS, f'{domain_name = } not in {list(DOMAINS.keys())}.'
    if data_dir is None:
        data_dir = default_eigenvalues_dir()
    os.makedirs(data_dir, exist_ok=True)

    backend   = PSYDAC_BACKEND_GPYCCEL
    filenames = []

    for domain_name in domains:
        dim        = DOMAINS[domain_name]
        space_list = list(range(dim+1)) if spaces is None else [k for k in spaces if 0 <= k <= dim]
        if len(space_list) == 0:
            continue

        if dim == 2:
            logical_domain = Square('S', bounds1=(0, 1), bounds2=(0, 1))
            sequence       = ['h1', 'hcurl', 'l2']
        else:
            logical_domain = Cube('C', bounds1=(0, 1), bounds2=(0, 1), bounds3=(0, 1))
            sequence       = ['h1', 'hcurl', 'hdiv', 'l2']
        domain   = get_mapping(domain_name)(logical_domain)
        derham   = Derham(domain, sequence=sequence)
        domain_h = discretize(domain, ncells=[ncells]*dim, periodic=[False]*dim)
        derham_h = discretize(derham, domain_h, degree=[degree]*dim)
        mass_forms, rhs_forms = _get_forms(domain, derham)

        for k in space_list:
            t0    = time.time()
            Vh    = derham_h.spaces[k]
            M_op  = discretize(mass_forms[k], domain_h, (Vh, Vh), backend=backend).assemble()
            b     = discretize(rhs_forms[k],  domain_h, Vh,       backend=backend).assemble().toarray()
            M     = M_op.toarray()
            x     = np.linalg.solve(M, b)
            x_M   = np.sqrt(x @ M @ x)
            lmaxM = np.linalg.eigvalsh(M)[-1]

            B = {'wham': construct_wham_preconditioner(domain_h, Vh, backend=backend),
                 'lst': derham_h.LST_preconditioners(**{f'M{k}': M_op})[0]}
            eigenvalues, shares = {}, {}
            for pc in PRECONDITIONERS:
                eigenvalues[pc], shares[pc] = get_eigenpairs(M, toarray(B[pc]), x)

            header_info = {'domain'          : domain_name,
                           'dim'             : dim,
                           'space'           : k,
                           'ncells'          : ncells,
                           'degree'          : degree,
                           'norm_b'          : f'{np.linalg.norm(b):.16e}',
                           'norm_x_M'        : f'{x_M:.16e}',
                           'lambda_max_M'    : f'{lmaxM:.16e}',
                           'C'               : f'{np.sqrt(lmaxM) * x_M:.16e}',
                           'quadrature'      : 'PSYDAC default (degree + 1 points per direction)',
                           'updated'         : datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
            filename = eigenvalue_filename(data_dir, domain_name, ncells, degree, k)
            _write_eigenvalues(filename, eigenvalues, shares, header_info)
            filenames.append(filename)

            if verbose:
                kappas = ', '.join(f'kappa_{pc} = {ev[-1]/ev[0]:.4g}' for pc, ev in eigenvalues.items())
                print(f'{domain_name}: ncells = {ncells}, degree = {degree}, M{k} ({len(x)} eigenvalues): {kappas}, '
                      f'C = {np.sqrt(lmaxM) * x_M:.3g} ({time.time()-t0:.3g} s)')

    return filenames

# ----------------------------------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(description='Compute all eigenvalues of the WHAM- and LST-preconditioned mass '
                                                 'matrices and the distribution of the initial error (experiment 3).')
    parser.add_argument('--domains', nargs='+', choices=list(DOMAINS.keys()), default=None,
                        help='Domains (default: Colella Kite).')
    parser.add_argument('--ncells', type=int, default=16, help='Number of cells per direction (default: 16).')
    parser.add_argument('--degree', type=int, default=6, help='Degree p of V_h^0 (default: 6).')
    parser.add_argument('--spaces', nargs='+', type=int, default=None,
                        help='Indices k of the spaces V_h^k (default: all).')
    parser.add_argument('--data-dir', default=None,
                        help='Folder of the data files (default: data_eigenvalues/ next to this file).')
    parser.add_argument('--quiet', action='store_true', help='Do not print progress.')
    return parser.parse_args()

if __name__ == '__main__':
    args = _parse_args()
    get_experiment3_eigenvalues(domains  = args.domains,
                                ncells   = args.ncells,
                                degree   = args.degree,
                                spaces   = args.spaces,
                                data_dir = args.data_dir,
                                verbose  = not args.quiet)
