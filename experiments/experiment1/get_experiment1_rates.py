"""
Experiment 1, convergence rates: kappa_sp(B^k M^k) - 1 under mesh refinement for the scalar spaces V_h^0 and V_h^d.

Section 6.1 shows that the WHAM-preconditioned condition numbers of the scalar spaces decrease towards one, as predicted
by the theory, which proves kappa_sp(B^k M^k) = 1 + O(h). This script computes them on finer meshes, to estimate the
observed order q in kappa_sp(B^k M^k) - 1 = O(h^q).

The dense eigenvalue computation of get_experiment1_data.py is too expensive on fine meshes. Instead:

    lambda_max      largest eigenvalue of B M, computed with the Lanczos method (scipy.sparse.linalg.eigsh) for the
                    symmetric generalized eigenvalue problem (M B M) x = lambda M x, which has the same eigenvalues as
                    B M. Solves with M are done with CG preconditioned by B.
    lambda_min_ub   Rayleigh quotient of B M (in the M inner product) of the coefficient vector of ones (the constant
                    function in V_h^0), an upper bound for the smallest eigenvalue lambda_min of B M.

The theory gives lambda_min >= 1, hence

    lambda_max / lambda_min_ub  <=  kappa_sp(B M)  <=  lambda_max.

The smallest eigenvalues form a dense cluster just above one, which Lanczos resolves only very slowly; but on the
tested meshes lambda_min_ub - 1 is at least two orders of magnitude smaller than lambda_max - 1 (for V_h^0 on the Kite
domain it is zero up to round-off, since G_0 = J is linear), so kappa - 1 = lambda_max - 1 up to a relative error of
at most (lambda_min_ub - 1) / (lambda_max - 1). Dense computations on coarse meshes give the same values.

Results are written to one text file per domain, data_rates/kappa_<domain>.txt. Rows with the same
(space, ncells, degree) are replaced, all other rows are kept.

Examples
--------
    python get_experiment1_rates.py                                     # 2d: ncells 16 ... 256, degrees 1 ... 4
    python get_experiment1_rates.py --domains Colella Kite --ncells 512 --spaces 0   # finest meshes of Figure 2
    python get_experiment1_rates.py --domains Kite --ncells 16 32 64 --degrees 2
    python get_experiment1_rates.py --domains Colella3D Blade           # 3d: ncells 8 ... 32, degrees 1 ... 3

    from get_experiment1_rates import get_experiment1_rates
    get_experiment1_rates(domains=['Kite'], ncells=[16, 32], degrees=[2])

"""
import  os
import  time
import  argparse
import  datetime
import  numpy   as np

# PSYDAC, SymPDE, SciPy and implementation are imported inside the functions, so that read_rates (used for plotting)
# only requires numpy.

__all__ = ('RATE_SETTINGS', 'COLUMNS', 'get_experiment1_rates', 'read_rates', 'default_rates_dir', 'observed_orders')

RATE_SETTINGS = {
    'Colella'   : {'dim': 2, 'ncells': [16, 32, 64, 128, 256], 'degrees': [1, 2, 3, 4]},
    'Kite'      : {'dim': 2, 'ncells': [16, 32, 64, 128, 256], 'degrees': [1, 2, 3, 4]},
    'Colella3D' : {'dim': 3, 'ncells': [8, 16, 24, 32],        'degrees': [1, 2, 3]},
    'Blade'     : {'dim': 3, 'ncells': [8, 16, 24, 32],        'degrees': [1, 2, 3]},
}
DEFAULT_DOMAINS = ['Colella', 'Kite']

COLUMNS = ('domain', 'dim', 'space', 'ncells', 'degree', 'lambda_max', 'lambda_min_ub')

def default_rates_dir():
    """The folder data_rates/ next to this file."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data_rates')

def observed_orders(ncells, values):
    """Observed orders log(v_i / v_{i+1}) / log(n_{i+1} / n_i) between successive meshes (nan if not defined)."""
    ncells, values = np.asarray(ncells, dtype=float), np.asarray(values, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        orders = np.log(values[:-1] / values[1:]) / np.log(ncells[1:] / ncells[:-1])
    return np.where(np.isfinite(orders), orders, np.nan)

# ----------------------------------------------------------------------------------------------------
# Eigenvalue bounds
# ----------------------------------------------------------------------------------------------------

def eigenvalue_bounds(M, B, V, tol=1e-12):
    """
    Largest eigenvalue of B M and an upper bound for its smallest eigenvalue (see the module docstring).

    Parameters
    ----------
    M : psydac.linalg.stencil.StencilMatrix
        SPD mass matrix of a scalar spline space.

    B : psydac.linalg.basic.LinearOperator
        SPD preconditioner.

    V : psydac.linalg.stencil.StencilVectorSpace
        Domain of M and B.

    tol : float
        Relative tolerance of eigsh and of the CG solves with M.

    Returns
    -------
    lambda_max, lambda_min_ub : float

    """
    from scipy.sparse.linalg        import LinearOperator, eigsh, cg
    from psydac.linalg.utilities    import array_to_psydac

    M_sp = M.tosparse().tocsr()
    N    = M_sp.shape[0]

    def apply_B(x):
        return (B @ array_to_psydac(np.ascontiguousarray(x), V)).toarray()

    def solve_M(y):
        x, info = cg(M_sp, y, rtol=tol, atol=0., M=B_op, maxiter=1000)
        assert info == 0, f'CG with M did not converge ({info = }).'
        return x

    B_op    = LinearOperator((N, N), matvec=apply_B,                            dtype=float)
    MBM_op  = LinearOperator((N, N), matvec=lambda x: M_sp @ apply_B(M_sp @ x), dtype=float)
    Minv_op = LinearOperator((N, N), matvec=solve_M,                            dtype=float)

    lambda_max = eigsh(MBM_op, k=1, M=M_sp, Minv=Minv_op, which='LA', tol=tol, return_eigenvectors=False)[0]

    # any vector gives an upper bound; for V_h^0 (B-splines, partition of unity), ones is the constant function
    ones          = np.ones(N)
    M_ones        = M_sp @ ones
    lambda_min_ub = M_ones @ apply_B(M_ones) / (ones @ M_ones)

    return float(lambda_max), float(lambda_min_ub)

# ----------------------------------------------------------------------------------------------------
# Reading and writing data files
# ----------------------------------------------------------------------------------------------------

def read_rates(filename):
    """
    Read a data file written by get_experiment1_rates.

    Returns
    -------
    rows : list of dict
        One dict per row, with keys COLUMNS.

    """
    rows = []
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if line == '' or line.startswith('#'):
                continue
            entries = line.split()
            assert len(entries) == len(COLUMNS), f'Unexpected line in {filename}: {line}'
            domain, dim, space, ncells, degree, lambda_max, lambda_min_ub = entries
            rows.append({'domain'        : domain,
                         'dim'           : int(dim),
                         'space'         : int(space),
                         'ncells'        : int(ncells),
                         'degree'        : int(degree),
                         'lambda_max'    : float(lambda_max),
                         'lambda_min_ub' : float(lambda_min_ub)})
    return rows

def _write_rates(filename, rows, header_info):
    rows = sorted(rows, key=lambda r: (r['space'], r['degree'], r['ncells']))
    txt  = '# Experiment 1, convergence rates: eigenvalues of B^k M^k (B^k = WHAM preconditioner) for the scalar spaces\n'
    txt += '# V_h^0 and V_h^d. lambda_max = largest eigenvalue (Lanczos), lambda_min_ub = Rayleigh quotient of the\n'
    txt += '# coefficient vector of ones (upper bound for the smallest eigenvalue, which is >= 1), so that\n'
    txt += '# lambda_max / lambda_min_ub <= kappa_sp(B^k M^k) <= lambda_max. space = k, ncells = number of cells per\n'
    txt += '# direction, degree = spline degree p of V_h^0 in every direction.\n'
    for key, value in header_info.items():
        txt += f'# {key}: {value}\n'
    txt += '#\n'
    widths = (12, 6, 6, 6, 6, 24, 24)
    txt += '# ' + '  '.join(f'{c:>{w}}' for c, w in zip(COLUMNS, widths))[2:] + '\n'
    for r in rows:
        txt += '  '.join([f'{r["domain"]:>12}', f'{r["dim"]:>6d}', f'{r["space"]:>6d}', f'{r["ncells"]:>6d}',
                          f'{r["degree"]:>6d}', f'{r["lambda_max"]:>24.16e}', f'{r["lambda_min_ub"]:>24.16e}']) + '\n'
    with open(filename, 'w') as f:
        f.write(txt)

def _merge_rows(old_rows, new_rows):
    """Replace rows with the same (space, ncells, degree)."""
    merged = {(r['space'], r['ncells'], r['degree']): dict(r) for r in old_rows}
    for r in new_rows:
        merged[(r['space'], r['ncells'], r['degree'])] = dict(r)
    return list(merged.values())

# ----------------------------------------------------------------------------------------------------
# Main function
# ----------------------------------------------------------------------------------------------------

def get_experiment1_rates(domains=None, ncells=None, degrees=None, spaces=None, tol=1e-12, data_dir=None,
                          verbose=True):
    """
    Compute kappa_sp(B^k M^k) for the scalar spaces on a sequence of meshes.

    Parameters
    ----------
    domains : list of str | None
        Subset of RATE_SETTINGS.keys(). Default: DEFAULT_DOMAINS (the two-dimensional ones).

    ncells, degrees : list of int | None
        Numbers of cells per direction and spline degrees p of V_h^0. Default: the values of RATE_SETTINGS.

    spaces : list of int | None
        Indices k of the spaces V_h^k, restricted to the scalar spaces 0 and d. Default: both.

    tol : float
        Relative tolerance of the eigenvalue computation (see eigenvalue_bounds).

    data_dir : str | None
        Folder of the data files. Default: data_rates/ next to this file.

    verbose : bool
        Print progress and results.

    Returns
    -------
    filenames : dict
        Domain name -> data file that was written.

    """
    from sympde.topology                    import Square, Cube, Derham, elements_of
    from sympde.expr                        import integral, BilinearForm
    from psydac.api.settings                import PSYDAC_BACKEND_GPYCCEL
    from psydac.api.discretization          import discretize
    from implementation.wham_preconditioner        import construct_wham_preconditioner
    from implementation.domains                   import get_mapping
    from implementation.sympde_settings           import skip_sympde_linearity_check

    skip_sympde_linearity_check()   # see implementation/sympde_settings.py

    if domains is None:
        domains = DEFAULT_DOMAINS
    for domain_name in domains:
        assert domain_name in RATE_SETTINGS, f'{domain_name = } not in {list(RATE_SETTINGS.keys())}.'
    if data_dir is None:
        data_dir = default_rates_dir()
    os.makedirs(data_dir, exist_ok=True)

    backend   = PSYDAC_BACKEND_GPYCCEL
    filenames = {}

    for domain_name in domains:

        settings    = RATE_SETTINGS[domain_name]
        dim         = settings['dim']
        ncells_list = settings['ncells']  if ncells  is None else ncells
        degree_list = settings['degrees'] if degrees is None else degrees
        space_list  = [0, dim] if spaces is None else [k for k in spaces if k in (0, dim)]
        if len(space_list) == 0:
            continue

        filename = os.path.join(data_dir, f'kappa_{domain_name}.txt')
        filenames[domain_name] = filename
        rows = read_rates(filename) if os.path.exists(filename) else []

        header_info = {'domain'     : domain_name,
                       'quadrature' : 'PSYDAC default (degree + 1 points per direction)',
                       'tolerance'  : f'{tol:g} (eigsh and CG, relative)',
                       'updated'    : datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

        if dim == 2:
            logical_domain = Square('S', bounds1=(0, 1), bounds2=(0, 1))
            sequence       = ['h1', 'hcurl', 'l2']
        else:
            logical_domain = Cube('C', bounds1=(0, 1), bounds2=(0, 1), bounds3=(0, 1))
            sequence       = ['h1', 'hcurl', 'hdiv', 'l2']
        domain = get_mapping(domain_name)(logical_domain)
        derham = Derham(domain, sequence=sequence)
        forms  = {}
        for k in space_list:
            u, v     = elements_of(derham.spaces[k], names='u, v')
            forms[k] = BilinearForm((u, v), integral(domain, u*v))

        for p in degree_list:
            for n in ncells_list:
                domain_h = discretize(domain, ncells=[n]*dim, periodic=[False]*dim)
                derham_h = discretize(derham, domain_h, degree=[p]*dim)

                new_rows = []
                for k in space_list:
                    t0 = time.time()
                    Vh = derham_h.spaces[k]
                    M  = discretize(forms[k], domain_h, (Vh, Vh), backend=backend).assemble()
                    B  = construct_wham_preconditioner(domain_h, Vh, backend=backend)
                    lambda_max, lambda_min_ub = eigenvalue_bounds(M, B, Vh.coeff_space, tol=tol)
                    new_rows.append({'domain': domain_name, 'dim': dim, 'space': k, 'ncells': n, 'degree': p,
                                     'lambda_max': lambda_max, 'lambda_min_ub': lambda_min_ub})
                    if verbose:
                        print(f'{domain_name}: M{k}, p = {p}, ncells = {n:>3d}: lambda_max - 1 = {lambda_max - 1:.6e}, '
                              f'lambda_min_ub - 1 = {lambda_min_ub - 1:.2e} ({time.time()-t0:.3g} s)')

                rows = _merge_rows(rows, new_rows)
                _write_rates(filename, rows, header_info)

            if verbose:
                for k in space_list:
                    sel    = sorted([r for r in rows if r['space'] == k and r['degree'] == p and r['ncells'] in ncells_list],
                                    key=lambda r: r['ncells'])
                    orders = observed_orders([r['ncells'] for r in sel], [r['lambda_max'] - 1 for r in sel])
                    print(f'{domain_name}: M{k}, p = {p}: observed orders of lambda_max - 1: '
                          + ', '.join(f'{q:.2f}' for q in orders))

        if verbose:
            print(f'{domain_name}: results written to {filename}')

    return filenames

# ----------------------------------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(description='Compute kappa_sp(B^k M^k) of the scalar spaces on refined meshes '
                                                 '(convergence rates, experiment 1).')
    parser.add_argument('--domains', nargs='+', choices=list(RATE_SETTINGS.keys()), default=None,
                        help=f'Domains (default: {" ".join(DEFAULT_DOMAINS)}).')
    parser.add_argument('--ncells', nargs='+', type=int, default=None,
                        help='Numbers of cells per direction (default: see RATE_SETTINGS).')
    parser.add_argument('--degrees', nargs='+', type=int, default=None,
                        help='Degrees p of V_h^0 (default: see RATE_SETTINGS).')
    parser.add_argument('--spaces', nargs='+', type=int, default=None,
                        help='Indices k of the scalar spaces V_h^k, 0 and/or d (default: both).')
    parser.add_argument('--tol', type=float, default=1e-12,
                        help='Relative tolerance of the eigenvalue computation (default: 1e-12).')
    parser.add_argument('--data-dir', default=None,
                        help='Folder of the data files (default: data_rates/ next to this file).')
    parser.add_argument('--quiet', action='store_true', help='Do not print progress.')
    return parser.parse_args()

if __name__ == '__main__':
    args = _parse_args()
    get_experiment1_rates(domains  = args.domains,
                          ncells   = args.ncells,
                          degrees  = args.degrees,
                          spaces   = args.spaces,
                          tol      = args.tol,
                          data_dir = args.data_dir,
                          verbose  = not args.quiet)
