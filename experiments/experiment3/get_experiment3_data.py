"""
Experiment 3: PCG iterations and solve times for mass matrices with the WHAM, LST, Kronecker and Jacobi preconditioners
and without preconditioner.

For all spaces V_h^k of the 2d (H1 - Hcurl - L2) and 3d (H1 - Hcurl - Hdiv - L2) spline de Rham sequences on the
domains and discretizations of Section 6.3 of the paper, solves the mass system M^k x = b of the L2 projection of

    f_2(x, y)    = cos(pi x) cos(pi y)                  (2d, scalar spaces),    (f_2, f_2)      (2d, vector-valued)
    f_3(x, y, z) = cos(pi x) cos(pi y) cos(pi z)        (3d, scalar spaces),    (f_3, f_3, f_3) (3d, vector-valued)

with PSYDAC's (preconditioned) conjugate gradient method, zero initial guess, and the absolute tolerance TOL on the
Euclidean norm of the residual. The preconditioners are

    wham     B = M_hat^{-1} M_{G^{-1}} M_hat^{-1}                                    (weight-adjusted mass preconditioner)
    lst     B = D^{-1/2} D_hat^{1/2} M_hat^{-1} D_hat^{1/2} D^{-1/2}               (Loli, Sangalli, Tani)
    kron    B = M_hat^{-1}                                                          (Kronecker)
    jacobi  B = D^{-1}                                                              (Jacobi)
    none    no preconditioner

with M_hat the reference mass matrix, D = diag(M^k) and D_hat = diag(M_hat).

Stored per solve: the number of CG iterations niter, whether the solver converged within MAXITER iterations, the solve
time averaged over reps repetitions, and the setup time of the preconditioner (wham, lst, jacobi: for this space; kron:
for all spaces of the sequence at once). Setup times include PSYDAC's symbolic preprocessing and, on a first run,
just-in-time compilation of assembly kernels. Slow solves (SLOW_SOLVES) are repeated only REPS_SLOW times.

Results are written to one text file per domain (one row per domain, space, number of cells, degree and
preconditioner). By default, new results are merged into the existing file of that domain: rows with the same
(space, ncells, degree, preconditioner) are replaced, all other rows are kept. Use new_file=True (--new-file) to write
to a new, time-stamped file instead.

Calling the script without arguments computes all data of Section 6.3 (this takes a long time, in particular in 3d).

Examples
--------
    python get_experiment3_data.py
    python get_experiment3_data.py --domains Kite --ncells 16 --degrees 6 --reps 1 --reps-slow 1
    python get_experiment3_data.py --domains Blade --preconditioners wham lst --new-file

    from get_experiment3_data import get_experiment3_data
    get_experiment3_data(domains=['Kite'], ncells=[16], degrees=[6], reps=1, reps_slow=1)

"""
import  os
import  time
import  argparse
import  datetime

# PSYDAC, SymPDE and implementation are imported inside get_experiment3_data, so that read_data (used for the tables)
# only requires numpy.

__all__ = ('PAPER_SETTINGS', 'PRECONDITIONERS', 'COLUMNS', 'TOL', 'MAXITER', 'REPS', 'REPS_SLOW', 'SLOW_SOLVES',
           'get_experiment3_data', 'read_data', 'default_data_dir')

# Discretizations (ncells, degree) used in Section 6.3 of the paper (isotropic: same number of cells and degree in every
# direction).
PAPER_SETTINGS = {
    'Colella'   : {'dim': 2, 'discretizations': [(16, 6), (64, 3)]},
    'Kite'      : {'dim': 2, 'discretizations': [(16, 6), (64, 3)]},
    'Colella3D' : {'dim': 3, 'discretizations': [(16, 5), (32, 3)]},
    'Blade'     : {'dim': 3, 'discretizations': [(16, 5), (32, 3)]},
}

PRECONDITIONERS = ('wham', 'lst', 'kron', 'jacobi', 'none')

TOL         = 1e-8      # absolute tolerance on the Euclidean norm of the residual
MAXITER     = 1000      # maximum number of CG iterations
REPS        = 100       # repetitions of each solve, the solve time is averaged over them ...
REPS_SLOW   = 3         # ... except for the slow solves below

# (preconditioner, domain) pairs repeated only REPS_SLOW times; None = all domains
SLOW_SOLVES = (('jacobi', None), ('none', None), ('kron', 'Blade'))

COLUMNS = ('domain', 'dim', 'space', 'ncells', 'degree', 'preconditioner', 'niter', 'converged',
           't_solve', 't_setup', 'reps', 'tol')

def default_data_dir():
    """The folder data/ next to this file."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

def is_slow(pc, domain_name):
    """Whether the solve with preconditioner pc on domain_name is repeated only REPS_SLOW times."""
    return any(pc == slow_pc and slow_domain in (None, domain_name) for slow_pc, slow_domain in SLOW_SOLVES)

# ----------------------------------------------------------------------------------------------------
# Mass matrices and right-hand sides
# ----------------------------------------------------------------------------------------------------

def _get_forms(domain, derham):
    """Bilinear forms of the unweighted mass matrices and linear forms of the L2 projections of f_2 / f_3."""
    from sympy           import pi, cos, Tuple
    from sympde.topology import elements_of
    from sympde.expr     import integral, BilinearForm, LinearForm
    from sympde.calculus import inner

    coordinates = domain.coordinates
    scalar_fun  = 1
    for x in coordinates:
        scalar_fun = scalar_fun * cos(pi*x)
    vector_fun  = Tuple(*[scalar_fun] * len(coordinates))

    mass_forms = []
    rhs_forms  = []
    for Vk in derham.spaces:
        u, v = elements_of(Vk, names='u, v')
        if Vk.kind.name in ('h1', 'l2'):
            mass_forms.append(BilinearForm((u, v), integral(domain, u*v)))
            rhs_forms .append(LinearForm(v, integral(domain, v*scalar_fun)))
        else:
            mass_forms.append(BilinearForm((u, v), integral(domain, inner(u, v))))
            rhs_forms .append(LinearForm(v, integral(domain, inner(v, vector_fun))))
    return mass_forms, rhs_forms

# ----------------------------------------------------------------------------------------------------
# Reading and writing data files
# ----------------------------------------------------------------------------------------------------

def read_data(filename):
    """
    Read an experiment 3 data file.

    Returns
    -------
    rows : list of dict
        One dict per row, with keys COLUMNS. Missing values (not measured) are float('nan').

    """
    rows = []
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if line == '' or line.startswith('#'):
                continue
            entries = line.split()
            assert len(entries) == len(COLUMNS), f'Unexpected line in {filename}: {line}'
            domain, dim, space, ncells, degree, pc, niter, converged, t_solve, t_setup, reps, tol = entries
            rows.append({'domain'         : domain,
                         'dim'            : int(dim),
                         'space'          : int(space),
                         'ncells'         : int(ncells),
                         'degree'         : int(degree),
                         'preconditioner' : pc,
                         'niter'          : int(niter),
                         'converged'      : converged == 'True',
                         't_solve'        : float(t_solve),
                         't_setup'        : float(t_setup),
                         'reps'           : int(reps),
                         'tol'            : float(tol)})
    return rows

def _write_data(filename, rows, header_info):
    pc_order = {pc: i for i, pc in enumerate(PRECONDITIONERS)}
    rows = sorted(rows, key=lambda r: (r['ncells'], r['degree'], r['space'], pc_order[r['preconditioner']]))
    txt  = '# Experiment 3: PCG solves with the mass matrices M^k of the spline de Rham sequence. space = k,\n'
    txt += '# ncells = number of cells per direction, degree = spline degree p of V_h^0 in every direction,\n'
    txt += '# niter = number of CG iterations, converged = residual below tol within the maximum number of iterations,\n'
    txt += '# t_solve = solve time in seconds averaged over reps solves, t_setup = setup time of the preconditioner in\n'
    txt += '# seconds (kron: all spaces of the sequence at once), tol = absolute tolerance on the Euclidean norm of the\n'
    txt += '# residual. nan = not measured.\n'
    for key, value in header_info.items():
        txt += f'# {key}: {value}\n'
    txt += '#\n'
    widths = (12, 6, 6, 6, 6, 14, 6, 9, 24, 24, 6, 8)
    txt += '# ' + '  '.join(f'{c:>{w}}' for c, w in zip(COLUMNS, widths))[2:] + '\n'
    for r in rows:
        txt += '  '.join([f'{r["domain"]:>12}', f'{r["dim"]:>6d}', f'{r["space"]:>6d}', f'{r["ncells"]:>6d}',
                          f'{r["degree"]:>6d}', f'{r["preconditioner"]:>14}', f'{r["niter"]:>6d}',
                          f'{str(r["converged"]):>9}', f'{r["t_solve"]:>24.16e}', f'{r["t_setup"]:>24.16e}',
                          f'{r["reps"]:>6d}', f'{r["tol"]:>8.1e}']) + '\n'
    with open(filename, 'w') as f:
        f.write(txt)

def _merge_rows(old_rows, new_rows):
    """Replace rows with the same (space, ncells, degree, preconditioner)."""
    merged = {(r['space'], r['ncells'], r['degree'], r['preconditioner']): dict(r) for r in old_rows}
    for r in new_rows:
        merged[(r['space'], r['ncells'], r['degree'], r['preconditioner'])] = dict(r)
    return list(merged.values())

# ----------------------------------------------------------------------------------------------------
# Main function
# ----------------------------------------------------------------------------------------------------

def get_experiment3_data(domains=None, ncells=None, degrees=None, spaces=None, preconditioners=None,
                         tol=TOL, maxiter=MAXITER, reps=REPS, reps_slow=REPS_SLOW,
                         data_dir=None, new_file=False, verbose=True):
    """
    Compute PCG iterations and solve times (Section 6.3 of the paper).

    Parameters
    ----------
    domains : list of str | None
        Subset of PAPER_SETTINGS.keys(). Default: all four domains.

    ncells, degrees : list of int | None
        Numbers of cells per direction and spline degrees p of V_h^0 (in every direction). If both are None (default),
        the discretizations of PAPER_SETTINGS are used. Otherwise all combinations of ncells and degrees are computed,
        where a list that is None is replaced by the values of PAPER_SETTINGS for that domain.

    spaces : list of int | None
        Indices k of the spaces V_h^k. Indices that do not exist for a domain (k=3 in 2d) are skipped.
        Default: all spaces.

    preconditioners : list of str | None
        Subset of PRECONDITIONERS ('none' = no preconditioner). Default: all.

    tol : float
        Absolute tolerance on the Euclidean norm of the residual. Default: TOL = 1e-8, as in the paper.

    maxiter : int
        Maximum number of CG iterations. Default: MAXITER = 1000, as in the paper.

    reps, reps_slow : int
        Number of repetitions of each solve (the solve time is averaged), and of the slow solves listed in
        SLOW_SOLVES. Default: REPS = 100 and REPS_SLOW = 3, as in the paper.

    data_dir : str | None
        Folder of the data files. Default: data/ next to this file.

    new_file : bool
        If False (default), results are merged into data_dir/pcg_solves_<domain>.txt (created if necessary).
        If True, results are written to a new file data_dir/pcg_solves_<domain>_<timestamp>.txt.

    verbose : bool
        Print progress and results.

    Returns
    -------
    filenames : dict
        Domain name -> data file that was written.

    """
    from mpi4py                             import MPI
    from sympde.topology                    import Square, Cube, Derham
    from psydac.api.settings                import PSYDAC_BACKEND_GPYCCEL
    from psydac.api.discretization          import discretize
    from psydac.linalg.solvers              import inverse
    from implementation.wham_preconditioner        import construct_wham_preconditioner
    from implementation.kronecker_preconditioner  import construct_Kronecker_preconditioners
    from implementation.domains                   import get_mapping
    from implementation.sympde_settings           import skip_sympde_linearity_check

    skip_sympde_linearity_check()   # see implementation/sympde_settings.py

    if domains is None:
        domains = list(PAPER_SETTINGS.keys())
    for domain_name in domains:
        assert domain_name in PAPER_SETTINGS, f'{domain_name = } not in {list(PAPER_SETTINGS.keys())}.'
    if preconditioners is None:
        preconditioners = list(PRECONDITIONERS)
    for pc in preconditioners:
        assert pc in PRECONDITIONERS, f'{pc = } not in {PRECONDITIONERS}.'
    assert len(preconditioners) > 0, 'Nothing to compute: no preconditioner selected.'

    if data_dir is None:
        data_dir = default_data_dir()
    os.makedirs(data_dir, exist_ok=True)

    comm      = MPI.COMM_WORLD
    backend   = PSYDAC_BACKEND_GPYCCEL
    timestamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    filenames = {}

    for domain_name in domains:

        settings = PAPER_SETTINGS[domain_name]
        dim      = settings['dim']
        if ncells is None and degrees is None:
            discretizations = settings['discretizations']
        else:
            ncells_list     = sorted({n for n, _ in settings['discretizations']}) if ncells  is None else ncells
            degree_list     = sorted({p for _, p in settings['discretizations']}) if degrees is None else degrees
            discretizations = [(n, p) for n in ncells_list for p in degree_list]
        space_list = list(range(dim+1)) if spaces is None else [k for k in spaces if 0 <= k <= dim]
        if len(space_list) == 0:
            continue

        if new_file:
            filename = os.path.join(data_dir, f'pcg_solves_{domain_name}_{timestamp}.txt')
            assert not os.path.exists(filename)
        else:
            filename = os.path.join(data_dir, f'pcg_solves_{domain_name}.txt')
        filenames[domain_name] = filename

        rows = read_data(filename) if os.path.exists(filename) else []

        header_info = {'domain'     : domain_name,
                       'quadrature' : 'PSYDAC default (degree + 1 points per direction)',
                       'updated'    : datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

        mapping        = get_mapping(domain_name)
        if dim == 2:
            logical_domain = Square('S', bounds1=(0, 1), bounds2=(0, 1))
            sequence       = ['h1', 'hcurl', 'l2']
        else:
            logical_domain = Cube('C', bounds1=(0, 1), bounds2=(0, 1), bounds3=(0, 1))
            sequence       = ['h1', 'hcurl', 'hdiv', 'l2']
        domain         = mapping(logical_domain)
        derham         = Derham(domain, sequence=sequence)
        mass_forms, rhs_forms = _get_forms(domain, derham)

        for n, p in discretizations:
            if verbose:
                print(f'{domain_name}: ncells = {n}, degree = {p}')

            domain_h = discretize(domain, ncells=[n]*dim, periodic=[False]*dim, comm=comm)
            derham_h = discretize(derham, domain_h, degree=[p]*dim)

            if 'kron' in preconditioners:
                t0          = time.time()
                kron_pcs    = construct_Kronecker_preconditioners(derham_h)
                t_kron      = time.time() - t0

            new_rows = []
            for k in space_list:
                Vh = derham_h.spaces[k]
                M  = discretize(mass_forms[k], domain_h, (Vh, Vh), backend=backend).assemble()
                b  = discretize(rhs_forms[k],  domain_h, Vh,       backend=backend).assemble()

                for pc in PRECONDITIONERS:
                    if pc not in preconditioners:
                        continue

                    t0 = time.time()
                    if pc == 'wham':
                        B = construct_wham_preconditioner(domain_h, Vh, backend=backend)
                    elif pc == 'lst':
                        B, = derham_h.LST_preconditioners(**{f'M{k}': M})
                    elif pc == 'kron':
                        B = kron_pcs[k]
                    elif pc == 'jacobi':
                        B = M.diagonal(inverse=True, sqrt=False)
                    else:
                        B = None
                    t_setup = time.time() - t0 if pc != 'kron' else t_kron
                    if pc == 'none':
                        t_setup = 0.

                    # PSYDAC counts the initial residual as an iteration: maxiter+1 allows maxiter CG iterations
                    M_inv = inverse(M, 'CG', pc=B, maxiter=maxiter+1, tol=tol)

                    pc_reps = reps_slow if is_slow(pc, domain_name) else reps
                    T = 0.
                    for _ in range(pc_reps):
                        t0 = time.time()
                        x  = M_inv @ b
                        T += time.time() - t0
                    info = M_inv.get_info()

                    row = {'domain': domain_name, 'dim': dim, 'space': k, 'ncells': n, 'degree': p,
                           'preconditioner': pc, 'niter': info['niter'] - 1, 'converged': info['success'],
                           't_solve': T / pc_reps, 't_setup': t_setup, 'reps': pc_reps, 'tol': tol}
                    new_rows.append(row)
                    if verbose:
                        print(f'    M{k}: {pc:<6}  niter = {row["niter"]:>4d}{"" if row["converged"] else " (not converged)"}'
                              f'  t_solve = {row["t_solve"]:.3g} s ({pc_reps} reps)  t_setup = {t_setup:.3g} s')

            # write after every discretization, so that long runs can be interrupted without losing results
            rows = _merge_rows(rows, new_rows)
            _write_data(filename, rows, header_info)

        if verbose:
            print(f'{domain_name}: results written to {filename}')

    return filenames

# ----------------------------------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(description='Compute the PCG iterations and solve times of Section 6.3 (experiment 3).')
    parser.add_argument('--domains', nargs='+', choices=list(PAPER_SETTINGS.keys()), default=None,
                        help='Domains (default: all).')
    parser.add_argument('--ncells', nargs='+', type=int, default=None,
                        help='Numbers of cells per direction (default: as in the paper).')
    parser.add_argument('--degrees', nargs='+', type=int, default=None,
                        help='Degrees p of V_h^0 (default: as in the paper).')
    parser.add_argument('--spaces', nargs='+', type=int, default=None,
                        help='Indices k of the spaces V_h^k (default: all).')
    parser.add_argument('--preconditioners', nargs='+', choices=list(PRECONDITIONERS), default=None,
                        help='Preconditioners, none = no preconditioner (default: all).')
    parser.add_argument('--tol', type=float, default=TOL,
                        help=f'Absolute tolerance on the Euclidean norm of the residual (default: {TOL:g}).')
    parser.add_argument('--maxiter', type=int, default=MAXITER,
                        help=f'Maximum number of CG iterations (default: {MAXITER}).')
    parser.add_argument('--reps', type=int, default=REPS,
                        help=f'Repetitions of each solve (default: {REPS}).')
    parser.add_argument('--reps-slow', type=int, default=REPS_SLOW,
                        help=f'Repetitions of the slow solves: Jacobi, no preconditioner, Kronecker on Blade (default: {REPS_SLOW}).')
    parser.add_argument('--data-dir', default=None,
                        help='Folder of the data files (default: data/ next to this file).')
    parser.add_argument('--new-file', action='store_true',
                        help='Write to a new, time-stamped file instead of merging into the existing one.')
    parser.add_argument('--quiet', action='store_true', help='Do not print progress.')
    return parser.parse_args()

if __name__ == '__main__':
    args = _parse_args()
    get_experiment3_data(domains         = args.domains,
                         ncells          = args.ncells,
                         degrees         = args.degrees,
                         spaces          = args.spaces,
                         preconditioners = args.preconditioners,
                         tol             = args.tol,
                         maxiter         = args.maxiter,
                         reps            = args.reps,
                         reps_slow       = args.reps_slow,
                         data_dir        = args.data_dir,
                         new_file        = args.new_file,
                         verbose         = not args.quiet)
