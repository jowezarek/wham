"""
Experiment 1: condition numbers of unpreconditioned and WHAM-preconditioned mass matrices.

Computes, for all spaces V_h^k of the 2d (H1 - Hcurl - L2) and 3d (H1 - Hcurl - Hdiv - L2) spline de Rham
sequences on the domains of Section 6.1 of the paper,

    kappa_no_pc  = lambda_max(M^k) / lambda_min(M^k)                 (condition number of the mass matrix M^k)
    kappa_wham    = lambda_max(B^k M^k) / lambda_min(B^k M^k)         (spectral condition number, B^k = WHAM preconditioner)

Results are written to one text file per domain (one row per domain, space, number of cells and degree).
By default, new results are merged into the existing file of that domain: rows with the same (space, ncells, degree)
are replaced, all other rows are kept. Use new_file=True (--new-file) to write to a new, time-stamped file instead.

Calling the script without arguments computes all data of Section 6.1 (this takes a long time, in particular in 3d).

Examples
--------
    python get_experiment1_data.py
    python get_experiment1_data.py --domains Kite --ncells 16 32 --degrees 1 2 --spaces 0 1
    python get_experiment1_data.py --domains Blade --no-unpreconditioned --new-file

    from get_experiment1_data import get_experiment1_data
    get_experiment1_data(domains=['Kite'], ncells=[16], degrees=[1, 2], spaces=[0])

"""
import  os
import  time
import  inspect
import  argparse
import  datetime
import  numpy   as np

# PSYDAC, SymPDE and implementation are imported inside get_experiment1_data, so that read_data (used for plotting)
# only requires numpy.

__all__ = ('PAPER_SETTINGS', 'COLUMNS', 'get_experiment1_data', 'read_data', 'default_data_dir')

# Discretizations used in Section 6.1 of the paper (isotropic: same number of cells and degree in every direction).
PAPER_SETTINGS = {
    'Colella'   : {'dim': 2, 'ncells': [16, 32, 64], 'degrees': [1, 2, 3, 4]},
    'Kite'      : {'dim': 2, 'ncells': [16, 32, 64], 'degrees': [1, 2, 3, 4]},
    'Colella3D' : {'dim': 3, 'ncells': [8, 12],      'degrees': [1, 2, 3, 4]},
    'Blade'     : {'dim': 3, 'ncells': [8, 12],      'degrees': [1, 2, 3, 4]},
}

COLUMNS = ('domain', 'dim', 'space', 'ncells', 'degree', 'kappa_no_pc', 'kappa_wham')

def default_data_dir():
    """The folder data/ next to this file."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

# ----------------------------------------------------------------------------------------------------
# Condition numbers
# ----------------------------------------------------------------------------------------------------

def get_cond(A):
    """
    Return lambda_max / lambda_min of the (dense) matrix A.

    A is either an SPD mass matrix or a preconditioned mass matrix B M, which has real positive eigenvalues
    (it is similar to the SPD matrix B^{1/2} M B^{1/2}). Imaginary parts caused by round-off are discarded.

    """
    eigenvalues = np.linalg.eigvals(A)
    max_abs_imag = np.max(np.abs(eigenvalues.imag))
    if max_abs_imag > 1e-14:
        print(f'! Warning ! Maximum absolute imaginary part {max_abs_imag} exceeds 1e-14')
    eigenvalues_real = eigenvalues.real
    return eigenvalues_real.max() / eigenvalues_real.min()

def _get_mass_forms(domain, derham):
    """Bilinear forms of the unweighted mass matrices of all spaces of the de Rham sequence."""
    from sympde.topology import elements_of
    from sympde.expr     import integral, BilinearForm
    from sympde.calculus import inner
    forms = []
    for Vk in derham.spaces:
        u, v = elements_of(Vk, names='u, v')
        expr = u*v if Vk.kind.name in ('h1', 'l2') else inner(u, v)
        forms.append(BilinearForm((u, v), integral(domain, expr)))
    return forms

# ----------------------------------------------------------------------------------------------------
# Reading and writing data files
# ----------------------------------------------------------------------------------------------------

def read_data(filename):
    """
    Read an experiment 1 data file.

    Returns
    -------
    rows : list of dict
        One dict per row, with keys COLUMNS. Missing values (not computed) are float('nan').

    """
    rows = []
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if line == '' or line.startswith('#'):
                continue
            entries = line.split()
            assert len(entries) == len(COLUMNS), f'Unexpected line in {filename}: {line}'
            domain, dim, space, ncells, degree, kappa_no_pc, kappa_wham = entries
            rows.append({'domain'      : domain,
                         'dim'         : int(dim),
                         'space'       : int(space),
                         'ncells'      : int(ncells),
                         'degree'      : int(degree),
                         'kappa_no_pc' : float(kappa_no_pc),
                         'kappa_wham'   : float(kappa_wham)})
    return rows

def _write_data(filename, rows, header_info):
    rows = sorted(rows, key=lambda r: (r['space'], r['ncells'], r['degree']))
    txt  = '# Experiment 1: condition numbers of unpreconditioned (kappa_no_pc) and WHAM-preconditioned (kappa_wham)\n'
    txt += '# mass matrices M^k of the spline de Rham sequence. space = k, ncells = number of cells per direction,\n'
    txt += '# degree = spline degree p of V_h^0 in every direction. nan = not computed.\n'
    for key, value in header_info.items():
        txt += f'# {key}: {value}\n'
    txt += '#\n'
    widths = (12, 12, 12, 12, 12, 24, 24)
    txt += '# ' + '  '.join(f'{c:>{w}}' for c, w in zip(COLUMNS, widths))[2:] + '\n'
    for r in rows:
        txt += '  '.join([f'{r["domain"]:>12}', f'{r["dim"]:>12d}', f'{r["space"]:>12d}', f'{r["ncells"]:>12d}',
                          f'{r["degree"]:>12d}', f'{r["kappa_no_pc"]:>24.16e}', f'{r["kappa_wham"]:>24.16e}']) + '\n'
    with open(filename, 'w') as f:
        f.write(txt)

def _merge_rows(old_rows, new_rows):
    """Replace rows with the same (space, ncells, degree); a value not computed in the new row (nan) keeps the old one."""
    merged = {(r['space'], r['ncells'], r['degree']): dict(r) for r in old_rows}
    for r in new_rows:
        key = (r['space'], r['ncells'], r['degree'])
        if key in merged:
            for col in ('kappa_no_pc', 'kappa_wham'):
                if not np.isnan(r[col]):
                    merged[key][col] = r[col]
        else:
            merged[key] = dict(r)
    return list(merged.values())

# ----------------------------------------------------------------------------------------------------
# Main function
# ----------------------------------------------------------------------------------------------------

def get_experiment1_data(domains=None, ncells=None, degrees=None, spaces=None, unpreconditioned=True, wham=True,
                         data_dir=None, new_file=False, nquads=None, verbose=True):
    """
    Compute condition numbers of unpreconditioned and WHAM-preconditioned mass matrices (Section 6.1 of the paper).

    Parameters
    ----------
    domains : list of str | None
        Subset of PAPER_SETTINGS.keys(). Default: all four domains.

    ncells : list of int | None
        Numbers of cells per direction. Default: the values of PAPER_SETTINGS for each domain.

    degrees : list of int | None
        Spline degrees p of V_h^0 (in every direction). Default: the values of PAPER_SETTINGS for each domain.

    spaces : list of int | None
        Indices k of the spaces V_h^k. Indices that do not exist for a domain (k=3 in 2d) are skipped.
        Default: all spaces.

    unpreconditioned, wham : bool
        Whether to compute kappa_no_pc and/or kappa_wham. A value not computed is stored as nan
        (and, when merging into an existing file, does not overwrite an existing value).

    data_dir : str | None
        Folder of the data files. Default: data/ next to this file.

    new_file : bool
        If False (default), results are merged into data_dir/condition_numbers_<domain>.txt (created if necessary).
        If True, results are written to a new file data_dir/condition_numbers_<domain>_<timestamp>.txt.

    nquads : list of int | None
        Number of quadrature points per direction. Default (None): PSYDAC's default, degree + 1 per direction,
        which is what was used for the paper.

    verbose : bool
        Print progress and timings.

    Returns
    -------
    filenames : dict
        Domain name -> data file that was written.

    """
    from mpi4py                         import MPI
    from sympde.topology                import Square, Cube, Derham
    from psydac.api.settings            import PSYDAC_BACKEND_GPYCCEL
    from psydac.api.discretization      import discretize
    from implementation.utils                 import toarray
    from implementation.wham_preconditioner    import construct_wham_preconditioner
    from implementation.domains               import get_mapping
    from implementation.sympde_settings       import skip_sympde_linearity_check

    skip_sympde_linearity_check()   # see implementation/sympde_settings.py

    if domains is None:
        domains = list(PAPER_SETTINGS.keys())
    for domain_name in domains:
        assert domain_name in PAPER_SETTINGS, f'{domain_name = } not in {list(PAPER_SETTINGS.keys())}.'
    assert unpreconditioned or wham, 'Nothing to compute: both unpreconditioned and wham are False.'

    if nquads is not None and 'nquads' not in inspect.signature(construct_wham_preconditioner).parameters:
        raise NotImplementedError('construct_wham_preconditioner does not accept nquads yet, so the WHAM preconditioner '
                                  'would be assembled with a different quadrature than the mass matrix.')
    discretize_kwargs = {} if nquads is None else {'nquads': nquads}
    pc_kwargs         = {} if nquads is None else {'nquads': nquads}

    if data_dir is None:
        data_dir = default_data_dir()
    os.makedirs(data_dir, exist_ok=True)

    comm      = MPI.COMM_WORLD
    backend   = PSYDAC_BACKEND_GPYCCEL
    timestamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    filenames = {}

    for domain_name in domains:

        settings       = PAPER_SETTINGS[domain_name]
        dim            = settings['dim']
        ncells_list    = settings['ncells']  if ncells  is None else ncells
        degree_list    = settings['degrees'] if degrees is None else degrees
        space_list     = list(range(dim+1))  if spaces  is None else [k for k in spaces if 0 <= k <= dim]
        if len(space_list) == 0:
            continue

        if new_file:
            filename = os.path.join(data_dir, f'condition_numbers_{domain_name}_{timestamp}.txt')
            assert not os.path.exists(filename)
        else:
            filename = os.path.join(data_dir, f'condition_numbers_{domain_name}.txt')
        filenames[domain_name] = filename

        rows = read_data(filename) if os.path.exists(filename) else []

        header_info = {'domain'     : domain_name,
                       'quadrature' : 'PSYDAC default (degree + 1 points per direction)' if nquads is None else f'nquads = {nquads}',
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
        mass_forms     = _get_mass_forms(domain, derham)

        for p in degree_list:
            for n in ncells_list:
                if verbose:
                    print(f'{domain_name}: ncells = {n}, degree = {p}')

                domain_h = discretize(domain, ncells=[n]*dim, periodic=[False]*dim, comm=comm)
                derham_h = discretize(derham, domain_h, degree=[p]*dim)

                new_rows = []
                for k in space_list:
                    Vh = derham_h.spaces[k]
                    M  = discretize(mass_forms[k], domain_h, (Vh, Vh), backend=backend, **discretize_kwargs).assemble()

                    kappa_no_pc = float('nan')
                    if unpreconditioned:
                        t0 = time.time()
                        kappa_no_pc = get_cond(M.toarray())
                        if verbose:
                            print(f'    M{k}: kappa_no_pc = {kappa_no_pc:.5g} ({time.time()-t0:.3g} s)')

                    kappa_wham = float('nan')
                    if wham:
                        t0 = time.time()
                        B_wham = construct_wham_preconditioner(domain_h, Vh, backend=backend, **pc_kwargs)
                        kappa_wham = get_cond(toarray(B_wham @ M))
                        if verbose:
                            print(f'    M{k}: kappa_wham   = {kappa_wham:.5g} ({time.time()-t0:.3g} s)')

                    new_rows.append({'domain': domain_name, 'dim': dim, 'space': k, 'ncells': n, 'degree': p,
                                     'kappa_no_pc': kappa_no_pc, 'kappa_wham': kappa_wham})

                # write after every discretization, so that long runs can be interrupted without losing results
                rows = _merge_rows(rows, new_rows)
                _write_data(filename, rows, header_info)

        if verbose:
            print(f'{domain_name}: results written to {filename}')

    return filenames

# ----------------------------------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(description='Compute the condition numbers of Section 6.1 (experiment 1).')
    parser.add_argument('--domains', nargs='+', choices=list(PAPER_SETTINGS.keys()), default=None,
                        help='Domains (default: all).')
    parser.add_argument('--ncells', nargs='+', type=int, default=None,
                        help='Numbers of cells per direction (default: as in the paper).')
    parser.add_argument('--degrees', nargs='+', type=int, default=None,
                        help='Degrees p of V_h^0 (default: 1 2 3 4).')
    parser.add_argument('--spaces', nargs='+', type=int, default=None,
                        help='Indices k of the spaces V_h^k (default: all).')
    parser.add_argument('--no-unpreconditioned', action='store_true',
                        help='Do not compute condition numbers of the unpreconditioned mass matrices.')
    parser.add_argument('--no-wham', action='store_true',
                        help='Do not compute condition numbers of the WHAM-preconditioned mass matrices.')
    parser.add_argument('--data-dir', default=None,
                        help='Folder of the data files (default: data/ next to this file).')
    parser.add_argument('--new-file', action='store_true',
                        help='Write to a new, time-stamped file instead of merging into the existing one.')
    parser.add_argument('--nquads', nargs='+', type=int, default=None,
                        help='Quadrature points per direction (default: PSYDAC default, degree + 1).')
    parser.add_argument('--quiet', action='store_true', help='Do not print progress.')
    return parser.parse_args()

if __name__ == '__main__':
    args = _parse_args()
    get_experiment1_data(domains          = args.domains,
                         ncells           = args.ncells,
                         degrees          = args.degrees,
                         spaces           = args.spaces,
                         unpreconditioned = not args.no_unpreconditioned,
                         wham              = not args.no_wham,
                         data_dir         = args.data_dir,
                         new_file         = args.new_file,
                         nquads           = args.nquads,
                         verbose          = not args.quiet)
