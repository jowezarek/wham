"""
Experiment 2: condition numbers of mass matrices preconditioned with WHAM, LST, Kronecker and Jacobi preconditioners.

Computes, for all spaces V_h^k of the 2d (H1 - Hcurl - L2) and 3d (H1 - Hcurl - Hdiv - L2) spline de Rham
sequences on the domains and discretizations of Section 6.2 of the paper, the spectral condition numbers

    kappa_<pc> = lambda_max(B M^k) / lambda_min(B M^k)

for the preconditioners B of the paper:

    wham     B = M_hat^{-1} M_{G^{-1}} M_hat^{-1}                                    (weight-adjusted mass preconditioner)
    lst     B = D^{-1/2} D_hat^{1/2} M_hat^{-1} D_hat^{1/2} D^{-1/2}               (Loli, Sangalli, Tani)
    kron    B = M_hat^{-1}                                                          (Kronecker)
    jacobi  B = D^{-1}                                                              (Jacobi)

with M_hat the reference mass matrix, D = diag(M^k) and D_hat = diag(M_hat).

Results are written to one text file per domain (one row per domain, space, number of cells and degree).
By default, new results are merged into the existing file of that domain: rows with the same (space, ncells, degree)
are replaced, all other rows are kept. Use new_file=True (--new-file) to write to a new, time-stamped file instead.

Calling the script without arguments computes all data of Section 6.2 (this takes a long time, in particular for
64 cells in 2d and in 3d).

Examples
--------
    python get_experiment2_data.py
    python get_experiment2_data.py --domains Kite --ncells 16 --degrees 6 --spaces 1
    python get_experiment2_data.py --domains Blade --preconditioners wham lst --new-file

    from get_experiment2_data import get_experiment2_data
    get_experiment2_data(domains=['Kite'], ncells=[16], degrees=[6], spaces=[1])

"""
import  os
import  time
import  argparse
import  datetime
import  numpy   as np

# PSYDAC, SymPDE and implementation are imported inside get_experiment2_data, so that read_data (used for the tables)
# only requires numpy.

__all__ = ('PAPER_SETTINGS', 'PRECONDITIONERS', 'COLUMNS', 'get_experiment2_data', 'read_data', 'default_data_dir')

# Discretizations (ncells, degree) used in Section 6.2 of the paper (isotropic: same number of cells and degree in every
# direction).
PAPER_SETTINGS = {
    'Colella'   : {'dim': 2, 'discretizations': [(16, 6), (64, 3)]},
    'Kite'      : {'dim': 2, 'discretizations': [(16, 6), (64, 3)]},
    'Colella3D' : {'dim': 3, 'discretizations': [(8, 4)]},
    'Blade'     : {'dim': 3, 'discretizations': [(8, 4)]},
}

PRECONDITIONERS = ('wham', 'lst', 'kron', 'jacobi')

KAPPAS  = tuple(f'kappa_{pc}' for pc in PRECONDITIONERS)
COLUMNS = ('domain', 'dim', 'space', 'ncells', 'degree') + KAPPAS

def default_data_dir():
    """The folder data/ next to this file."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

# ----------------------------------------------------------------------------------------------------
# Condition numbers
# ----------------------------------------------------------------------------------------------------

def get_cond(A):
    """
    Return lambda_max / lambda_min of the (dense) matrix A.

    A is a preconditioned mass matrix B M with SPD B and M, which has real positive eigenvalues (it is similar to the
    SPD matrix B^{1/2} M B^{1/2}). Imaginary parts caused by round-off are discarded.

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
    Read an experiment 2 data file.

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
            row = {'domain' : entries[0],
                   'dim'    : int(entries[1]),
                   'space'  : int(entries[2]),
                   'ncells' : int(entries[3]),
                   'degree' : int(entries[4])}
            for col, entry in zip(KAPPAS, entries[5:]):
                row[col] = float(entry)
            rows.append(row)
    return rows

def _write_data(filename, rows, header_info):
    rows = sorted(rows, key=lambda r: (r['ncells'], r['degree'], r['space']))
    txt  = '# Experiment 2: spectral condition numbers of the mass matrices M^k of the spline de Rham sequence,\n'
    txt += '# preconditioned with the WHAM, LST, Kronecker (kron) and Jacobi preconditioners. space = k,\n'
    txt += '# ncells = number of cells per direction, degree = spline degree p of V_h^0 in every direction.\n'
    txt += '# nan = not computed.\n'
    for key, value in header_info.items():
        txt += f'# {key}: {value}\n'
    txt += '#\n'
    widths = (12, 12, 12, 12, 12) + (24,) * len(KAPPAS)
    txt += '# ' + '  '.join(f'{c:>{w}}' for c, w in zip(COLUMNS, widths))[2:] + '\n'
    for r in rows:
        txt += '  '.join([f'{r["domain"]:>12}', f'{r["dim"]:>12d}', f'{r["space"]:>12d}', f'{r["ncells"]:>12d}',
                          f'{r["degree"]:>12d}'] + [f'{r[col]:>24.16e}' for col in KAPPAS]) + '\n'
    with open(filename, 'w') as f:
        f.write(txt)

def _merge_rows(old_rows, new_rows):
    """Replace rows with the same (space, ncells, degree); a value not computed in the new row (nan) keeps the old one."""
    merged = {(r['space'], r['ncells'], r['degree']): dict(r) for r in old_rows}
    for r in new_rows:
        key = (r['space'], r['ncells'], r['degree'])
        if key in merged:
            for col in KAPPAS:
                if not np.isnan(r[col]):
                    merged[key][col] = r[col]
        else:
            merged[key] = dict(r)
    return list(merged.values())

# ----------------------------------------------------------------------------------------------------
# Main function
# ----------------------------------------------------------------------------------------------------

def get_experiment2_data(domains=None, ncells=None, degrees=None, spaces=None, preconditioners=None,
                         data_dir=None, new_file=False, verbose=True):
    """
    Compute condition numbers of preconditioned mass matrices (Section 6.2 of the paper).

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
        Subset of PRECONDITIONERS. Default: all. A value not computed is stored as nan
        (and, when merging into an existing file, does not overwrite an existing value).

    data_dir : str | None
        Folder of the data files. Default: data/ next to this file.

    new_file : bool
        If False (default), results are merged into data_dir/condition_numbers_<domain>.txt (created if necessary).
        If True, results are written to a new file data_dir/condition_numbers_<domain>_<timestamp>.txt.

    verbose : bool
        Print progress and timings.

    Returns
    -------
    filenames : dict
        Domain name -> data file that was written.

    """
    from mpi4py                             import MPI
    from sympde.topology                    import Square, Cube, Derham
    from psydac.api.settings                import PSYDAC_BACKEND_GPYCCEL
    from psydac.api.discretization          import discretize
    from implementation.utils                     import toarray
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
            filename = os.path.join(data_dir, f'condition_numbers_{domain_name}_{timestamp}.txt')
            assert not os.path.exists(filename)
        else:
            filename = os.path.join(data_dir, f'condition_numbers_{domain_name}.txt')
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
        mass_forms     = _get_mass_forms(domain, derham)

        for n, p in discretizations:
            if verbose:
                print(f'{domain_name}: ncells = {n}, degree = {p}')

            domain_h = discretize(domain, ncells=[n]*dim, periodic=[False]*dim, comm=comm)
            derham_h = discretize(derham, domain_h, degree=[p]*dim)

            if 'kron' in preconditioners:
                kron_pcs = construct_Kronecker_preconditioners(derham_h)

            new_rows = []
            for k in space_list:
                Vh = derham_h.spaces[k]
                M  = discretize(mass_forms[k], domain_h, (Vh, Vh), backend=backend).assemble()

                row = {'domain': domain_name, 'dim': dim, 'space': k, 'ncells': n, 'degree': p}
                for pc in PRECONDITIONERS:
                    row[f'kappa_{pc}'] = float('nan')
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
                    row[f'kappa_{pc}'] = get_cond(toarray(B @ M))
                    if verbose:
                        print(f'    M{k}: kappa_{pc:<6} = {row[f"kappa_{pc}"]:.5g} ({time.time()-t0:.3g} s)')

                new_rows.append(row)

            # write after every discretization, so that long runs can be interrupted without losing results
            rows = _merge_rows(rows, new_rows)
            _write_data(filename, rows, header_info)

        if verbose:
            print(f'{domain_name}: results written to {filename}')

    return filenames

# ----------------------------------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(description='Compute the condition numbers of Section 6.2 (experiment 2).')
    parser.add_argument('--domains', nargs='+', choices=list(PAPER_SETTINGS.keys()), default=None,
                        help='Domains (default: all).')
    parser.add_argument('--ncells', nargs='+', type=int, default=None,
                        help='Numbers of cells per direction (default: as in the paper).')
    parser.add_argument('--degrees', nargs='+', type=int, default=None,
                        help='Degrees p of V_h^0 (default: as in the paper).')
    parser.add_argument('--spaces', nargs='+', type=int, default=None,
                        help='Indices k of the spaces V_h^k (default: all).')
    parser.add_argument('--preconditioners', nargs='+', choices=list(PRECONDITIONERS), default=None,
                        help='Preconditioners (default: all).')
    parser.add_argument('--data-dir', default=None,
                        help='Folder of the data files (default: data/ next to this file).')
    parser.add_argument('--new-file', action='store_true',
                        help='Write to a new, time-stamped file instead of merging into the existing one.')
    parser.add_argument('--quiet', action='store_true', help='Do not print progress.')
    return parser.parse_args()

if __name__ == '__main__':
    args = _parse_args()
    get_experiment2_data(domains         = args.domains,
                         ncells          = args.ncells,
                         degrees         = args.degrees,
                         spaces          = args.spaces,
                         preconditioners = args.preconditioners,
                         data_dir        = args.data_dir,
                         new_file        = args.new_file,
                         verbose         = not args.quiet)
