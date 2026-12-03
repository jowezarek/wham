"""
Experiment 3: write the LaTeX tables of Section 6.3 from the data computed with get_experiment3_data.py.

Produces one table per discretization: 2d with 16 cells and p = 6, 2d with 64 cells and p = 3, 3d with 16 cells and
p = 5, and 3d with 32 cells and p = 3. Each entry gives the number of PCG iterations and the solve time in seconds for
the WHAM, LST, Kronecker and Jacobi preconditioners and without preconditioner, with one column per space V_h^k and
domain. Solves that did not converge are written as >maxiter / >time. Times are rounded to three significant digits;
times below one second are written as a \\times 10^b.

Examples
--------
    python make_experiment3_tables.py                       # all four tables in Tables/
    python make_experiment3_tables.py --tables pcg_3d_p5 --print

"""
import  os
import  argparse
import  numpy   as np

from    get_experiment3_data import read_data, default_data_dir

# One entry per table of Section 6.3. 'domains' maps the domain names to the column labels used in the table.
_CAPTION = r'{} PCG solves, ${}$ cells per direction and degree $p={}$. Each entry gives the number of iterations and the solve time in seconds{}'
_C3D     = r'; C3D as in Table~\ref{tab:cns-comp-3d}.'
TABLES = {
    'pcg_2d_p6' : {'dim': 2, 'ncells': 16, 'degree': 6,
                   'domains': {'Colella': 'Colella', 'Kite': 'Kite'},
                   'caption': _CAPTION.format('Two-dimensional', 16, 6, '.'),
                   'label'  : 'tab:pcg-2d-p6'},
    'pcg_2d_p3' : {'dim': 2, 'ncells': 64, 'degree': 3,
                   'domains': {'Colella': 'Colella', 'Kite': 'Kite'},
                   'caption': _CAPTION.format('Two-dimensional', 64, 3, '.'),
                   'label'  : 'tab:pcg-2d-p3'},
    'pcg_3d_p5' : {'dim': 3, 'ncells': 16, 'degree': 5,
                   'domains': {'Colella3D': 'C3D', 'Blade': 'Blade'},
                   'caption': _CAPTION.format('Three-dimensional', 16, 5, _C3D),
                   'label'  : 'tab:pcg-3d-p5'},
    'pcg_3d_p3' : {'dim': 3, 'ncells': 32, 'degree': 3,
                   'domains': {'Colella3D': 'C3D', 'Blade': 'Blade'},
                   'caption': _CAPTION.format('Three-dimensional', 32, 3, _C3D),
                   'label'  : 'tab:pcg-3d-p3'},
}

# Rows of the tables: preconditioner -> row label
METHODS = {'wham': 'WHAM', 'lst': 'LST', 'kron': 'Kron.', 'jacobi': 'Jacobi', 'none': 'None'}

# Number of spaces per block of the table (the blocks are stacked vertically)
SPACES_PER_BLOCK = 2

def default_table_dir():
    """The folder Tables/ next to this file."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Tables')

def format_time(t):
    """Three significant digits, e.g. 1.41, 34.2, 2.65\\!\\times\\!10^{-4} (below one second or from 1000 seconds on)."""
    mantissa, exponent = f'{t:.2e}'.split('e')
    if 0 <= int(exponent) < 3:
        return f'{t:#.3g}'.rstrip('.')
    return rf'{mantissa}\!\times\!10^{{{int(exponent)}}}'

def format_entry(r):
    """'niter / time', or '>niter / >time' if the solver did not converge; '--' if not computed."""
    if r is None or np.isnan(r['t_solve']):
        return '--'
    if r['converged']:
        return f'{r["niter"]} / ${format_time(r["t_solve"])}$'
    return f'$>{r["niter"]}$ / $>{format_time(r["t_solve"])}$'

def make_table(name, data_dir=None, table_dir=None, verbose=False):
    """
    Write the LaTeX table TABLES[name] to table_dir/<name>.tex.

    Parameters
    ----------
    name : str
        Key of TABLES.

    data_dir : str | None
        Folder containing pcg_solves_<domain>.txt. Default: data/ next to this file.

    table_dir : str | None
        Output folder. Default: Tables/ next to this file.

    verbose : bool
        Also print the table.

    Returns
    -------
    filename : str
        The written table.

    """
    if data_dir is None:
        data_dir = default_data_dir()
    if table_dir is None:
        table_dir = default_table_dir()
    table   = TABLES[name]
    dim     = table['dim']
    domains = table['domains']

    # values[(domain, space, preconditioner)] = row of the data file
    values = {}
    for domain_name in domains:
        filename = os.path.join(data_dir, f'pcg_solves_{domain_name}.txt')
        if not os.path.exists(filename):
            print(f'! Warning ! No data file for {domain_name} ({filename}).')
            continue
        for r in read_data(filename):
            if r['ncells'] == table['ncells'] and r['degree'] == table['degree']:
                values[(domain_name, r['space'], r['preconditioner'])] = r

    spaces = list(range(dim + 1))
    blocks = [spaces[i:i + SPACES_PER_BLOCK] for i in range(0, len(spaces), SPACES_PER_BLOCK)]
    n_cols = SPACES_PER_BLOCK * len(domains)

    txt  = '\\begin{table}[htbp]\n'
    txt += '\\centering\\scriptsize\n'
    txt += '\\setlength{\\tabcolsep}{2.5pt}\n' if name == 'pcg_2d_p6' else '\\setlength{\\tabcolsep}{3.5pt}\n'
    txt += '\\begin{tabular}{l' + 'r' * n_cols + '}\n'
    txt += '\\toprule\n'
    for i, block in enumerate(blocks):
        if i > 0:
            txt += '\\midrule\n'
        txt += '& ' + ' & '.join(f'\\multicolumn{{{len(domains)}}}{{c}}{{$M^{k}$}}' for k in block) + '\\\\\n'
        txt += 'Method & ' + ' & '.join(list(domains.values()) * len(block)) + '\\\\\n'
        txt += '\\midrule\n'
        for pc, method in METHODS.items():
            entries = [format_entry(values.get((domain_name, k, pc))) for k in block for domain_name in domains]
            txt += f'{method:<6} & ' + ' & '.join(entries) + '\\\\\n'
    txt += '\\bottomrule\n'
    txt += '\\end{tabular}\n'
    txt += f'\\caption{{{table["caption"]}}}\n'
    txt += f'\\label{{{table["label"]}}}\n'
    txt += '\\end{table}\n'

    os.makedirs(table_dir, exist_ok=True)
    filename = os.path.join(table_dir, f'{name}.tex')
    with open(filename, 'w') as f:
        f.write(txt)
    if verbose:
        print(txt)
    print(f'Table written to {filename}')
    return filename

# ----------------------------------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(description='Write the LaTeX tables of Section 6.3 (experiment 3).')
    parser.add_argument('--tables', nargs='+', choices=list(TABLES.keys()), default=list(TABLES.keys()),
                        help='Tables (default: all).')
    parser.add_argument('--data-dir', default=None, help='Folder of the data files (default: data/ next to this file).')
    parser.add_argument('--table-dir', default=None, help='Output folder (default: Tables/ next to this file).')
    parser.add_argument('--print', action='store_true', help='Also print the tables.')
    return parser.parse_args()

if __name__ == '__main__':
    args = _parse_args()
    for name in args.tables:
        make_table(name, data_dir=args.data_dir, table_dir=args.table_dir, verbose=args.print)
