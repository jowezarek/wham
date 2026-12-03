"""
Experiment 2: write the LaTeX tables of Section 6.2 from the data computed with get_experiment2_data.py.

Produces one table per discretization: 2d with 16 cells and p = 6, 2d with 64 cells and p = 3, and 3d with 8 cells and
p = 4. Each table lists the condition numbers kappa_sp(B M^k) for the WHAM, LST, Kronecker and Jacobi preconditioners,
with one column per space V_h^k and domain. Condition numbers are rounded to three significant digits; values of at
least 1000 are written as a \\times 10^b.

Examples
--------
    python make_experiment2_tables.py                       # all three tables in Tables/
    python make_experiment2_tables.py --tables cns_comp_3d --print

"""
import  os
import  argparse
import  numpy   as np

from    get_experiment2_data import read_data, default_data_dir

# One entry per table of Section 6.2. 'domains' maps the domain names to the column labels used in the table.
TABLES = {
    'cns_comp_2d_p6' : {'dim': 2, 'ncells': 16, 'degree': 6,
                        'domains': {'Colella': 'Colella', 'Kite': 'Kite'},
                        'caption': r'Two-dimensional condition numbers $\kappasp(BM^k)$ for each preconditioner $B$, $16$ cells per direction and degree $p=6$.',
                        'placement': 'tbp',
                        'label'  : 'tab:cns-comp-2d-p6'},
    'cns_comp_2d_p3' : {'dim': 2, 'ncells': 64, 'degree': 3,
                        'domains': {'Colella': 'Colella', 'Kite': 'Kite'},
                        'caption': r'Two-dimensional condition numbers $\kappasp(BM^k)$ for each preconditioner $B$, $64$ cells per direction and degree $p=3$.',
                        'placement': 'tbp',
                        'label'  : 'tab:cns-comp-2d-p3'},
    'cns_comp_3d'    : {'dim': 3, 'ncells': 8, 'degree': 4,
                        'domains': {'Colella3D': 'C3D', 'Blade': 'Blade'},
                        'caption': r'Three-dimensional condition numbers $\kappasp(BM^k)$ for each preconditioner $B$, $8$ cells per '
                                   r"direction and degree $p=4$. ``C3D'' denotes the extruded Colella domain.",
                        'placement': 'htbp',
                        'label'  : 'tab:cns-comp-3d'},
}

# Rows of the tables: data column -> row label
METHODS = {'kappa_wham': 'WHAM', 'kappa_lst': 'LST', 'kappa_kron': 'Kron.', 'kappa_jacobi': 'Jacobi'}

def default_table_dir():
    """The folder Tables/ next to this file."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Tables')

def format_cn(x):
    """Three significant digits, e.g. 1.00, 58.0, 386, $1.57\\times10^{5}$; '--' if not computed."""
    if np.isnan(x):
        return '--'
    s = f'{x:#.3g}'
    if 'e' in s:
        mantissa, exponent = s.split('e')
        return rf'${mantissa}\times10^{{{int(exponent)}}}$'
    return s.rstrip('.')

def make_table(name, data_dir=None, table_dir=None, verbose=False):
    """
    Write the LaTeX table TABLES[name] to table_dir/<name>.tex.

    Parameters
    ----------
    name : str
        Key of TABLES.

    data_dir : str | None
        Folder containing condition_numbers_<domain>.txt. Default: data/ next to this file.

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

    # values[(domain, space)] = row of the data file
    values = {}
    for domain_name in domains:
        filename = os.path.join(data_dir, f'condition_numbers_{domain_name}.txt')
        if not os.path.exists(filename):
            print(f'! Warning ! No data file for {domain_name} ({filename}).')
            continue
        for r in read_data(filename):
            if r['ncells'] == table['ncells'] and r['degree'] == table['degree']:
                values[(domain_name, r['space'])] = r

    # Split the 3D table into two blocks to fit the journal text width.
    spaces_per_block = 2 if dim == 3 else dim + 1
    blocks = [range(start, min(start + spaces_per_block, dim + 1))
              for start in range(0, dim + 1, spaces_per_block)]
    n_cols = spaces_per_block * len(domains)
    txt  = f'\\begin{{table}}[{table["placement"]}]\n'
    txt += '\\centering\\footnotesize\n' if dim == 3 else '\\centering\\scriptsize\n'
    txt += '\\setlength{\\tabcolsep}{4pt}\n'
    txt += '\\begin{tabular}{l' + 'r' * n_cols + '}\n'
    txt += '\\toprule\n'
    for block_index, block in enumerate(blocks):
        if block_index:
            txt += '\\midrule\n'
        txt += '& ' + ' & '.join(f'\\multicolumn{{{len(domains)}}}{{c}}{{$M^{k}$}}' for k in block) + '\\\\\n'
        txt += 'Method & ' + ' & '.join(list(domains.values()) * len(block)) + '\\\\\n'
        txt += '\\midrule\n'
        for col, method in METHODS.items():
            entries = []
            for k in block:
                for domain_name in domains:
                    r = values.get((domain_name, k))
                    entries.append(format_cn(r[col] if r is not None else float('nan')))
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
    parser = argparse.ArgumentParser(description='Write the LaTeX tables of Section 6.2 (experiment 2).')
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
