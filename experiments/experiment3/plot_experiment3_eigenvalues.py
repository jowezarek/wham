"""
Experiment 3, eigenvalue distribution: plot the sorted eigenvalues of B^k M^k for the WHAM and the LST preconditioner,
computed with get_experiment3_eigenvalues.py, and print the numbers quoted in Section 6.3.

The figure has one panel per domain and space, showing lambda_n / lambda_min versus n / N (N = number of eigenvalues)
on a logarithmic axis, so that both curves start at one and end at the condition number (PCG is invariant under
scaling of the preconditioner). By default it shows M^1 on the Colella and the Kite domain, as in the paper.

The printed summary gives, per domain, space and preconditioner:

    kappa       the condition number lambda_max / lambda_min
    lowest 10%  the share of the eigenvalues in the lowest 10 % of [lambda_min, lambda_max] (WHAM only, since for LST
                it depends on isolated extreme eigenvalues)
    within 1%   the share of the eigenvalues within 1 % of lambda_min, i.e. <= 1.01 lambda_min (WHAM only, as above)
    spread 90%  lambda_95% / lambda_5%, the spread of the central 90 % of the eigenvalues
    bound       the number of iterations after which ||r_k||_2 < tol is guaranteed by ||r_k||_2 <= 2 rho^k C,
                rho = (sqrt(kappa)-1)/(sqrt(kappa)+1), C = lambda_max(M)^{1/2} ||x||_M
    niter       the actual number of PCG iterations (from data/pcg_solves_<domain>.txt, if available)
    > 1.01, > 2 the share of ||x||_M^2 (initial error) on eigenvalues above 1.01 and 2 times lambda_min
    err 90%     the ratio of the 95 % and 5 % quantiles of the eigenvalues weighted by the shares of ||x||_M^2, i.e. the
                spread of the eigenvalues that carry the central 90 % of the initial error (minus one, since for WHAM it
                is very close to one)

Examples
--------
    python plot_experiment3_eigenvalues.py                      # Figures/eigenvalues_M1_n16_p6.png and summary
    python plot_experiment3_eigenvalues.py --spaces 0 1 2 --domains Kite
    python plot_experiment3_eigenvalues.py --summary-only --spaces 0 1 2

"""
import  os
import  argparse
import  numpy               as np
import  matplotlib.pyplot   as plt

from    get_experiment3_eigenvalues import DOMAINS, PRECONDITIONERS, read_eigenvalues, default_eigenvalues_dir, \
                                           eigenvalue_filename
from    get_experiment3_data        import TOL, read_data, default_data_dir

LABELS  = {'wham': 'WHAM', 'lst': 'LST'}
COLORS  = {'wham': '#eca307', 'lst': '#6803c7'}

def default_figure_dir():
    """The folder Figures/ next to this file."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Figures')

def find_files(domains, spaces, ncells, degree, data_dir=None):
    """(domain, space) -> filename of all existing data files."""
    if data_dir is None:
        data_dir = default_eigenvalues_dir()
    files = {}
    for domain_name in domains:
        for k in spaces:
            filename = eigenvalue_filename(data_dir, domain_name, ncells, degree, k)
            if os.path.exists(filename):
                files[(domain_name, k)] = filename
            elif k <= DOMAINS[domain_name]:
                print(f'! Warning ! No data file {filename}.')
    return files

def iteration_bound(kappa, C, tol=TOL):
    """Smallest k with 2 rho^k C <= tol, rho = (sqrt(kappa)-1)/(sqrt(kappa)+1)."""
    rho = (np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1)
    return int(np.ceil(np.log(2*C/tol) / np.log(1/rho)))

def weighted_quantile(eigenvalues, weights, q):
    """The q-quantile of the sorted eigenvalues, each weighted by its weight."""
    cumulative = np.cumsum(weights)
    return eigenvalues[np.searchsorted(cumulative, q * cumulative[-1])]

def print_summary(files, ncells, degree, pcg_data_dir=None):
    """Print the statistics described in the module docstring."""
    if pcg_data_dir is None:
        pcg_data_dir = default_data_dir()
    print(f'{ncells} cells, degree {degree}, tol = {TOL:g}')
    print(f'{"":<16}{"kappa":>9}{"lowest 10%":>12}{"within 1%":>11}{"spread 90%":>12}{"bound":>7}{"niter":>7}'
          f'{"> 1.01":>10}{"> 2":>10}{"err 90% - 1":>13}')
    for (domain_name, k), filename in files.items():
        data = read_eigenvalues(filename)
        pcg  = os.path.join(pcg_data_dir, f'pcg_solves_{domain_name}.txt')
        runs = {}
        if os.path.exists(pcg):
            runs = {r['preconditioner']: r for r in read_data(pcg)
                    if r['space'] == k and r['ncells'] == ncells and r['degree'] == degree}
        print(f'{domain_name} M{k} (C = {data["C"]:.3g}, N = {len(data["lambda_wham"])})')
        for pc in PRECONDITIONERS:
            ev, share = data[f'lambda_{pc}'], data[f'share_{pc}']
            kappa     = ev[-1] / ev[0]
            lowest    = f'{100*np.mean((ev - ev[0]) / (ev[-1] - ev[0]) <= 0.1):.1f} %' if pc == 'wham' else '-'
            within    = f'{100*np.mean(ev <= 1.01*ev[0]):.1f} %' if pc == 'wham' else '-'
            spread    = np.quantile(ev, 0.95) / np.quantile(ev, 0.05)
            err_90    = weighted_quantile(ev, share, 0.95) / weighted_quantile(ev, share, 0.05)
            niter     = runs[pc]['niter'] if pc in runs else '-'
            print(f'    {LABELS[pc]:<12}{kappa:>9.4g}{lowest:>12}{within:>11}{spread:>12.3g}'
                  f'{iteration_bound(kappa, data["C"]):>7}{niter:>7}{share[ev > 1.01*ev[0]].sum():>10.1e}'
                  f'{share[ev > 2*ev[0]].sum():>10.1e}{err_90 - 1:>13.2e}')

def plot_eigenvalues(files, ncells, degree, figure_dir=None, fmt='png', show=False):
    """
    Plot lambda_n / lambda_min versus n / N, one panel per (domain, space).

    Returns
    -------
    filename : str
        The saved figure.

    """
    assert fmt in ('png', 'pdf')
    if figure_dir is None:
        figure_dir = default_figure_dir()

    fig, axes = plt.subplots(1, len(files), figsize=(6*len(files), 4.5), layout='constrained', squeeze=False)
    for ax, ((domain_name, k), filename) in zip(axes[0], files.items()):
        data = read_eigenvalues(filename)
        for pc in PRECONDITIONERS:
            ev = data[f'lambda_{pc}']
            ax.semilogy(np.arange(1, len(ev)+1) / len(ev), ev / ev[0], '.', markersize=4, color=COLORS[pc],
                        label=LABELS[pc])
        ax.set_title(rf'{domain_name}, $\lambda_n(B^{k}M^{k})/\lambda_{{\min}}$', fontsize=18)
        ax.set_xlabel(r'$n/N$', fontsize=18)
        ax.tick_params(labelsize=14)
        ax.grid(alpha=0.3, which='both')
    axes[0][0].legend(fontsize=16, markerscale=4)

    os.makedirs(figure_dir, exist_ok=True)
    spaces   = ''.join(sorted({str(k) for _, k in files}))
    filename = os.path.join(figure_dir, f'eigenvalues_M{spaces}_n{ncells}_p{degree}.{fmt}')
    fig.savefig(filename, dpi=200)
    print(f'Figure written to {filename}')
    if show:
        plt.show()
    plt.close(fig)
    return filename

# ----------------------------------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(description='Plot the eigenvalue distributions of the WHAM- and LST-preconditioned '
                                                 'mass matrices and print the numbers of Section 6.3 (experiment 3).')
    parser.add_argument('--domains', nargs='+', choices=list(DOMAINS.keys()), default=['Colella', 'Kite'],
                        help='Domains (default: Colella Kite).')
    parser.add_argument('--spaces', nargs='+', type=int, default=[1], help='Indices k of the spaces (default: 1).')
    parser.add_argument('--ncells', type=int, default=16, help='Number of cells per direction (default: 16).')
    parser.add_argument('--degree', type=int, default=6, help='Degree p of V_h^0 (default: 6).')
    parser.add_argument('--data-dir', default=None,
                        help='Folder of the eigenvalue data (default: data_eigenvalues/ next to this file).')
    parser.add_argument('--figure-dir', default=None, help='Output folder (default: Figures/ next to this file).')
    parser.add_argument('--format', default='png', choices=['png', 'pdf'], help='Figure format (default: png).')
    parser.add_argument('--summary-only', action='store_true', help='Only print the summary.')
    parser.add_argument('--show', action='store_true', help='Also show the figure.')
    return parser.parse_args()

if __name__ == '__main__':
    args  = _parse_args()
    files = find_files(args.domains, args.spaces, args.ncells, args.degree, args.data_dir)
    print_summary(files, args.ncells, args.degree)
    if not args.summary_only and len(files) > 0:
        plot_eigenvalues(files, args.ncells, args.degree, figure_dir=args.figure_dir, fmt=args.format, show=args.show)
