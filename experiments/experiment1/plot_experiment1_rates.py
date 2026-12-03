"""
Experiment 1, convergence rates: plot kappa_sp(B^k M^k) - 1 versus the number of cells for the scalar spaces, from the
data computed with get_experiment1_rates.py, and print the observed orders between successive meshes.

kappa - 1 is plotted as lambda_max / lambda_min_ub - 1, a lower bound; since lambda_min >= 1, kappa - 1 lies between
this value and lambda_max - 1 (see get_experiment1_rates.py). One figure per dimension, with one row per selected scalar space (default: V_h^0 only),
one color per degree and one line style per domain. Left: kappa - 1 versus the number of cells, with reference slopes
h^1 and h^2. Right: the observed order between successive meshes, plotted at the finer mesh.

Examples
--------
    python plot_experiment1_rates.py                    # Figures/rates_2d_M0.png (and rates_3d_M0.png if 3d data exists)
    python plot_experiment1_rates.py --dim 2 --spaces 0 d --show

"""
import  os
import  argparse
import  numpy               as np
import  matplotlib.pyplot   as plt
from    matplotlib.ticker   import ScalarFormatter, NullFormatter

from    get_experiment1_rates import RATE_SETTINGS, read_rates, default_rates_dir, observed_orders

DEGREE_COLORS   = ['#eca307', '#6803c7', '#10c909', '#fc086e', '#2008fc']
DOMAIN_STYLES   = ['-o', '--s']
# Series with kappa - 1 below ROUND_OFF are skipped. This happens for V_h^d with p = 1 (piecewise constants): with one
# quadrature point per cell, the cell values of G and G^{-1} cancel and B M is the identity up to round-off.
ROUND_OFF       = 1e-12

def default_figure_dir():
    """The folder Figures/ next to this file."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Figures')

def load(dim, data_dir=None):
    """Rows of all domains of dimension dim with a data file (domain -> list of rows)."""
    if data_dir is None:
        data_dir = default_rates_dir()
    data = {}
    for domain_name, settings in RATE_SETTINGS.items():
        filename = os.path.join(data_dir, f'kappa_{domain_name}.txt')
        if settings['dim'] == dim and os.path.exists(filename):
            data[domain_name] = read_rates(filename)
    return data

def series(rows, space, degree):
    """ncells, lambda_max / lambda_min_ub - 1 (lower bound for kappa - 1) and lambda_min_ub - 1 of one space and degree,
    sorted by ncells."""
    rows = sorted([r for r in rows if r['space'] == space and r['degree'] == degree], key=lambda r: r['ncells'])
    return (np.array([r['ncells'] for r in rows]), np.array([r['lambda_max'] / r['lambda_min_ub'] - 1 for r in rows]),
            np.array([r['lambda_min_ub'] - 1 for r in rows]))

def space_indices(spaces, dim):
    """Space indices from the command line values '0' and 'd'."""
    return [0 if s == '0' else dim for s in spaces]

def print_orders(dim, data, spaces=('0',)):
    """Print kappa - 1 (lower bound lambda_max / lambda_min_ub - 1) and the observed orders for all domains, selected spaces and degrees."""
    for domain_name, rows in data.items():
        for k in space_indices(spaces, dim):
            for p in sorted({r['degree'] for r in rows if r['space'] == k}):
                n, err, err_min = series(rows, k, p)
                if np.max(err) < ROUND_OFF:
                    print(f'{domain_name:>10} M{k} p={p}:  kappa - 1 at round-off level (skipped)')
                    continue
                orders = observed_orders(n, err)
                print(f'{domain_name:>10} M{k} p={p}:  ncells ' + ' '.join(f'{m:>9d}' for m in n))
                print(f'{"":>17}kappa-1 ' + ' '.join(f'{e:>9.2e}' for e in err))
                print(f'{"":>17}order   ' + ' '.join(f'{"":>9}' if i == 0 else f'{orders[i-1]:>9.2f}' for i in range(len(n))))
                ratio = np.max(np.abs(err_min) / err) if len(err) > 0 else 0.
                if ratio > 1e-2:
                    print(f'{"":>17}! lambda_min_ub - 1 is up to {100*ratio:.1f}% of kappa - 1')

def plot_rates(dim, data, spaces=('0',), figure_dir=None, fmt='png', show=False):
    """
    Plot kappa - 1 (lower bound lambda_max / lambda_min_ub - 1) and the observed orders versus the number of cells for the selected scalar spaces.

    Parameters
    ----------
    dim : int
        2 or 3.

    data : dict
        domain -> list of rows, as returned by load.

    spaces : sequence of str
        '0' for V_h^0 and/or 'd' for V_h^d. One row of panels per space.

    Returns
    -------
    filename : str
        The saved figure.

    """
    assert fmt in ('png', 'pdf')
    if figure_dir is None:
        figure_dir = default_figure_dir()
    space_list = space_indices(spaces, dim)

    fig, axes = plt.subplots(len(space_list), 2, figsize=(12, 5.5*len(space_list)), layout='constrained', squeeze=False)
    for (ax, ax_q), k in zip(axes, space_list):
        n_all = []
        for i_dom, (domain_name, rows) in enumerate(data.items()):
            for p in sorted({r['degree'] for r in rows if r['space'] == k}):
                n, err, _ = series(rows, k, p)
                if np.max(err) < ROUND_OFF:
                    continue
                n_all.extend(n)
                style = dict(color=DEGREE_COLORS[(p-1) % len(DEGREE_COLORS)], markersize=6, label=f'{domain_name}, $p={p}$')
                ax.loglog(n, err, DOMAIN_STYLES[i_dom % len(DOMAIN_STYLES)], **style)
                ax_q.semilogx(n[1:], observed_orders(n, err), DOMAIN_STYLES[i_dom % len(DOMAIN_STYLES)], **style)
        if len(n_all) > 0:
            n_ref = np.array([min(n_all), max(n_all)], dtype=float)
            y0    = ax.get_ylim()[1] / 3
            for q, ls in ((1, ':'), (2, '-.')):
                ax.loglog(n_ref, y0 * (n_ref[0] / n_ref)**q, ls, color='k', label=f'$h^{q}$')
                ax_q.axhline(q, linestyle=ls, color='k')
            for a, ticks in ((ax, sorted(set(n_all))), (ax_q, sorted(set(n_all))[1:])):
                a.set_xticks(ticks)
                a.xaxis.set_major_formatter(ScalarFormatter())
                a.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(rf'$\kappa_{{sp}}(B^{k}M^{k}) - 1$', fontsize=18)
        ax_q.set_title('observed order', fontsize=18)
        ax_q.set_ylim(0.8, 2.2)
        for a in (ax, ax_q):
            a.set_xlabel('cells per direction', fontsize=18)
            a.tick_params(labelsize=14)
            a.grid(alpha=0.3, which='both')
    axes[0][0].legend(fontsize=11, ncol=2)

    os.makedirs(figure_dir, exist_ok=True)
    suffix   = ''.join(f'_M{k}' for k in space_list)
    filename = os.path.join(figure_dir, f'rates_{dim}d{suffix}.{fmt}')
    fig.savefig(filename, dpi=200)
    print(f'Figure written to {filename}')
    if show:
        plt.show()
    plt.close(fig)
    return filename

# ----------------------------------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(description='Plot the convergence of kappa_sp(B^k M^k) - 1 for the scalar spaces '
                                                 '(experiment 1).')
    parser.add_argument('--dim', nargs='+', type=int, choices=[2, 3], default=[2, 3], help='Dimensions (default: 2 3).')
    parser.add_argument('--spaces', nargs='+', choices=['0', 'd'], default=['0'],
                        help='Scalar spaces: 0 for V_h^0, d for V_h^d (default: 0).')
    parser.add_argument('--data-dir', default=None, help='Folder of the data files (default: data_rates/ next to this file).')
    parser.add_argument('--figure-dir', default=None, help='Output folder (default: Figures/ next to this file).')
    parser.add_argument('--format', default='png', choices=['png', 'pdf'], help='Figure format (default: png).')
    parser.add_argument('--show', action='store_true', help='Also show the figures.')
    return parser.parse_args()

if __name__ == '__main__':
    args = _parse_args()
    for dim in args.dim:
        data = load(dim, args.data_dir)
        if len(data) == 0:
            continue
        print_orders(dim, data, spaces=args.spaces)
        plot_rates(dim, data, spaces=args.spaces, figure_dir=args.figure_dir, fmt=args.format, show=args.show)
