"""
Experiment 1: plot the condition numbers computed with get_experiment1_data.py (Figures of Section 6.1).

Produces, for dim = 2 and dim = 3, one figure of the unpreconditioned condition numbers kappa_2(M^k) and one of the
WHAM-preconditioned condition numbers kappa_sp(B^k M^k), each with one panel per space V_h^k, plotted versus the degree p
of V_h^0, with one color per domain and one marker per number of cells.

Examples
--------
    python plot_experiment1_data.py                       # all four figures as png in Figures/
    python plot_experiment1_data.py --dim 2 --format pdf
    python plot_experiment1_data.py --dim 3 --wham-only --show

"""
import  os
import  argparse
import  numpy               as np
import  matplotlib.pyplot   as plt
from    matplotlib.ticker   import ScalarFormatter, NullFormatter
from    matplotlib.lines    import Line2D

from    get_experiment1_data import read_data, default_data_dir

DOMAINS         = {2: ['Colella', 'Kite'], 3: ['Colella3D', 'Blade']}
DOMAIN_COLORS   = ['#eca307', '#6803c7']
NCELLS_MARKERS  = ['^', 'o', 'v', '*', '8']
FIGURE_WIDTH    = 12    # inches, the same for 2d and 3d so that the fonts have the same size in the paper
MARKER_SIZE     = 7
LEGEND          = ['cn_2d_unpre', 'cn_3d_unpre']    # figures with a legend (the paper shows each wham figure below its unpre figure)
XLABEL          = ['cn_2d_wham', 'cn_3d_wham']        # figures with the x label 'degree p'

def default_figure_dir():
    """The folder Figures/ next to this file."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Figures')

def plot_condition_numbers(dim, preconditioned, data_dir=None, figure_dir=None, fmt='png', domains=None, show=False):
    """
    Plot the condition numbers of all mass matrices of the dim-dimensional de Rham sequence.

    Parameters
    ----------
    dim : int
        2 or 3.

    preconditioned : bool
        True: kappa_sp(B^k M^k) with the WHAM preconditioner B^k. False: kappa_2(M^k) (log scale).

    data_dir : str | None
        Folder containing condition_numbers_<domain>.txt. Default: data/ next to this file.

    figure_dir : str | None
        Output folder. Default: Figures/ next to this file.

    fmt : str
        'png' or 'pdf'.

    domains : list of str | None
        Domains to plot. Default: Colella and Kite (2d), Colella3D and Blade (3d).

    show : bool
        Also show the figure on screen.

    Returns
    -------
    filename : str
        The saved figure.

    """
    assert dim in (2, 3)
    assert fmt in ('png', 'pdf')
    if data_dir is None:
        data_dir = default_data_dir()
    if figure_dir is None:
        figure_dir = default_figure_dir()
    if domains is None:
        domains = DOMAINS[dim]
    column = 'kappa_wham' if preconditioned else 'kappa_no_pc'
    name   = f'cn_{dim}d_' + ('wham' if preconditioned else 'unpre')

    plt.rcParams.update({'legend.fontsize' : 17,
                         'axes.labelsize'  : 20,
                         'axes.titlesize'  : 18,
                         'xtick.labelsize' : 16,
                         'ytick.labelsize' : 16})

    # square panels side by side at fixed positions (in inches), so that the panels of the unpre and wham figures of the same
    # dimension have the same size and position; only the height changes with the legend and the x label
    n_plots  = dim + 1
    left, gap, right = 0.85, 0.85, 0.15                                 # room for the y tick labels
    panel    = (FIGURE_WIDTH - left - right - (n_plots - 1) * gap) / n_plots
    bottom   = 0.95 if name in XLABEL else 0.45                         # x tick labels (+ x label)
    title    = 0.45
    legend_h = 0.85 if name in LEGEND else 0.
    height   = bottom + panel + title + legend_h
    fig      = plt.figure(figsize=(FIGURE_WIDTH, height))
    axs      = [fig.add_axes([(left + k * (panel + gap)) / FIGURE_WIDTH, bottom / height, panel / FIGURE_WIDTH, panel / height])
                for k in range(n_plots)]

    legend_domains = []
    all_ncells     = set()
    all_degrees    = set()
    data           = {}
    for domain_name in domains:
        filename = os.path.join(data_dir, f'condition_numbers_{domain_name}.txt')
        if not os.path.exists(filename):
            print(f'! Warning ! No data file for {domain_name} ({filename}).')
            continue
        rows = [r for r in read_data(filename) if r['dim'] == dim and not np.isnan(r[column])]
        data[domain_name] = rows
        all_ncells.update(r['ncells'] for r in rows)
        all_degrees.update(r['degree'] for r in rows)
    ncells_sorted = sorted(all_ncells)

    for d, domain_name in enumerate(domains):
        if domain_name not in data:
            continue
        color = DOMAIN_COLORS[d % len(DOMAIN_COLORS)]
        legend_domains.append(Line2D([0], [0], marker='s', color='w', markerfacecolor=color, markersize=MARKER_SIZE+2, label=domain_name))
        for k in range(n_plots):
            for i, n in enumerate(ncells_sorted):
                rows = sorted([r for r in data[domain_name] if r['space'] == k and r['ncells'] == n], key=lambda r: r['degree'])
                if len(rows) == 0:
                    continue
                axs[k].plot([r['degree'] for r in rows], [r[column] for r in rows],
                            NCELLS_MARKERS[i % len(NCELLS_MARKERS)], color=color, markersize=MARKER_SIZE)

    legend_ncells = [Line2D([0], [0], marker=NCELLS_MARKERS[i % len(NCELLS_MARKERS)], color='w', markerfacecolor='black',
                            markersize=MARKER_SIZE+2, label=f'{n} cells per direction') for i, n in enumerate(ncells_sorted)]

    degrees_sorted = sorted(all_degrees)
    for k in range(n_plots):
        ax = axs[k]
        if preconditioned:
            ax.set_title(r'$\kappa_{\mathrm{sp}}(B^{' + f'{k}' + r'}M^{' + f'{k}' + r'})$')
        else:
            ax.set_title(r'$\kappa_2(M^{' + f'{k}' + r'})$')
            ax.set_yscale('log')
        if name in XLABEL:
            ax.set_xlabel(r'degree $p$')
        ax.set_xticks(degrees_sorted)
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(bottom=1)

    # the domains and the numbers of cells in two rows directly above the panel titles
    if name in LEGEND:
        for row, handles in enumerate([legend_domains, legend_ncells]):
            y = bottom + panel + title + 0.02 + 0.4 * (1 - row)
            fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, y / height),
                       ncol=len(handles), frameon=False, handletextpad=0.2, columnspacing=1.5, borderaxespad=0)

    os.makedirs(figure_dir, exist_ok=True)
    filename = os.path.join(figure_dir, f'{name}.{fmt}')
    fig.savefig(filename, dpi=200 if fmt == 'png' else None)
    print(f'Figure written to {filename}')
    if show:
        plt.show()
    plt.close(fig)
    return filename

# ----------------------------------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(description='Plot the condition numbers of Section 6.1 (experiment 1).')
    parser.add_argument('--dim', nargs='+', type=int, choices=[2, 3], default=[2, 3], help='Dimensions (default: 2 3).')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--wham-only', action='store_true', help='Only plot the WHAM-preconditioned condition numbers.')
    group.add_argument('--unpreconditioned-only', action='store_true', help='Only plot the unpreconditioned condition numbers.')
    parser.add_argument('--format', choices=['png', 'pdf'], default='png', help='Output format (default: png).')
    parser.add_argument('--data-dir', default=None, help='Folder of the data files (default: data/ next to this file).')
    parser.add_argument('--figure-dir', default=None, help='Output folder (default: Figures/ next to this file).')
    parser.add_argument('--show', action='store_true', help='Also show the figures on screen.')
    return parser.parse_args()

if __name__ == '__main__':
    args = _parse_args()
    if args.wham_only:
        pc_options = [True]
    elif args.unpreconditioned_only:
        pc_options = [False]
    else:
        pc_options = [False, True]
    for dim in args.dim:
        for preconditioned in pc_options:
            plot_condition_numbers(dim, preconditioned, data_dir=args.data_dir, figure_dir=args.figure_dir,
                                   fmt=args.format, show=args.show)
