"""
Experiment 4: plot the accumulated setup and solve times computed with get_experiment4_data.py (Figure of Section 6.4),
and print the numbers quoted in Section 6.4.

The figure shows, for every preconditioner, the setup time plus the accumulated time of the solves with the regularized
mass matrix versus the time step, and marks the time step from which on WHAM has taken less time than LST
(break-even point).

The printed summary contains, per preconditioner, the setup time, the number of completed time steps, the mean number
of CG iterations and the mean solve time, as well as the break-even point and the break-even estimate from the mean
solve times.

Examples
--------
    python plot_experiment4_data.py                     # Figures/maxwell_runtime.png and summary
    python plot_experiment4_data.py --format pdf --show
    python plot_experiment4_data.py --summary-only

"""
import  os
import  argparse
import  numpy               as np
import  matplotlib.pyplot   as plt

from    get_experiment4_data import PRECONDITIONERS, read_data, default_data_dir

LABELS      = {'wham': 'WHAM', 'lst': 'LST', 'kron': 'Kronecker', 'jacobi': 'Jacobi', 'none': 'no preconditioner'}
COLORS      = {'wham': '#eca307', 'lst': '#6803c7', 'kron': '#2008fc', 'jacobi': '#fc086e', 'none': '#10c909'}
FIGURE_SIZE = (12, 5.5)     # inches
N_FIRST     = 500           # the summary also gives the mean solve times over the first N_FIRST time steps

def default_figure_dir():
    """The folder Figures/ next to this file."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Figures')

def load(data_dir=None):
    """Data of all preconditioners with a file data_dir/maxwell_<pc>.txt (pc -> dict, see read_data)."""
    if data_dir is None:
        data_dir = default_data_dir()
    data = {}
    for pc in PRECONDITIONERS:
        filename = os.path.join(data_dir, f'maxwell_{pc}.txt')
        if os.path.exists(filename):
            data[pc] = read_data(filename)
        else:
            print(f'! Warning ! No data file for {pc} ({filename}).')
    return data

def accumulated_time(d):
    """Setup time plus accumulated solve time after 0, 1, ..., n time steps."""
    return d['t_setup'] + np.concatenate([[0.], np.cumsum(d['t_solve'])])

def break_even(data):
    """
    First time step after which WHAM has taken less setup plus solve time than LST.

    Returns
    -------
    step, time : int, float | None, None
        None if WHAM or LST data is missing or WHAM never catches up.

    """
    if 'wham' not in data or 'lst' not in data:
        return None, None
    t_wham, t_lst = accumulated_time(data['wham']), accumulated_time(data['lst'])
    n            = min(len(t_wham), len(t_lst))
    below        = np.nonzero(t_wham[:n] < t_lst[:n])[0]
    if len(below) == 0:
        return None, None
    return int(below[0]), float(t_wham[below[0]])

def print_summary(data):
    """Print the numbers quoted in Section 6.4."""
    print(f'{"":<8}{"t_setup [s]":>13}{"steps":>8}{"mean niter":>12}{"mean t_solve [s]":>18}'
          f'{f"first {N_FIRST} [s]":>16}{"setup+solves [s]":>18}{"not converged":>15}')
    for pc, d in data.items():
        n = len(d['t_solve'])
        if n == 0:
            print(f'{pc:<8}{d["t_setup"]:>13.3e}{0:>8d}')
            continue
        print(f'{pc:<8}{d["t_setup"]:>13.3e}{n:>8d}{d["niter"].mean():>12.1f}{d["t_solve"].mean():>18.3e}'
              f'{d["t_solve"][:N_FIRST].mean():>16.3e}{accumulated_time(d)[-1]:>18.1f}{np.sum(~d["converged"]):>15d}')

    step, t = break_even(data)
    if step is not None:
        print(f'\nBreak-even WHAM - LST: step {step}, setup + solves = {t:.3g} s')
        w, l = data['wham'], data['lst']
        print(f'Estimate from the mean solve times: (t_setup_wham - t_setup_lst) / (mean_lst - mean_wham) = '
              f'{(w["t_setup"] - l["t_setup"]) / (l["t_solve"].mean() - w["t_solve"].mean()):.0f} steps')

    print()
    for pc, d in data.items():
        if len(d['energy']) > 0:
            energy_0 = float(d['info']['energy_0'])
            drift    = np.max(np.abs(d['energy'] - energy_0)) / energy_0
            print(f'{pc}: maximal relative change of the discrete energy {drift:.2e}')

def plot_runtime(data, figure_dir=None, fmt='png', show=False):
    """
    Plot setup plus accumulated solve time versus time step for all preconditioners in data.

    Parameters
    ----------
    data : dict
        pc -> data, as returned by load.

    figure_dir : str | None
        Output folder. Default: Figures/ next to this file.

    fmt : str
        'png' or 'pdf'.

    show : bool
        Also show the figure on screen.

    Returns
    -------
    filename : str
        The saved figure.

    """
    assert fmt in ('png', 'pdf')
    if figure_dir is None:
        figure_dir = default_figure_dir()

    fig, ax = plt.subplots(figsize=FIGURE_SIZE, layout='constrained')
    for pc, d in data.items():
        t = accumulated_time(d)
        ax.plot(np.arange(len(t)), t, color=COLORS[pc], label=LABELS[pc], linewidth=2)

    step, t = break_even(data)
    if step is not None:
        ax.plot([step, step, 0], [0, t, t], '--', color='k', linewidth=1)
        ax.annotate(f'step {step}, {t:.3g} s', xy=(step, t), xytext=(12, 12), textcoords='offset points', fontsize=16)

    n_steps = max(int(d['info']['steps'].split()[-1]) for d in data.values())
    ax.set_xlim(0, n_steps)
    ax.set_ylim(bottom=0)
    ax.set_xlabel('time step', fontsize=20)
    ax.set_ylabel('setup + solve time [s]', fontsize=20)
    ax.tick_params(labelsize=16)
    ax.legend(fontsize=17)
    ax.grid(alpha=0.3)

    os.makedirs(figure_dir, exist_ok=True)
    filename = os.path.join(figure_dir, f'maxwell_runtime.{fmt}')
    fig.savefig(filename, dpi=200)
    print(f'Figure written to {filename}')
    if show:
        plt.show()
    plt.close(fig)
    return filename

# ----------------------------------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(description='Plot the accumulated solve times of Section 6.4 (experiment 4).')
    parser.add_argument('--data-dir', default=None, help='Folder of the data files (default: data/ next to this file).')
    parser.add_argument('--figure-dir', default=None, help='Output folder (default: Figures/ next to this file).')
    parser.add_argument('--format', default='png', choices=['png', 'pdf'], help='Figure format (default: png).')
    parser.add_argument('--show', action='store_true', help='Also show the figure.')
    parser.add_argument('--summary-only', action='store_true', help='Only print the summary.')
    return parser.parse_args()

if __name__ == '__main__':
    args = _parse_args()
    data = load(args.data_dir)
    print_summary(data)
    if not args.summary_only:
        plot_runtime(data, figure_dir=args.figure_dir, fmt=args.format, show=args.show)
