"""
Experiment 4: anisotropic Maxwell problem with repeated solves with the regularized H(curl) mass matrix (Section 6.4).

Solves the two-dimensional transverse-electric Maxwell system

    d/dt D = curl H,    d/dt B = -curl E,    D = eps E,    B = H

on the curvilinear domain F_CQ((0,1)^2) (WigglyHalfAnnulus in implementation/domains.py, radii R0 and R1) with
homogeneous tangential electric boundary conditions. The permittivity tensor is

    eps = EPS_1 a_1 a_1^T + EPS_2 a_2 a_2^T,

with a_1 the normalized vector parallel to d/dx_2 F_CQ (along the curved channel) and a_2 orthogonal to it. The initial
condition is a Gaussian-modulated wave packet. Space discretization: spline de Rham sequence V_h^0 -> V_h^1 -> V_h^2
with E_h in V_{h,0}^1 and B_h in V_h^2. Time discretization: leapfrog,

    b^{n+1/2} = b^n - dt/2 C e^n
    M_0 e^{n+1} = P_0 (M e^n + dt C^T M^2 b^{n+1/2})
    b^{n+1} = b^{n+1/2} - dt/2 C e^{n+1}

with M the eps-weighted mass matrix of V_h^1, M_0 = P_0 M P_0 + (I - P_0) the regularized mass matrix, P_0 the
projector onto the coefficients of V_{h,0}^1 and C the discrete curl. Each time step contains one PCG solve with M_0
(zero initial guess, absolute tolerance TOL on the Euclidean norm of the residual), with one of the preconditioners

    wham     weight-adjusted mass preconditioner of the constrained space (Section 5.2)
    lst     Loli, Sangalli, Tani, built from the interior blocks
    kron    Kronecker, inverse of the interior block of the reference mass matrix
    jacobi  inverse of the diagonal of M
    none    no preconditioner

The simulation with a preconditioner is stopped once the wall-clock time of its time loop exceeds TIME_LIMIT seconds.

Stored per preconditioner: the setup time of the preconditioner (includes PSYDAC's symbolic preprocessing and, on a
first run, just-in-time compilation of assembly kernels) and, per time step, the number of CG iterations, whether the
solver converged, the solve time and the discrete energy. Only the solves are timed: the other two substeps, the
right-hand side and the energy are independent of the preconditioner.

Results are written to one text file per preconditioner, data/maxwell_<pc>.txt, which is overwritten. Use
new_file=True (--new-file) to write to a new, time-stamped file instead, or data_dir (--data-dir) to write to a
different folder.

Optionally, E and B are saved at given times (snapshots, --snapshots) during the simulation with the first
preconditioner and exported to .vtu files (fields/visu*.vtu), e.g. for ParaView.

Calling the script without arguments computes all data of Section 6.4 (about 45 minutes).

Examples
--------
    python get_experiment4_data.py
    python get_experiment4_data.py --preconditioners wham lst --snapshots 0 2 4 6 8 10
    python get_experiment4_data.py --ncells 8 32 --degree 2 2 --T 0.01 --data-dir data_test

    from get_experiment4_data import get_experiment4_data
    get_experiment4_data(preconditioners=['wham'], T=0.01)

"""
import  os
import  time
import  argparse
import  datetime
import  numpy   as np

# PSYDAC, SymPDE and implementation are imported inside get_experiment4_data, so that read_data (used for the plots)
# only requires numpy.

__all__ = ('PRECONDITIONERS', 'NCELLS', 'DEGREE', 'R0', 'R1', 'EPS_1', 'EPS_2', 'T_END', 'DT', 'TOL', 'MAXITER',
           'TIME_LIMIT', 'get_experiment4_data', 'read_data', 'default_data_dir')

PRECONDITIONERS = ('wham', 'lst', 'kron', 'jacobi', 'none')

# Parameters of Section 6.4 of the paper
NCELLS      = (32, 256)     # cells in the logical directions x_1 (radial) and x_2 (angular)
DEGREE      = (4, 4)        # degree of V_h^0 in both logical directions
R0, R1      = 2, 4          # radii of the domain
EPS_1       = 100           # permittivity along the channel ...
EPS_2       = 0.5           # ... and orthogonal to it
T_END       = 10            # final time
DT          = 5e-4          # time step (T_END / DT = 20000 steps)
TOL         = 1e-10         # absolute tolerance on the Euclidean norm of the residual
MAXITER     = 10000         # maximum number of CG iterations
TIME_LIMIT  = 600           # seconds, the simulation with a preconditioner is stopped afterwards

# Wave packet of the initial condition: width, norm of the central wave vector, and the direction in which the packet is
# excited (before applying eps^{-1}(x_c)). The center x_c = (0, (R0+R1)/2 + R0/2) lies in the middle of the channel.
SIGMA       = 0.4
K_NORM      = 7.5 * np.pi
DIRECTION   = (1, 0)

COLUMNS     = ('step', 'time', 'niter', 'converged', 't_solve', 'energy')

def default_data_dir():
    """The folder data/ next to this file."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

def default_fields_dir():
    """The folder fields/ next to this file."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fields')

# ----------------------------------------------------------------------------------------------------
# Initial condition
# ----------------------------------------------------------------------------------------------------

def get_initial_condition(x, y, inverse_tensor, R0=R0, R1=R1):
    """
    Wave packet D^0 = curl psi, E^0 = eps^{-1} D^0, B^0 = -omega_0 g cos(phi), with psi = g sin(phi),
    g = exp(-|x - x_c|^2 / (2 SIGMA^2)) and phi = k_0 . (x - x_c). k_0 is parallel to eps^{-1}(x_c) DIRECTION with
    |k_0| = K_NORM, and omega_0^2 = (k_0^perp)^T eps^{-1}(x_c) k_0^perp.

    Parameters
    ----------
    x, y : sympy.Symbol
        Physical coordinates.

    inverse_tensor : sympy.Matrix
        eps^{-1} as a function of x and y.

    R0, R1 : float
        Radii of the domain.

    Returns
    -------
    E0, B0 : sympy.Matrix, sympy.Expr

    """
    from sympy import Matrix, sqrt, exp, sin, cos

    x_c, y_c = 0, (R1 + R0)/2 + R0/2
    xy_c     = Matrix([x - x_c, y - y_c])
    g        = exp(-(xy_c[0]**2 + xy_c[1]**2) / (2*SIGMA**2))

    # clockwise rotation, curl psi = perp(grad psi)
    def perp(v):
        return Matrix([v[1], -v[0]])

    inverse_tensor_c = inverse_tensor.subs([(x, x_c), (y, y_c)])
    k                = inverse_tensor_c @ Matrix(DIRECTION)
    k                = float(K_NORM) / sqrt(k.dot(k)) * k

    phi      = k.dot(xy_c)
    grad_psi = g * ((-1/SIGMA**2) * sin(phi) * xy_c + cos(phi) * k)
    E0       = inverse_tensor @ perp(grad_psi)

    omega_0  = sqrt(perp(k).dot(inverse_tensor_c @ perp(k)))
    B0       = -omega_0 * g * cos(phi)

    return E0, B0

# ----------------------------------------------------------------------------------------------------
# Reading and writing data files
# ----------------------------------------------------------------------------------------------------

def read_data(filename):
    """
    Read an experiment 4 data file.

    Returns
    -------
    data : dict
        'info': dict of the '# key: value' header lines (strings), 't_setup': float, and one numpy array per column of
        COLUMNS (one entry per completed time step).

    """
    info = {}
    rows = []
    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('#'):
                if ': ' in line:
                    key, value = line[1:].split(': ', 1)
                    info[key.strip()] = value.strip()
                continue
            if line == '':
                continue
            entries = line.split()
            assert len(entries) == len(COLUMNS), f'Unexpected line in {filename}: {line}'
            rows.append(entries)
    data = {'info': info, 't_setup': float(info['t_setup'])}
    rows = list(zip(*rows)) if len(rows) > 0 else [[] for _ in COLUMNS]
    data['step']      = np.array(rows[0], dtype=int)
    data['time']      = np.array(rows[1], dtype=float)
    data['niter']     = np.array(rows[2], dtype=int)
    data['converged'] = np.array([c == 'True' for c in rows[3]], dtype=bool)
    data['t_solve']   = np.array(rows[4], dtype=float)
    data['energy']    = np.array(rows[5], dtype=float)
    return data

def _write_data(filename, data, header_info):
    txt  = '# Experiment 4: anisotropic Maxwell problem, one PCG solve with the regularized mass matrix M_0 per time\n'
    txt += '# step. step = time step n, time = n dt, niter = number of CG iterations, converged = residual below tol\n'
    txt += '# within the maximum number of iterations, t_solve = solve time in seconds, energy = discrete energy after\n'
    txt += '# the time step. t_setup = setup time of the preconditioner in seconds, energy_0 = energy of the initial\n'
    txt += '# condition.\n'
    for key, value in header_info.items():
        txt += f'# {key}: {value}\n'
    txt += '#\n'
    widths = (6, 8, 6, 9, 24, 24)
    txt += '# ' + '  '.join(f'{c:>{w}}' for c, w in zip(COLUMNS, widths))[2:] + '\n'
    for n, t, niter, conv, t_solve, energy in zip(data['step'], data['time'], data['niter'], data['converged'],
                                                   data['t_solve'], data['energy']):
        txt += f'{n:>6d}  {t:>8.4f}  {niter:>6d}  {str(conv):>9}  {t_solve:>24.16e}  {energy:>24.16e}\n'
    with open(filename, 'w') as f:
        f.write(txt)

# ----------------------------------------------------------------------------------------------------
# Main function
# ----------------------------------------------------------------------------------------------------

def get_experiment4_data(preconditioners=None, ncells=NCELLS, degree=DEGREE, T=T_END, dt=DT, tol=TOL,
                         maxiter=MAXITER, time_limit=TIME_LIMIT, snapshots=None, data_dir=None, fields_dir=None,
                         new_file=False, verbose=True, print_every=1000):
    """
    Run the anisotropic Maxwell simulation of Section 6.4 once per preconditioner.

    Parameters
    ----------
    preconditioners : list of str | None
        Subset of PRECONDITIONERS ('none' = no preconditioner). Default: all.

    ncells, degree : sequence of int
        Cells and degree of V_h^0 in the two logical directions. Default: NCELLS = (32, 256), DEGREE = (4, 4).

    T, dt : float
        Final time and time step. Default: T_END = 10 and DT = 5e-4, i.e., 20000 time steps.

    tol : float
        Absolute tolerance on the Euclidean norm of the residual. Default: TOL = 1e-10.

    maxiter : int
        Maximum number of CG iterations. Default: MAXITER = 10000.

    time_limit : float
        The simulation with a preconditioner is stopped once its time loop has run for time_limit seconds.
        Default: TIME_LIMIT = 600.

    snapshots : list of float | None
        Times at which E and B are saved during the simulation with the first preconditioner (rounded to the nearest
        time step), and exported to fields_dir/visu*.vtu at the end. Default: None (nothing is saved).

    data_dir : str | None
        Folder of the data files. Default: data/ next to this file.

    fields_dir : str | None
        Folder of the snapshots. Default: fields/ next to this file.

    new_file : bool
        If False (default), results are written to data_dir/maxwell_<pc>.txt (overwritten).
        If True, results are written to a new file data_dir/maxwell_<pc>_<timestamp>.txt.

    verbose : bool
        Print progress and results.

    print_every : int
        Print progress every print_every time steps (if verbose).

    Returns
    -------
    filenames : dict
        Preconditioner -> data file that was written.

    """
    from sympy                              import lambdify
    from sympde.topology                    import Square, Derham, elements_of
    from sympde.expr                        import BilinearForm, integral
    from psydac.api.settings                import PSYDAC_BACKEND_GPYCCEL
    from psydac.api.discretization          import discretize
    from psydac.api.postprocessing          import OutputManager, PostProcessManager
    from psydac.fem.basic                   import FemField
    from psydac.linalg.basic                import IdentityOperator
    from psydac.linalg.solvers              import inverse
    from implementation.wham_preconditioner        import construct_wham_preconditioner
    from implementation.kronecker_preconditioner  import construct_Kronecker_preconditioners
    from implementation.domains                   import get_mapping
    from implementation.sympde_settings           import skip_sympde_linearity_check
    from implementation.tensors                   import get_wiggly_radial_angular_tensor_2d

    skip_sympde_linearity_check()   # see implementation/sympde_settings.py

    if preconditioners is None:
        preconditioners = list(PRECONDITIONERS)
    for pc in preconditioners:
        assert pc in PRECONDITIONERS, f'{pc = } not in {PRECONDITIONERS}.'
    assert len(preconditioners) > 0, 'Nothing to compute: no preconditioner selected.'

    if data_dir is None:
        data_dir = default_data_dir()
    os.makedirs(data_dir, exist_ok=True)
    if fields_dir is None:
        fields_dir = default_fields_dir()

    backend   = PSYDAC_BACKEND_GPYCCEL
    timestamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    n_steps   = int(np.ceil(T/dt))
    filenames = {}

    # ----- symbolic problem -----

    logical_domain = Square('S', bounds1=(0, 1), bounds2=(0, 1))
    domain         = get_mapping('WigglyHalfAnnulus', R0=R0, R1=R1)(logical_domain)
    derham         = Derham(domain, sequence=['h1', 'hcurl', 'l2'])
    x, y           = domain.coordinates

    # a_1 (eps_theta) is the direction along the channel, a_2 (eps_r) the one orthogonal to it
    tensor, inverse_tensor = get_wiggly_radial_angular_tensor_2d(x, y, R0, eps_r=EPS_2, eps_theta=EPS_1)

    _, V1, V2 = derham.spaces
    u1, v1    = elements_of(V1, names='u1, v1')
    u2, v2    = elements_of(V2, names='u2, v2')
    eps_u1_v1 = sum(tensor[i, j] * u1[j] * v1[i] for i in range(2) for j in range(2))
    m1        = BilinearForm((u1, v1), integral(domain, eps_u1_v1))
    m2        = BilinearForm((u2, v2), integral(domain, u2*v2))

    # ----- discretization -----

    if verbose:
        print(f'ncells = {list(ncells)}, degree = {list(degree)}, {n_steps} time steps with dt = {dt:g}')

    domain_h = discretize(domain, ncells=list(ncells), periodic=[False, False])
    derham_h = discretize(derham, domain_h, degree=list(degree))
    _, V1h, V2h = derham_h.spaces

    _, C          = derham_h.derivatives(kind='linop')
    _, P0, _      = derham_h.dirichlet_projectors(kind='linop')    # P_0 of V_h^1
    _, Pi1, Pi2   = derham_h.projectors()
    I1            = IdentityOperator(V1h.coeff_space)

    M1   = discretize(m1, domain_h, (V1h, V1h), backend=backend).assemble()
    M2   = discretize(m2, domain_h, (V2h, V2h), backend=backend).assemble()
    M1_0 = P0 @ M1 @ P0 + (I1 - P0)

    # ----- initial condition: commuting projections, then the boundary condition -----

    E0, B0  = get_initial_condition(x, y, inverse_tensor)
    E0_call = (lambdify((x, y), E0[0]), lambdify((x, y), E0[1]))
    B0_call = lambdify((x, y), B0)
    e0      = P0 @ Pi1(E0_call).coeffs
    b0      = Pi2(B0_call).coeffs
    energy0 = 0.5 * (M1.dot_inner(e0, e0) + M2.dot_inner(b0, b0))

    for i_pc, pc in enumerate(preconditioners):

        # ----- preconditioner -----

        t0 = time.time()
        if pc == 'wham':
            B = construct_wham_preconditioner(domain_h, V1h, inverse_tensor=inverse_tensor, hom_bc=True, backend=backend)
        elif pc == 'lst':
            B, = derham_h.LST_preconditioners(M1=M1, hom_bc=True)
        elif pc == 'kron':
            B = construct_Kronecker_preconditioners(derham_h, hom_bc=True)[1]
        elif pc == 'jacobi':
            B = M1.diagonal(inverse=True, sqrt=False)
        else:
            B = None
        t_setup = time.time() - t0 if pc != 'none' else 0.

        # PSYDAC counts the initial residual as an iteration: maxiter+1 allows maxiter CG iterations
        M1_0_inv = inverse(M1_0, 'CG', pc=B, maxiter=maxiter+1, tol=tol)

        if verbose:
            print(f'{pc}: setup time {t_setup:.3g} s')

        # ----- snapshots (first preconditioner only) -----

        save = snapshots is not None and i_pc == 0
        if save:
            os.makedirs(fields_dir, exist_ok=True)
            snapshot_steps = sorted({int(round(t/dt)) for t in snapshots if 0 <= round(t/dt) <= n_steps})
            Om = OutputManager(os.path.join(fields_dir, 'space_info.yml'), os.path.join(fields_dir, 'field_info.h5'))
            Om.add_spaces(V1=V1h, V2=V2h)
            Om.export_space_info()
            if 0 in snapshot_steps:
                Om.add_snapshot(t=0., ts=0)
                Om.export_fields(E=FemField(V1h, e0), B=FemField(V2h, b0))

        # ----- time loop -----

        niter     = np.zeros(n_steps, dtype=int)
        converged = np.zeros(n_steps, dtype=bool)
        t_solve   = np.zeros(n_steps)
        energy    = np.zeros(n_steps)

        e, b      = e0.copy(), b0.copy()
        n_done    = 0
        t0_loop   = time.time()
        for n in range(1, n_steps+1):
            if time.time() - t0_loop > time_limit:
                if verbose:
                    print(f'{pc}: time limit of {time_limit:g} s reached after {n_done} time steps')
                break

            b_half = b - (dt/2) * C @ e
            rhs    = M1_0 @ e + dt * P0 @ C.T @ M2 @ b_half
            t0     = time.time()
            e      = M1_0_inv @ rhs
            t1     = time.time()
            b      = b_half - (dt/2) * C @ e

            info           = M1_0_inv.get_info()
            niter[n-1]     = info['niter'] - 1
            converged[n-1] = info['success']
            t_solve[n-1]   = t1 - t0
            energy[n-1]    = 0.5 * (M1.dot_inner(e, e) + M2.dot_inner(b, b))
            n_done         = n

            if save and n in snapshot_steps:
                Om.add_snapshot(t=n*dt, ts=n)
                Om.export_fields(E=FemField(V1h, e), B=FemField(V2h, b))

            if verbose and n % print_every == 0:
                print(f'{pc}: step {n:>6d}, t = {n*dt:.3f}, niter = {niter[n-1]}, t_solve = {t_solve[n-1]:.3g} s, '
                      f'loop time {time.time() - t0_loop:.0f} s')

        if save:
            Om.close()
            Pm = PostProcessManager(domain=domain,
                                    space_file=os.path.join(fields_dir, 'space_info.yml'),
                                    fields_file=os.path.join(fields_dir, 'field_info.h5'))
            Pm.export_to_vtk(os.path.join(fields_dir, 'visu'), grid=None, npts_per_cell=[6, 6], snapshots='all',
                             fields=('E', 'B'))
            Pm.close()
            if verbose:
                print(f'{pc}: snapshots written to {fields_dir}')

        # ----- write results -----

        data = {'step'      : np.arange(1, n_done+1),
                'time'      : dt * np.arange(1, n_done+1),
                'niter'     : niter[:n_done],
                'converged' : converged[:n_done],
                't_solve'   : t_solve[:n_done],
                'energy'    : energy[:n_done]}

        header_info = {'preconditioner' : pc,
                       'ncells'         : list(ncells),
                       'degree'         : list(degree),
                       'R0, R1'         : f'{R0}, {R1}',
                       'eps_1, eps_2'   : f'{EPS_1}, {EPS_2}',
                       'T, dt'          : f'{T}, {dt}',
                       'tol'            : tol,
                       'maxiter'        : maxiter,
                       'time_limit'     : time_limit,
                       'steps'          : f'{n_done} of {n_steps}',
                       't_setup'        : f'{t_setup:.16e}',
                       'energy_0'       : f'{energy0:.16e}',
                       'quadrature'     : 'PSYDAC default (degree + 1 points per direction)',
                       'updated'        : datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

        if new_file:
            filename = os.path.join(data_dir, f'maxwell_{pc}_{timestamp}.txt')
            assert not os.path.exists(filename)
        else:
            filename = os.path.join(data_dir, f'maxwell_{pc}.txt')
        _write_data(filename, data, header_info)
        filenames[pc] = filename

        if verbose and n_done > 0:
            print(f'{pc}: {n_done} time steps, mean niter = {niter[:n_done].mean():.1f}, '
                  f'mean t_solve = {t_solve[:n_done].mean():.3g} s, '
                  f'setup + solves = {t_setup + t_solve[:n_done].sum():.1f} s, written to {filename}')

    return filenames

# ----------------------------------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(description='Run the anisotropic Maxwell simulation of Section 6.4 (experiment 4).')
    parser.add_argument('--preconditioners', nargs='+', choices=list(PRECONDITIONERS), default=None,
                        help='Preconditioners, none = no preconditioner (default: all).')
    parser.add_argument('--ncells', nargs=2, type=int, default=list(NCELLS),
                        help=f'Cells in the two logical directions (default: {NCELLS[0]} {NCELLS[1]}).')
    parser.add_argument('--degree', nargs=2, type=int, default=list(DEGREE),
                        help=f'Degree of V_h^0 in the two logical directions (default: {DEGREE[0]} {DEGREE[1]}).')
    parser.add_argument('--T', type=float, default=T_END, help=f'Final time (default: {T_END}).')
    parser.add_argument('--dt', type=float, default=DT, help=f'Time step (default: {DT:g}).')
    parser.add_argument('--tol', type=float, default=TOL,
                        help=f'Absolute tolerance on the Euclidean norm of the residual (default: {TOL:g}).')
    parser.add_argument('--maxiter', type=int, default=MAXITER,
                        help=f'Maximum number of CG iterations (default: {MAXITER}).')
    parser.add_argument('--time-limit', type=float, default=TIME_LIMIT,
                        help=f'Seconds after which the simulation with a preconditioner is stopped (default: {TIME_LIMIT}).')
    parser.add_argument('--snapshots', nargs='+', type=float, default=None,
                        help='Times at which E and B are saved during the first simulation and exported to .vtu.')
    parser.add_argument('--data-dir', default=None,
                        help='Folder of the data files (default: data/ next to this file).')
    parser.add_argument('--fields-dir', default=None,
                        help='Folder of the snapshots (default: fields/ next to this file).')
    parser.add_argument('--new-file', action='store_true',
                        help='Write to new, time-stamped files instead of overwriting the existing ones.')
    parser.add_argument('--quiet', action='store_true', help='Do not print progress.')
    return parser.parse_args()

if __name__ == '__main__':
    args = _parse_args()
    get_experiment4_data(preconditioners = args.preconditioners,
                         ncells          = args.ncells,
                         degree          = args.degree,
                         T               = args.T,
                         dt              = args.dt,
                         tol             = args.tol,
                         maxiter         = args.maxiter,
                         time_limit      = args.time_limit,
                         snapshots       = args.snapshots,
                         data_dir        = args.data_dir,
                         fields_dir      = args.fields_dir,
                         new_file        = args.new_file,
                         verbose         = not args.quiet)
