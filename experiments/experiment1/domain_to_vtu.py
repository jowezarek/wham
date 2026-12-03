import  os

from    sympde.topology           import Square, Cube, Derham, elements_of

from    psydac.api.postprocessing import OutputManager, PostProcessManager
from    psydac.fem.basic          import FemField
from    psydac.api.discretization import discretize

from    implementation.domains             import get_mapping

# Get vtu files of selected domains (2d and 3d) in order to obtain Paraview Figures of these domains.

domain_names = ('Colella', 'Kite', 'Colella3D', 'Blade')

ncells   = [8, 8, 8]
degree   = [2, 2, 2]
periodic = [False, False, False]
sequence = ['h1', 'hcurl', 'l2']

for domain_name in domain_names:

    mapping        = get_mapping(domain_name)
    dim            = mapping._ldim
    logical_domain = Square('S') if dim == 2 else Cube('C')
    domain         = mapping(logical_domain)
    derham         = Derham(domain, sequence=sequence) if dim == 2 else Derham(domain)

    V0     = derham.spaces[0]
    v0, u0 = elements_of(V0, names='u0, v1')

    ncells_dom   = ncells[:-1]   if dim == 2 else ncells
    degree_dom   = degree[:-1]   if dim == 2 else degree
    periodic_dom = periodic[:-1] if dim == 2 else periodic

    domain_h = discretize(domain, ncells=ncells_dom, periodic=periodic_dom)
    derham_h = discretize(derham, domain_h, degree=degree_dom)

    V0h   = derham_h.spaces[0]
    V0cs  = V0h.coeff_space
    zeros = V0cs.zeros()

    folder = f'domains_vtu/{domain_name}'
    os.makedirs(folder, exist_ok=True)

    space_file = f'{folder}/space_info.yml'
    coeff_file = f'{folder}/field_info.h5'

    Om = OutputManager(space_file, coeff_file)
    Om.add_spaces(V0=V0h)
    Om.export_space_info()
    Om.set_static()
    Om.export_fields(v0=FemField(V0h, zeros))
    Om.close()

    Pm = PostProcessManager(
        domain=domain,
        space_file=f'{folder}/space_info.yml',
        fields_file=f'{folder}/field_info.h5'
    )
    npts_per_cell = [6, 6] if dim == 2 else [6, 6, 6]
    Pm.export_to_vtk(
        f'{folder}/domain',
        grid=None,
        npts_per_cell=npts_per_cell,
        fields=('v0',)
    )
    Pm.close()
