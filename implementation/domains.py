from    sympde.topology        import Mapping

# ----------------------------------------------------------------------------------------
class WigglyHalfAnnulus(Mapping):
    _expressions = {'x': '(R0 + (R1-R0)*x1 + (R0/2)*cos(4*pi*x2)) * cos(pi*x2)',
                    'y': '(R0 + (R1-R0)*x1 + (R0/2)*cos(4*pi*x2)) * sin(pi*x2)'}
    _ldim = 2
    _pdim = 2
# ----------------------------------------------------------------------------------------

# ----------------------------------------------------------------------------------------
class ColellaMapping2D(Mapping):
    _expressions = {'x': 'x1 + (a/2)*sin(2.*pi*(x1-0.5))*sin(2.*pi*(x2-0.5))',
                    'y': 'x2 + (a/2)*sin(2.*pi*(x1-0.5))*sin(2.*pi*(x2-0.5))'}
    _ldim        = 2
    _pdim        = 2

a2 = 0.2
# ----------------------------------------------------------------------------------------

# ----------------------------------------------------------------------------------------
class ColellaMapping3D(Mapping):
    _expressions = {'x': 'x1 + (a/2)*sin(2.*pi*(x1-0.5))*sin(2.*pi*(x2-0.5))',
                    'y': 'x2 + (a/2)*sin(2.*pi*(x1-0.5))*sin(2.*pi*(x2-0.5))',
                    'z': 'x3'}
    _ldim        = 3
    _pdim        = 3

a3 = 0.2
# ----------------------------------------------------------------------------------------

# ----------------------------------------------------------------------------------------
class Blade(Mapping):
    _expressions = {'x': 'c0*(1-tau*x3) * (x1-0.5) + A*x3*(2-x3)',
                    'y': 'c0*(1-tau*x3) * (kappa*4*x1*(1-x1) + (2*x2-1)*(T*4*x1*(1-x1) + tmin)) + (s0+(s1-s0)*x3) * c0*(1-tau*x3) * (x1-0.5) + B*x3**2',
                    'z': 'H*x3'}
    _ldim = 3
    _pdim = 3

blade_kwargs = {'c0':1.0, 'tau':0.55, 'kappa':0.06, 'T':0.16, 'tmin':0.02,
                'A':0.35, 'B':0.15, 'H':2.2, 's0': 0., 's1': 1.6}
# ----------------------------------------------------------------------------------------

# ----------------------------------------------------------------------------------------
class Kite(Mapping):
    _expressions = {'x': '4*x1*x2 + x1',
                    'y': '4*x1*x2 + x2'}
    _ldim        = 2
    _pdim        = 2
# ----------------------------------------------------------------------------------------

# ----------------------------------------------------------------------------------------
#
# ----------------------------------------------------------------------------------------

def get_mapping(domain_name, **kwargs):
    if domain_name == 'WigglyHalfAnnulus':
        R0 = kwargs.pop('R0', 1)
        R1 = kwargs.pop('R1', 2)
        mapping = WigglyHalfAnnulus('WHA', R0=R0, R1=R1)
    elif domain_name == 'Colella':
        mapping = ColellaMapping2D('C', a=a2)
    elif domain_name == 'Colella3D':
        mapping = ColellaMapping3D('C', a=a3)
    elif domain_name == 'Blade':
        kwargs = blade_kwargs
        mapping = Blade('B', **kwargs)
    elif domain_name == 'Kite':
        mapping = Kite('K')
    else:
        raise ValueError(f'{domain_name =} not understood.')
    return mapping
