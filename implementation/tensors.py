from    sympy  import Matrix, sin, sqrt, atan2

def get_wiggly_radial_angular_tensor_2d(x, y, R0, eps_r, eps_theta):
    r     = sqrt(x**2 + y**2)
    theta = atan2(y, x)

    e_theta_not_normalized = Matrix([-y, x]) - (2*R0*sin(4*theta))/r * Matrix([x, y])
    norm = sqrt(e_theta_not_normalized[0]**2 + e_theta_not_normalized[1]**2)

    e_theta = (1/norm) * e_theta_not_normalized
    e_r     = Matrix([e_theta[1], -e_theta[0]])

    a1 = e_r     # e_r     for beta = 0
    a2 = e_theta # e_theta for beta = 0

    A1 = Matrix([[a1[0]*a1[0], a1[0]*a1[1]], [a1[1]*a1[0], a1[1]*a1[1]]])
    A2 = Matrix([[a2[0]*a2[0], a2[0]*a2[1]], [a2[1]*a2[0], a2[1]*a2[1]]])

    tensor         =    eps_r  * A1 +    eps_theta  * A2
    inverse_tensor = (1/eps_r) * A1 + (1/eps_theta) * A2

    return tensor, inverse_tensor
