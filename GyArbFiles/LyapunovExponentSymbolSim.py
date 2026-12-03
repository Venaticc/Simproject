import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
import time

import CommonFunctions as cf

timestamp = time.time()

# assign values to constants
symbolvalues = [9.82,   # g
                10, 2,  # m_1 m_2
                3,  4]  # l_1 l_2

# creates the functions
E_m, X0, Y0, X1, Y1, X2, Y2 = cf.DeriveFunctionsDP(symbolvalues)


E_mlambda = sp.lambdify((X0, Y0, X1, Y1), E_m)

# two part array for the angular velocities
def fXY(t, angleX, angleY, omegaX, omegaY):
    return np.array([omegaX, omegaY])

# two part array for the angular acceleration
gXYlambda = sp.lambdify((X0, Y0, X1, Y1), [X2, Y2], 'numpy')
def gXY(t, angleX, angleY, omegaX, omegaY):
    return gXYlambda(angleX, angleY, omegaX, omegaY)

# packing
def fgfunc(t, states):
    return np.array([*fXY(t, *states), *gXY(t, *states)])

# calculate the new states
def CalculateDPRK4(h, t, angleX, angleY, omegaX, omegaY):
    states = np.array([angleX, angleY, omegaX, omegaY])
    kr_1 = h * fgfunc(t, states)
    kr_2 = h * fgfunc(t + h/2, states + kr_1/2)
    kr_3 = h * fgfunc(t + h/2, states + kr_2/2)
    kr_4 = h * fgfunc(t + h, states + kr_3)
    return states + (kr_1 + 2*kr_2 + 2*kr_3 + kr_4) / 6


# Run RK4 step simulation for a double pendulum
def SimDPRK4Lyapunov(h, t_start, t_end, angleX, angleY, omegaX, omegaY, epsilon, renorm_every):
    num_steps = int((t_end - t_start)/h)

    states = np.array([angleX, angleY, omegaX, omegaY])

    statesprime = states + np.array([epsilon, 0, 0, 0])

    Sigma = 0

    t_array = np.linspace(t_start, t_end, num_steps + 1, endpoint=True)

    for i in np.arange(num_steps):
        states = CalculateDPRK4(h, t_array[i], *states)
        statesprime = CalculateDPRK4(h, t_array[i], *statesprime)

        if (i + 1) % renorm_every == 0:
            delta = np.linalg.norm(np.subtract(statesprime, states))
            Sigma += np.log(delta/epsilon)
            statesprime = states + np.subtract(statesprime, states) * epsilon / delta

    return Sigma / ((num_steps // renorm_every) * renorm_every * h)

# time to define all functions and expressions
print(time.time() - timestamp)
timestamp = time.time()

# Run the simulation
print(SimDPRK4Lyapunov(0.001, 0, 200, -2, 2, 0, 0, 1e-8, 10))

# Time to run sim
print(time.time() - timestamp)