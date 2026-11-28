import math as m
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


def fX(t, angleX, angleY, omegaX, omegaY):
    return omegaX


gXlambda = sp.lambdify((X0, Y0, X1, Y1), X2)
def gX(t, angleX, angleY, omegaX, omegaY):
    return gXlambda(angleX, angleY, omegaX, omegaY)


def fY(t, angleX, angleY, omegaX, omegaY):
    return omegaY


gYlambda = sp.lambdify((X0, Y0, X1, Y1), Y2)
def gY(t, angleX, angleY, omegaX, omegaY):
    return gYlambda(angleX, angleY, omegaX, omegaY)


E_mlambda = sp.lambdify((X0, Y0, X1, Y1), E_m)



# Find RK4 for a double pendulum
def CalculateRK4(h, t, angleX, angleY, omegaX, omegaY):
    k_1X = h*fX(t, angleX, angleY, omegaX, omegaY) # X
    k_1Y = h*fY(t, angleX, angleY, omegaX, omegaY) # Y

    r_1X = h*gX(t, angleX, angleY, omegaX, omegaY) # OMEGA X = h * ALPHA X
    r_1Y = h*gY(t, angleX, angleY, omegaX, omegaY) # OMEGA Y = h * ALPHA Y

    k_2X = h*fX(t+h/2, angleX + k_1X/2, angleY + k_1Y/2, omegaX + r_1X/2, omegaY + r_1Y/2)
    k_2Y = h*fY(t+h/2, angleX + k_1X/2, angleY + k_1Y/2, omegaX + r_1X/2, omegaY + r_1Y/2)

    r_2X = h*gX(t+h/2, angleX + k_1X/2, angleY + k_1Y/2, omegaX + r_1X/2, omegaY + r_1Y/2)
    r_2Y = h*gY(t+h/2, angleX + k_1X/2, angleY + k_1Y/2, omegaX + r_1X/2, omegaY + r_1Y/2)

    k_3X = h*fX(t+h/2, angleX + k_2X/2, angleY + k_2Y/2, omegaX + r_2X/2, omegaY + r_2Y/2)
    k_3Y = h*fY(t+h/2, angleX + k_2X/2, angleY + k_2Y/2, omegaX + r_2X/2, omegaY + r_2Y/2)

    r_3X = h*gX(t+h/2, angleX + k_2X/2, angleY + k_2Y/2, omegaX + r_2X/2, omegaY + r_2Y/2)
    r_3Y = h*gY(t+h/2, angleX + k_2X/2, angleY + k_2Y/2, omegaX + r_2X/2, omegaY + r_2Y/2)

    k_4X = h*fX(t+h, angleX + k_3X, angleY + k_3Y, omegaX + r_3X, omegaY + r_3Y)
    k_4Y = h*fY(t+h, angleX + k_3X, angleY + k_3Y, omegaX + r_3X, omegaY + r_3Y)

    r_4X = h*gX(t+h, angleX + k_3X, angleY + k_3Y, omegaX + r_3X, omegaY + r_3Y)
    r_4Y = h*gY(t+h, angleX + k_3X, angleY + k_3Y, omegaX + r_3X, omegaY + r_3Y)

    angleX = angleX + k_1X / 6 + k_2X / 3 + k_3X / 3 + k_4X / 6
    angleY = angleY + k_1Y / 6 + k_2Y / 3 + k_3Y / 3 + k_4Y / 6

    omegaX = omegaX + r_1X / 6 + r_2X / 3 + r_3X / 3 + r_4X / 6
    omegaY = omegaY + r_1Y / 6 + r_2Y / 3 + r_3Y / 3 + r_4Y / 6

    return angleX, angleY, omegaX, omegaY


# Run RK4 step simulation for a double pendulum
def SimDPRK4Lyapunov(h, t_start, t_end, angleX, angleY, omegaX, omegaY, epsilon, renorm_every):
    num_steps = int((t_end - t_start)/h)

    t = t_start

    states = np.array([angleX, angleY, omegaX, omegaY])

    statesprime = states + np.array([epsilon, 0, 0, 0])

    Sigma = 0
    for i in np.arange(num_steps):
        states = CalculateRK4(h, t, *states)
        statesprime = CalculateRK4(h, t, *statesprime)
        t = t + h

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