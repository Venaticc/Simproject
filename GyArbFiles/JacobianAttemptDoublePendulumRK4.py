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

f_vec = sp.Matrix([X1, Y1, X2, Y2])
x_vec = sp.Matrix([X0, Y0, X1, Y1])
J_sym = f_vec.jacobian(x_vec)
Jlambda = sp.lambdify((X0, Y0, X1, Y1), J_sym, 'numpy')

# Run RK4 step simulation for a double pendulum
def SimDPRK4LySpectrum(h, t_start, t_end, angleX, angleY, omegaX, omegaY, t_q):
    num_q = (t_q - t_start)/h
    num_steps = (t_end - t_q)/h
    if num_q % 1 != 0 or num_steps % 1 != 0:
        raise ValueError('h must divide cleanly')
    num_q, num_steps = int(num_q), int(num_steps)

    t = t_start

    states = np.array([angleX, angleY, omegaX, omegaY])
    Q = np.eye(4, dtype=float)
    I = np.eye(4, dtype=float)
    Sigma = np.zeros(4, dtype=float)

    for i in np.arange(num_q):
        J = np.array(Jlambda(*states), dtype=float)
        M = I + J*h

        Q, R = np.linalg.qr(M @ Q)

        states = np.array(CalculateRK4(h, t, *states))
        t += h

    for i in np.arange(num_steps):
        J = np.array(Jlambda(*states), dtype=float)
        M = I + J*h

        Q, R = np.linalg.qr(M @ Q)
        Sigma += np.log(np.abs(np.diag(R)))

        states = np.array(CalculateRK4(h, t, *states))
        t += h

    return Sigma / (t_end - t_q)



# time to define all functions and expressions
print(time.time() - timestamp)
timestamp = time.time()

# Run the simulation
print(SimDPRK4LySpectrum(0.001, 0, 200, -2, 2, 0, 0, 20))

# Time to run sim
print(time.time() - timestamp)