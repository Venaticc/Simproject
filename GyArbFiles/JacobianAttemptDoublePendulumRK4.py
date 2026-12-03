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

gXYlambda = sp.lambdify((X0, Y0, X1, Y1), [X2, Y2], 'numpy', cse=True)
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


f_vec = sp.Matrix([X1, Y1, X2, Y2])
x_vec = sp.Matrix([X0, Y0, X1, Y1])
J_sym = f_vec.jacobian(x_vec)
Jlambda = sp.lambdify((X0, Y0, X1, Y1), J_sym, 'numpy', cse=True)


# Run RK4 step simulation for a double pendulum
def SimDPRK4LySpectrum(h, t_start, t_end, angleX, angleY, omegaX, omegaY, t_q):
    num_q = (t_q - t_start)/h
    num_steps = (t_end - t_start)/h
    if num_q % 1 != 0 or num_steps % 1 != 0:
        raise ValueError('h must divide cleanly')
    num_q, num_steps = int(num_q), int(num_steps)

    states = np.array([angleX, angleY, omegaX, omegaY])
    Q = np.eye(4)
    I = np.eye(4)
    Sigma = np.zeros(4)

    t_array = np.linspace(t_start, t_end, num_steps + 1, endpoint=True)

    for i in np.arange(num_steps):
        J = np.array(Jlambda(*states))
        M = I + J*h

        Q, R = np.linalg.qr(M @ Q)
        if i >= num_q:
            Sigma += np.log(np.abs(np.diag(R)))

        states = np.array(CalculateDPRK4(h, t_array[i], *states))

    return Sigma / ((num_steps - num_q) * h)

def QuickDPRK4LySpec(h, t_start, t_end, angleX, angleY, omegaX, omegaY, t_q, QR_every):
    num_q = (t_q - t_start)/h
    num_steps = (t_end - t_start)/h
    if num_q % 1 != 0 or num_steps % 1 != 0:
        raise ValueError('h must divide cleanly')
    num_q, num_steps = int(num_q), int(num_steps)

    states = np.array([angleX, angleY, omegaX, omegaY])
    Q = np.eye(4)
    I = np.eye(4)
    Sigma = np.zeros(4)

    t_array = np.linspace(t_start, t_end, num_steps + 1, endpoint=True)

    for i in np.arange(num_steps):
        J = np.array(Jlambda(*states))
        M = (I + J*h)
        Q = M @ Q

        if (i + 1) % QR_every == 0:
            Q, R = np.linalg.qr(Q)
            if i >= num_q:
                Sigma += np.log(np.abs(np.diag(R)))

        states = np.array(CalculateDPRK4(h, t_array[i], *states))

    return Sigma / ((num_steps // QR_every - num_q // QR_every) * QR_every * h)

def QuickDPRK4Lymax(h, t_start, t_end, angleX, angleY, omegaX, omegaY, t_q, QR_every):
    num_q = (t_q - t_start)/h
    num_steps = (t_end - t_start)/h
    if num_q % 1 != 0 or num_steps % 1 != 0:
        raise ValueError('h must divide cleanly')
    num_q, num_steps = int(num_q), int(num_steps)

    states = np.array([angleX, angleY, omegaX, omegaY])
    Q = np.eye(4)
    I = np.eye(4)
    Sigma = 0

    t_array = np.linspace(t_start, t_end, num_steps + 1, endpoint=True)

    for i in np.arange(num_steps):
        J = np.array(Jlambda(*states))
        M = (I + J*h)
        Q = M @ Q

        if (i + 1) % QR_every == 0:
            Q, R = np.linalg.qr(Q)
            if i >= num_q:
                Sigma += np.log(np.abs(R[0,0]))

        states = np.array(CalculateDPRK4(h, t_array[i], *states))

    return Sigma / ((num_steps // QR_every - num_q // QR_every) * QR_every * h)


# time to define all functions and expressions
print(time.time() - timestamp)
timestamp = time.time()


# run the simulation
a = 2 # - - -
b = a # | | |
completeLySpec = np.empty((b, a), dtype=object)
lambda_1table = np.zeros((b, a))
lambda_4table = np.zeros((b, a))

ext = (0, 2*np.pi, 0, 2*np.pi)
color = 'gray'

for i, theta in enumerate(np.linspace(0, 2*np.pi, a)):
    for j, phi in enumerate(np.linspace(0, 2*np.pi, b)):
        LySpec1 = QuickDPRK4Lymax(0.001, 0, 100, theta, phi, 0, 0, 10, 20)
        completeLySpec[j, i] = LySpec1
        lambda_1table[j, i] = LySpec1[0]
    print(time.time() - timestamp)

plt.imshow(lambda_1table, cmap=color, extent=ext, interpolation=None, origin='lower')
plt.colorbar()
plt.show()

print(lambda_1table)
print(lambda_4table)
print(lambda_1table + lambda_4table)

print(completeLySpec)
np.save(f'LySpec{b}x{a}.npy', completeLySpec)

# Time to run sim
print(time.time() - timestamp)