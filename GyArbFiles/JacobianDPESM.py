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

X2lambda = sp.lambdify((X0, Y0, X1, Y1), X2)

Y2lambda = sp.lambdify((X0, Y0, X1, Y1), Y2)

E_mlambda = sp.lambdify((X0, Y0, X1, Y1), E_m)

# calculate the new states
def CalculateDPESM(h, t, angleX, angleY, omegaX, omegaY):
    anX = angleX + omegaX * h
    anY = angleY + omegaY * h

    omX = omegaX + h * X2lambda(angleX, angleY, omegaX, omegaY)
    omY = omegaY + h * Y2lambda(angleX, angleY, omegaX, omegaY)

    return anX, anY, omX, omY


f_vec = sp.Matrix([X1, Y1, X2, Y2])
x_vec = sp.Matrix([X0, Y0, X1, Y1])
J_sym = f_vec.jacobian(x_vec)
Jlambda = sp.lambdify((X0, Y0, X1, Y1), J_sym, 'numpy', cse=True)


# Run RK4 step simulation for a double pendulum
def SimDPRESMLySpectrum(h, t_start, t_end, angleX, angleY, omegaX, omegaY, t_q):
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

        states = np.array(CalculateDPESM(h, t_array[i], *states))

    return Sigma / ((num_steps - num_q) * h)

def QuickDPESMLySpec(h, t_start, t_end, angleX, angleY, omegaX, omegaY, t_q, QR_every):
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

        states = np.array(CalculateDPESM(h, t_array[i], *states))

    return Sigma / ((num_steps // QR_every - num_q // QR_every) * QR_every * h)

def QuickDPESMLymax(h, t_start, t_end, angleX, angleY, omegaX, omegaY, t_q, QR_every):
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

        states = np.array(CalculateDPESM(h, t_array[i], *states))

    return Sigma / ((num_steps // QR_every - num_q // QR_every) * QR_every * h)


# time to define all functions and expressions
print(time.time() - timestamp)
timestamp = time.time()


# run the simulation
def QuickDPESMLymaxTABLE():
    a = 2 # - - -
    b = a # | | |
    completeLySpec = np.empty((b, a), dtype=np.float64)

    ext = (0, 2*np.pi, 0, 2*np.pi)
    color = 'gray'

    for i, theta in enumerate(np.linspace(0, 2*np.pi, a)):
        for j, phi in enumerate(np.linspace(0, 2*np.pi, b)):
            LySpec1 = QuickDPESMLymax(0.001, 0, 100, theta, phi, 0, 0, 10, 20)
            completeLySpec[j, i] = float(LySpec1)
        print(time.time() - timestamp)

    print(completeLySpec)

    import UnpackLySpec as unpack

    unpack.HeatMapPlot(completeLySpec, ext=ext, color=color)

    print(completeLySpec)
    np.save(f'ESMLySpec{b}x{a}.npy', completeLySpec)

    # Time to run sim
    print(time.time() - timestamp)


# run the simulation, ignore unless necessary
def QuickDPESMLySpecTABLE():
    a = 64  # - - -
    b = a   # | | |
    completeLySpec = np.empty((b, a), dtype=object)

    ext = (0, 2 * np.pi, 0, 2 * np.pi)
    color = 'gray'

    for i, theta in enumerate(np.linspace(0, 2 * np.pi, a)):
        for j, phi in enumerate(np.linspace(0, 2 * np.pi, b)):
            LySpec1 = QuickDPESMLySpec(0.001, 0, 100, theta, phi, 0, 0, 10, 20)
            completeLySpec[j, i] = LySpec1
        print(time.time() - timestamp)

    print(completeLySpec)

    import UnpackLySpec as unpack

    unpack.LySpecDecoder(completeLySpec, ext=ext, color=color, show=True)

    print(completeLySpec)
    np.save(f'ESMLySpec{b}x{a}.npy', completeLySpec)

    # Time to run sim
    print(time.time() - timestamp)


QuickDPESMLySpecTABLE()