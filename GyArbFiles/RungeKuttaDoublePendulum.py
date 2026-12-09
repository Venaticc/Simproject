import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
import time

import CommonFunctions as cf

timestamp = time.time()

# assign values to constants
symbolvalues = [9.82,   # g
                1, 1,  # m_1 m_2
                1,  1]  # l_1 l_2

# creates the functions
E_m, X0, Y0, X1, Y1, X2, Y2 = cf.DeriveFunctionsDP(symbolvalues)


E_mlambda = sp.lambdify((X0, Y0, X1, Y1), E_m)


# way to measure how much the energy trails of the correct value of arr[0]
def EnergyDeviation(arr):
    # if arr[0] is zero the pendulum must remain at zero, and so must equal zero
    arr_shift = np.roll(arr, 1)
    return np.mean(np.abs(arr_shift - arr)[:-1]) / arr[0]

# standard deviation, ddof = 1 for sample
def StDev(arr):
    return np.std(arr, ddof=0)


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
def SimulateDoublePendulumRK4(h, t_start, t_end, angleX, angleY, omegaX, omegaY):
    num_steps = int((t_end - t_start)/h)
    t = t_start

    states = np.zeros((num_steps + 1, 4))
    states[0] = np.array([angleX, angleY, omegaX, omegaY])

    energy_array = np.zeros(num_steps + 1)
    energy_array[0] = E_mlambda(angleX, angleY, omegaX, omegaY)

    t_array = np.linspace(t_start, t_end, num_steps + 1, endpoint=True)

    for i in np.arange(num_steps):
        states[i + 1] = CalculateDPRK4(h, t_array[i], *states[i])

        energy_array[i + 1] = E_mlambda(*states[i + 1])

    return t_array, energy_array, *states.T

def SimDPRK4E(h, t_start, t_end, angleX, angleY, omegaX, omegaY):
    num_steps = int((t_end - t_start)/h)

    states = np.zeros((num_steps + 1, 4))
    states[0] = np.array([angleX, angleY, omegaX, omegaY])

    energy_array = np.zeros(num_steps + 1)
    energy_array[0] = E_mlambda(angleX, angleY, omegaX, omegaY)

    t_array = np.linspace(t_start, t_end, num_steps + 1, endpoint=True)

    for i in np.arange(num_steps):
        states[i + 1] = CalculateDPRK4(h, t_array[i], *states[i])

        energy_array[i + 1] = E_mlambda(*states[i + 1])

    return energy_array


# time to define all functions and expressions
print(time.time() - timestamp)
timestamp = time.time()




# Run the simulation
E_m_array = SimDPRK4E(0.001, 0, 20, np.pi, 1, 0, 0)
E_m_array[0] = 0
print(EnergyDeviation(E_m_array))

print(time.time() - timestamp)

"""
a = 16
t_end = 20
h = 0.001

color = 'hot'
ext = (0, 2*np.pi, 0, 2*np.pi)



EdTable = np.zeros((a, a))
EdStDev = np.zeros((a, a))


for i, theta in enumerate(np.linspace(0, 2*np.pi, a)):
    for j, phi in enumerate(np.linspace(0, 2*np.pi, a)):
        E_m_array = SimDPRK4E(h, 0, t_end, theta, phi, 0, 0)
        EdTable[j, i] = EnergyDeviation(E_m_array)
        EdStDev[j, i] = StDev(E_m_array)
    print(time.time() - timestamp)


print(EdTable)
print(EdStDev)


plt.imshow(EdTable, cmap=color, extent=ext, interpolation=None, origin='lower')
plt.colorbar()
plt.show()

plt.imshow(EdStDev, cmap=color, extent=ext, interpolation=None, origin='lower')
plt.colorbar()
plt.show()

np.save(f'EdTableDPRK4{a}x{a}.npy', EdTable)
np.save(f'EdStDevDPRK4{a}x{a}.npy', EdStDev)

"""