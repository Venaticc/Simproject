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
def SimulateDoublePendulumRK4(h, t_start, t_end, angleX, angleY, omegaX, omegaY):
    num_steps = int((t_end - t_start)/h)
    t = t_start

    states = np.zeros((num_steps + 1, 4))
    states[0] = np.array([angleX, angleY, omegaX, omegaY])

    energy_array = np.zeros(num_steps + 1)
    energy_array[0] = E_mlambda(angleX, angleY, omegaX, omegaY)

    for i in np.arange(num_steps):
        states[i + 1] = CalculateDPRK4(h, t, *states[i])

        t = t + h

        energy_array[i + 1] = E_mlambda(*states[i + 1])

    t_array = np.linspace(t_start, t_end, num_steps + 1, endpoint=True)

    return t_array, energy_array, *states.T

# time to define all functions and expressions
print(time.time() - timestamp)
timestamp = time.time()

# Run the simulation
t_array, E_m_array, anX_sim, anY_sim, omX_sim, omY_sim = SimulateDoublePendulumRK4(0.001, 0, 20, -1, 2, 0, 0)

E_d = (np.mean(abs(E_m_array - E_m_array[0])) / E_m_array[0])


# Time to run sim
print(time.time() - timestamp)

print(LeX, LeY)

if False:
    for delta in np.linspace(0, 1, 10):
        timestamp = time.time()
        t_array, anX_sim, anY_sim, omX_sim, omY_sim, E_m_array = SimulateDoublePendulumRK4(0.001, 0, 20, m.pi, 1, 0, 0)
        print(E_m_array[0])
        plt.plot(t_array, np.abs(E_m_array - E_m_array[0]), '-r')
        plt.axis("tight")
        plt.show()
        print(E_m_array)
        print(time.time() - timestamp)


if True:
    # graph of angles over time
    plt.plot(t_array, anX_sim, '-b')
    plt.plot(t_array, anY_sim, '-r')
    plt.show()


    # evergy over time, tight
    plt.plot(t_array, E_m_array, '-b')
    plt.axis("tight")
    plt.show()


    # an assortment of data
    print("Starting E_m:", E_m_array[0])
    print("E max - min:", max(E_m_array) - min(E_m_array))
    print("Largest percentual deviation: " + str(100*(max(E_m_array) - min(E_m_array))/E_m_array[0]) + "%")
    print(np.std(E_m_array, ddof=0))


# scaled and absoluted energy to visualize deviation from start, tight
plt.plot(t_array, np.abs(E_m_array - E_m_array[0]), '-r')
plt.axis("tight")
plt.show()


