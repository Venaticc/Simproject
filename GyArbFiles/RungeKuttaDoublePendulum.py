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


# X_n+1 = X_n + h*fX
def fX(t, angleX, angleY, omegaX, omegaY):
    return omegaX


# omegaX_n+1 = omegaX_n + h*gX
gXlambda = sp.lambdify((X0, Y0, X1, Y1), X2)
def gX(t, angleX, angleY, omegaX, omegaY):
    return gXlambda(angleX, angleY, omegaX, omegaY)


# Y_n+1 = Y_n + h*fY
def fY(t, angleX, angleY, omegaX, omegaY):
    return omegaY


# omegaY_n+1 = omegaY_n + h*gY
gYlambda = sp.lambdify((X0, Y0, X1, Y1), Y2)
def gY(t, angleX, angleY, omegaX, omegaY):
    return gYlambda(angleX, angleY, omegaX, omegaY)


# total mechanical energy
E_mlambda = sp.lambdify((X0, Y0, X1, Y1), E_m)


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
def SimulateDoublePendulumRK4(h, t_start, t_end, angleX, angleY, omegaX, omegaY):
    num_steps = int((t_end - t_start)/h)
    t = t_start

    states = np.zeros((num_steps + 1, 4))
    states[0] = np.array([angleX, angleY, omegaX, omegaY])

    energy_array = np.zeros(num_steps + 1)
    energy_array[0] = E_mlambda(angleX, angleY, omegaX, omegaY)

    for i in np.arange(num_steps):
        states[i + 1] = CalculateRK4(h, t, *states[i])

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


