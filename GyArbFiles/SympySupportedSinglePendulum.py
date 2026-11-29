import math as m
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt

import CommonFunctions as cf

# assign values to constants
# assign values to constants
symbolvalues = [9.82,   # g
                10,     # m_1
                3]      # l_1

def EnergyErrorSTD(energy_array, sigma_width = 5, res = 100):
    mean = np.mean(energy_array)
    stdev = np.std(energy_array,ddof=0)
    if sigma_width == 0:
        return mean, stdev
    resolution = np.linspace(mean - sigma_width * stdev, mean + sigma_width * stdev, res)
    pdf = lambda x: m.exp(-((x-mean)**2/(2*stdev*stdev)))/(m.sqrt(2*m.pi)*stdev)
    pdf_map = list(map(pdf,resolution))
    return resolution, pdf_map, mean, stdev

def EnergyDeviation(energy_array):
    zeroed_array = energy_array - energy_array[0]
    zeroed_array *= zeroed_array
    return zeroed_array, np.sum(zeroed_array)

# creates the functions
E_m, X0, X1, X2 = cf.DeriveFunctionsSP(symbolvalues)

print(E_m, X0, X1, X2)

X2lambda = sp.lambdify((X0, X1), X2)

E_mlambda = sp.lambdify((X0, X1), E_m)

def CalculateSPESM(h, t, angleX, omegaX):

    omegaX = omegaX + h*X2lambda(angleX, omegaX)

    angleX = angleX + omegaX*h

    return angleX, omegaX


def SimulateSPESM(h, t_start, t_end, angleX, omegaX):
    num_steps = int((t_end - t_start)/h)
    t = t_start

    states = np.zeros((num_steps + 1, 2))
    states[0] = np.array([angleX, omegaX])

    energy_array = np.zeros(num_steps + 1)
    energy_array[0] = E_mlambda(angleX, omegaX)

    for i in np.arange(num_steps):
        states[i + 1] = CalculateSPESM(h, t, *states[i])
        print(states[i + 1])

        t = t + h

        energy_array[i + 1] = E_mlambda(*states[i + 1])

    t_array = np.linspace(t_start, t_end, num_steps + 1, endpoint=True)

    return t_array, energy_array, *states.T

t_array, E_m_array, anX_sim, omX_sim = SimulateSPESM(0.01, 0, 20, 2, 0)

plt.plot(t_array, anX_sim, '-b')
plt.show()

res, pdf_array, mean, stdev = EnergyErrorSTD(E_m_array)
print(mean, stdev)

plt.plot(res, pdf_array)
plt.show()

Edsq_array, E_dev = EnergyDeviation(E_m_array)
print(E_dev)

plt.plot(t_array, Edsq_array)
plt.show()

plt.plot(t_array, E_m_array, 'g-')
plt.show()
print(E_m_array)
print(omX_sim)