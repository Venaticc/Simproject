import math as m
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt

import CommonFunctions as cf

# assign values to constants
symbolvalues = [9.82,   # g
                10, 2,  # m_1 m_2
                3,  4]  # l_1 l_2

# creates the functions
E_m, X0, Y0, X1, Y1, X2, Y2 = cf.DeriveFunctionsDP(symbolvalues)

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

X2lambda = sp.lambdify((X0, Y0, X1, Y1), X2)

Y2lambda = sp.lambdify((X0, Y0, X1, Y1), Y2)

E_mlambda = sp.lambdify((X0, Y0, X1, Y1), E_m)

def CalculateDPESM(h, t, angleX, angleY, omegaX, omegaY):
    anX = angleX + omegaX*h
    anY = angleY + omegaY*h

    omX = omegaX + h*X2lambda(angleX, angleY, omegaX, omegaY)
    omY = omegaY + h*Y2lambda(angleX, angleY, omegaX, omegaY)

    return anX, anY, omX, omY


def SimulateDPESM(h, t_start, t_end, angleX, angleY, omegaX, omegaY):
    num_steps = int((t_end - t_start)/h)
    t = t_start

    states = np.zeros((num_steps + 1, 4))
    states[0] = np.array([angleX, angleY, omegaX, omegaY])

    energy_array = np.zeros(num_steps + 1)
    energy_array[0] = E_mlambda(angleX, angleY, omegaX, omegaY)

    for i in np.arange(num_steps):
        states[i + 1] = CalculateDPESM(h, t, *states[i])

        t = t + h

        energy_array[i + 1] = E_mlambda(*states[i + 1])

    t_array = np.linspace(t_start, t_end, num_steps + 1, endpoint=True)

    return t_array, energy_array, *states.T

t_array, E_m_array, anX_sim, anY_sim, omX_sim, omY_sim = SimulateDPESM(0.001, 0, 20, m.pi, 2, 0, 0)

plt.plot(t_array, anX_sim, '-b')
plt.plot(t_array, anY_sim, '-r')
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
print(omY_sim)