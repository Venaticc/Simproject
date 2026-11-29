import math as m
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
import time
import matplotlib.animation as animation
# NEEDS PILLOW!!!

import CommonFunctions as cf

timestamp = time.time()

h = 0.001
skip_size = 50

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


def QuickDPRK4(h, t_start, t_end, angleX, angleY, omegaX, omegaY):
    # Skips saving angular velocities

    num_steps = int((t_end - t_start) / h)
    t = t_start

    states = np.zeros((num_steps + 1, 4))
    states[0] = np.array([angleX, angleY, omegaX, omegaY])

    for i in np.arange(num_steps):
        states[i + 1] = CalculateDPRK4(h, t, *states[i])
        t += h

    states = states.T

    return np.linspace(t_start, t_end, num_steps + 1, endpoint=True), states[0], states[1]


t_array, anX_sim, anY_sim = QuickDPRK4(h, 0, 50, m.pi/2, m.pi, 0, 0)


anim_h = h*skip_size

l_1 = symbolvalues[-2]
l_2 = symbolvalues[-1]
l_sum = l_1 + l_2

fig = plt.figure(figsize=(6, 5))
ax = fig.add_subplot(autoscale_on=False, xlim=(-l_sum, l_sum), ylim=(-l_sum, l_sum))
ax.set_aspect('equal')
ax.grid()

line, = ax.plot([], [], 'o-', lw=2)
trace, = ax.plot([], [], '-', lw=1, ms=2)
time_template = 'time = %.1fs'
time_text = ax.text(0.05, 0.9, '', transform=ax.transAxes)

F1 = list(anX_sim)[::skip_size]

F2 = ([], [])

x1_data = l_1 * np.sin(F1)

y1_data = -l_1 * np.cos(F1)

f3 = list(anY_sim)[::skip_size]
f4 = ([], [])
x2_data = l_2 * np.sin(f3) + x1_data
y2_data = -l_2 * np.cos(f3) + y1_data

t_anim = t_array[::skip_size]

def animate(i):
    thisx = [0, x1_data[i], x2_data[i]]
    thisy = [0, y1_data[i], y2_data[i]]

    history_x = x2_data[:i+1]
    history_y = y2_data[:i+1]
    line.set_data(thisx, thisy)
    trace.set_data(history_x, history_y)
    time_text.set_text(time_template % (t_anim[i]))
    return line, trace, time_text


ani = animation.FuncAnimation(
    fig, animate, len(t_anim), interval=anim_h * len(t_anim), blit=True)
if 0: ani.save("animation.gif", writer='pillow', fps=round(1/anim_h), dpi=100)
plt.show()
