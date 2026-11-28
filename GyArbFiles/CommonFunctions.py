import numpy as np
import sympy as sp

# constants
g = sp.Symbol('g')
m_1, m_2= sp.symbols('m_1 m_2')
l_1, l_2= sp.symbols('l_1 l_2')

symbolkeysDP = [g, m_1, m_2, l_1, l_2]
symbolkeysSP = [g, m_1, l_1]


# finds the functions for the angular acceleration of both angles and the total mechanical energy
def DeriveFunctionsDP(sv):
    svd = dict(zip(symbolkeysDP, sv))
    t = sp.Symbol('t') # time

    x0 = sp.Function('x0')(t)   # theta
    x1 = x0.diff(t)             # theta prime

    X0 = sp.Function('X0')(t)
    X1 = sp.Function('X1')(t)   # replacement function, magic trick
    X2 = sp.Symbol('X2')

    y0 = sp.Function('y0')(t)   # phi
    y1 = y0.diff(t)             # phi prime

    Y0 = sp.Function('Y0')(t)
    Y1 = sp.Function('Y1')(t)   # also magic tricks
    Y2 = sp.Symbol('Y2')

    # Kinetic energy E_k = mv^2/2
    E_k1 = m_1 * l_1 * l_1 * x1 * x1 / 2
    E_k2 = m_2 * (x1 * x1 * l_1 * l_1 + y1 * y1 * l_2 * l_2 + 2 * x1 * y1 * l_2 * l_1 * sp.cos(y0 - x0)) / 2

    # Potential energy E_p = mgh
    E_p1 = m_1 * g * l_1 * (1 - sp.cos(x0))
    E_p2 = m_2 * g * (l_1 * (1 - sp.cos(x0)) + l_2 * (1 - sp.cos(y0)))

    # Langangian
    T = E_k1 + E_k2     # sum of E_k
    V = E_p1 + E_p2     # sum of E_p
    L = T - V           # the lagrangian
    E_m = T + V         # sum of all energy

    # with respect to theta
    x_expr = (L.diff(x1).diff(t) - L.diff(x0))
    x_expr = x_expr.subs([(x0.diff(t), X1), (y0.diff(t), Y1), (X1.diff(t), X2), (Y1.diff(t), Y2), (x0, X0), (y0, Y0)])

    # with respect to phi
    y_expr = (L.diff(y1).diff(t) - L.diff(y0))
    y_expr = y_expr.subs([(x0.diff(t), X1), (y0.diff(t), Y1), (X1.diff(t), X2), (Y1.diff(t), Y2), (x0, X0), (y0, Y0)])

    # replacing symbols
    E_m = E_m.subs({x0:X0, x1:X1, y0:Y0, y1:Y1})

    # solve and convert to list
    eqx = sp.Eq(x_expr,0)    # x_expr = 0
    eqy = sp.Eq(y_expr, 0)   # y_expr = 0
    sol_dict = sp.solve([eqx, eqy], X2, Y2) # solve for x'' and y''

    # Finished functions!!!
    X2 = sp.simplify(sol_dict[X2].subs(svd))
    Y2 = sp.simplify(sol_dict[Y2].subs(svd))

    E_m = sp.simplify(E_m.subs(svd))

    return E_m, X0, Y0, X1, Y1, X2, Y2


# same but for a single pendulum
def DeriveFunctionsSP(sv):
    svd = dict(zip(symbolkeysSP, sv))
    t = sp.Symbol('t') # time

    x0 = sp.Function('x0')(t)   # theta
    x1 = x0.diff(t)             # theta prime

    X0 = sp.Function('X0')(t)
    X1 = sp.Function('X1')(t)   # replacement function, magic trick
    X2 = sp.Symbol('X2')

    # Kinetic energy E_k = mv^2/2
    E_k1 = m_1 * l_1 * l_1 * x1 * x1 / 2

    # Potential energy E_p = mgh
    E_p1 = m_1 * g * l_1 * (1-sp.cos(x0))

    # Langangian
    T = E_k1     # sum of E_k
    V = E_p1     # sum of E_p
    L = T - V           # the lagrangian
    E_m = T + V         # sum of all energy

    # with respect to theta
    x_expr = (L.diff(x1).diff(t) - L.diff(x0))
    x_expr = x_expr.subs([(x0.diff(t), X1), (X1.diff(t), X2), (x0, X0)])

    # replacing symbols
    E_m = E_m.subs({x0:X0, x1:X1})

    # solve and convert to list
    eqx = sp.Eq(x_expr,0)    # x_expr = 0
    sol_dict = sp.solve([eqx], X2) # solve for x'' and y''
    # sol_keys = list(sol_dict.keys())      # probably not nessecary
    sol_vals = list(sol_dict.values())

    # Finished functions!!!
    X2 = sp.simplify(sol_dict[X2].subs(svd))

    E_m = sp.simplify(E_m.subs(svd))

    return E_m, X0, X1, X2
