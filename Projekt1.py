import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import root_scalar
import sympy as sp
# Parametervärden från tabell 1
R_fi = 1.76e-4
R_fo = 1.76e-4
h_s = 356
h_t = 356
k_w = 60
c = 0.389
S_t = 0.016
K_1 = 0.249
n_1 = 2.207

# Övriga givna värden
Q = 801368
Tm = 29.6
Ds = 1.219
A_ex = 64.15
delta_P = 49080

# Funktion och derivata
def f(d):
    return Q/Tm*(d/(Ds*h_t) + d*R_fi/Ds + d*np.log(d/Ds)/(2*k_w) + R_fo + 1/h_s) - A_ex

def f_prim(d):
    return Q/Tm*(1/(Ds*h_t) + R_fi/Ds + (np.log(d/Ds)+1)/(2*k_w))

# Newtons metod
def newton(d):
    x_ny = d - f(d)/f_prim(d)
    return x_ny

# Startgissning
x = 0.007
stopp = 1E-8
iter_max = 1000
iter = 0

def loop(stopp, x, iter_max, iter):
    x_old = x
    x_new = newton(x_old)
    matris = [x_old, x_new]
    while abs(x_new - x_old) >= stopp and iter < iter_max:
        iter = iter + 1
        x_old = x_new
        x_new = newton(x_old)

        print("Gissning", iter, ": ", x_new)
        matris.append(x_new)

    return matris

gissningar = loop(stopp, x, iter_max,iter)
print("Slutgissning: ", gissningar[-1])
root = root_scalar(f, x0=x, fprime=f_prim, method='newton', xtol=stopp)
print("Scipy newton: ", root.root)

fel = []

for i in range(len(gissningar)-1):
    fel_e = abs(gissningar[i+1]-gissningar[i])
    fel.append(fel_e)

for j in range(1, len(fel)-1):
    p = np.log(fel[j+1]/fel[j]) / np.log(fel[j]/fel[j-1])
    print("P: ",p)

steglängd_x = np.linspace(0.00001, 1,1000)
y = f(steglängd_x)

noll = np.linspace(0, 0,1000)
plt.plot(steglängd_x,y)
plt.plot(steglängd_x,noll)
plt.xlabel('d [m]')
plt.ylabel('f(d)')
plt.title('plot')
plt.show()

print("Brentq d:", root_scalar(f, bracket=[0.007, 0.1], method='brentq', xtol=stopp).root)
print("Bisect d:", root_scalar(f, bracket=[0.007, 0.1], method='bisect', xtol=stopp).root)

print("Brentq d:", root_scalar(f, bracket=[0.02, 0.1], method='brentq', xtol=stopp).root)
print("Bisect d:", root_scalar(f, bracket=[0.02, 0.1], method='bisect', xtol=stopp).root)
#Beräkan Jacobianen
def sp_jacobian():
    d, Ds, Q, Tm, h_t, h_s, R_fi, R_fo, k_w, K_1, n_1, c, S_t, delta_P = sp.symbols('d Ds Q Tm h_t h_s R_fi R_fo k_w K_1 n_1 c S_t delta_P')
    f1_test = Q/Tm * (d/(Ds*h_t)+ d*R_fi/Ds+ d*sp.log(d/Ds)/(2*k_w)+ R_fo+ 1/h_s) - sp.pi*K_1*(Ds**n_1)/(d**(n_1-1))
    f2_test = c/(Ds**2 * (S_t - d)**2) - delta_P
    f = sp.Matrix([f1_test, f2_test])
    J = f.jacobian([d, Ds])
    sp.pprint(J[0])
    print("")
    sp.pprint(J[1])
    print("")
    sp.pprint(J[2])
    print("")
    sp.pprint(J[3])
    print("")

sp_jacobian()

def function(d, Ds):
    f1 = Q/Tm * (d/(Ds*h_t)+ d*R_fi/Ds+ d*np.log(d/Ds)/(2*k_w)+ R_fo+ 1/h_s) - np.pi*K_1*(Ds**n_1)/(d**(n_1-1))
    f2 = c/(Ds**2 * (S_t - d)**2) - delta_P
    return np.array([f1,f2])

def Jacobian(d, Ds):
    f1_dd = (Q/Tm*(1/(Ds*h_t) + R_fi/Ds + (np.log(d/Ds) + 1)/(2*k_w))+ np.pi*K_1*(n_1 - 1)*Ds**n_1/d**n_1)
    f1_dDs = (Q/Tm*(-d/(Ds**2*h_t) - d/(2*k_w*Ds) - d*R_fi/Ds**2)- np.pi*K_1*n_1*Ds**(n_1 - 1)/d**(n_1 - 1))
    f2_dd = 2*c/(Ds**2*(S_t - d)**3)
    f2_dDs = -2*c/(Ds**3*(S_t - d)**2)
    return np.array([[f1_dd, f1_dDs],[f2_dd, f2_dDs]])

x = np.array([0.015,0.8])
hnorm = 1
hnorm_list = []

while hnorm > stopp:
    h = np.linalg.solve(Jacobian(x[0], x[1]), function(x[0], x[1]))
    x = x - h
    hnorm = np.linalg.norm(h)
    hnorm_list.append(hnorm)
    print("d: ",x[0], "Ds: ",x[1])

for j in range(1, len(hnorm_list)-1):
    p = np.log(hnorm_list[j+1]/hnorm_list[j]) / np.log(hnorm_list[j]/hnorm_list[j-1])
    print("p:", p)
