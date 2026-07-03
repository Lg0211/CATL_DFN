# -*- coding: utf-8 -*-
"""
Created on Tue Mar  5 22:38:25 2024

@author: 22925
"""
import pybamm
import numpy as np
import Parameters_test
import matplotlib.pyplot as plt
from matplotlib.pyplot import MultipleLocator
import pandas as pd

#%%
list0 = [0.1, 1, 3, 5]
#%%
V = {"0.1C": pd.read_excel("A:/Code/ACES/Pybamm/DFN/U/U_0.1C.xlsx"),
     "0.3C": pd.read_excel("A:/Code/ACES/Pybamm/DFN/U/U_0.3C.xlsx"),
     "1C": pd.read_excel("A:/Code/ACES/Pybamm/DFN/U/U_1C.xlsx"),
     "2C": pd.read_excel("A:/Code/ACES/Pybamm/DFN/U/U_2C.xlsx"),
     "3C": pd.read_excel("A:/Code/ACES/Pybamm/DFN/U/U_3C.xlsx"),
     "5C": pd.read_excel("A:/Code/ACES/Pybamm/DFN/U/U_5C.xlsx")}

T = {"0.1C": pd.read_excel("A:/Code/ACES/Pybamm/DFN/T/T_0.1C.xlsx"),
     "1C": pd.read_excel("A:/Code/ACES/Pybamm/DFN/T/T_1C.xlsx"),
     "3C": pd.read_excel("A:/Code/ACES/Pybamm/DFN/T/T_3C.xlsx"),
     "5C": pd.read_excel("A:/Code/ACES/Pybamm/DFN/T/T_5C.xlsx")}
#T["0.3C"]=pd.read_excel("A:/Code/ACES/Pybamm/DFN/T/T_0.3C.xlsx")
#T["2C"]=pd.read_excel("A:/Code/ACES/Pybamm/DFN/T/T_2C.xlsx")

Current = {"0.1C": 0.3991,
           "0.3C": 1.1988,
           "1C": 3.998,
           "2C": 7.996,
           "3C": 11.995,
           "5C": 19.994
           }
temperature_int = {"0.1C": 298.60699,
                   "0.3C": 1.1988,
                   "1C": 298.69822,
                   "2C": 7.996,
                   "3C": 298.86539,
                   "5C": 298.87128
                   }
t_step = {"0.1C": 2000,
          "1C": 730,
          "3C": 2600,
          "5C": 7800,
          }
time_max = {"0.1C": 38000,
            "1C": 3650,
            "3C": 1300,
            "5C": 780,
            }

#%%
#model = pybamm.lithium_ion.DFN()
model = pybamm.lithium_ion.DFN(options={"thermal": "lumped"})
parameter_values = pybamm.ParameterValues(Parameters_test.get_parameter_values())
#model.variables.search("temperature")
#solver.dt_max=0.01
#var= pybamm.standard_spatial_vars
var_pts = {"x_n": 20,
           "x_s": 15,
           "x_p": 20,
           "r_n": 20,
           "r_p": 20}
#%%
solutions = {}
for C_rate in list0:
    solver = pybamm.CasadiSolver(mode="safe", atol=1e-6, rtol=1e-3)
    index = str(C_rate) + "C"
    parameter_values["Current function [A]"] = Current[index]
    parameter_values["Initial temperature [K]"] = temperature_int[index]
    parameter_values["Ambient temperature [K]"] = temperature_int[index]
    sim = pybamm.Simulation(model, parameter_values=parameter_values, solver=solver, var_pts=var_pts)
    t_eval = np.linspace(0, time_max[index], t_step[index])
    solution = sim.solve(t_eval)
    solutions[index] = solution
    print(index + "放电完成")
#%%
a = pybamm.dynamic_plot(
    solutions["3C"],
    [
        "Positive electrode temperature [K]",
        "Cell temperature [K]",
        "Negative particle stoichiometry",
        "Positive particle stoichiometry",
        "Positive particle surface concentration [mol.m-3]",
        "Negative particle surface concentration [mol.m-3]",
        "Negative electrode potential [V]",
        "Positive electrode potential [V]",
        "Electrolyte potential [V]",
        "Negative electrode interfacial current density [A.m-2]",
        "Positive electrode interfacial current density [A.m-2]",
        "Positive particle surface concentration [mol.m-3]",
        ["Battery open-circuit voltage [V]", "Battery voltage [V]"],
    ],
)
#%%
blue = (0, 0, 255)
black = (0, 0, 0)
red = (219, 0, 0)
black = tuple([x / 255.0 for x in black])
red = tuple([x / 255.0 for x in red])
blue = tuple([x / 255.0 for x in blue])
colors = {"0.1C": black,
          "1C": red,
          "3C": blue,
          "5C": "gray"}

plt.figure(figsize=(10, 8), dpi=100)
for C_rate in list0:
    index = str(C_rate) + "C"
    dcap = solutions[index]["Discharge capacity [A.h]"].data
    voltage = solutions[index]["Terminal voltage [V]"].data
    dcap1 = V[index]["时间(s)"] / 3600 * Current[index]
    voltage1 = V[index]["电压(V)"]
    label0 = index + "_PyBaMM"
    label1 = index + "_real"
    plt.plot(dcap, voltage, linewidth=1.8, label=label0, color=colors[index])
    indices = range(0, len(dcap1), 10)  # 每隔10个点的索引
    plt.scatter(dcap1[indices], voltage1[indices], color=colors[index], marker='s', label=label1)
#plt.plot(dcap1, voltage1, marker='s' ,label=labels[1],color=colors[0])

plt.tick_params(axis="both", which="major", direction="in", width=1.5, length=5)  #设置主副刻度大小
plt.tick_params(axis="both", which="minor", direction="in", width=1.5, length=3)
plt.minorticks_on()  #显示副标题
plt.gca().xaxis.set_minor_locator(MultipleLocator(.25))  #x轴主副刻度间距
plt.gca().xaxis.set_major_locator(MultipleLocator(.5))
plt.legend(fontsize=14, frameon=False, prop={'family': 'Times New Roman', 'size': 16})
plt.xlabel("Discharge Capacity [A.h]", fontsize=24, fontproperties="Times New Roman")
plt.ylabel("Cell Voltage [V]", fontsize=24, fontproperties="Times New Roman")
plt.tick_params(axis='x', labelsize=20)
plt.tick_params(axis='y', labelsize=20)
#%%
plt.figure(figsize=(10, 8), dpi=100)
for C_rate in list0:
    index = str(C_rate) + "C"
    dcap = solutions[index]["Discharge capacity [A.h]"].data
    temperature0 = solutions[index]["Cell temperature [K]"].data
    temperature1 = temperature0[0, :] - 273.15
    dcap1 = T[index]["时间(s)"] / 3600 * Current[index]
    temperature = T[index]["温度(T)"]
    label0 = index + "_PyBaMM"
    label1 = index + "_real"
    plt.plot(dcap, temperature1, linewidth=1.8, label=label0, color=colors[index])
    indices = range(0, len(dcap1), 10)  # 每隔10个点的索引
    plt.scatter(dcap1[indices], temperature[indices], color=colors[index], marker='s', label=label1)
    #plt.plot(dcap1, voltage1, marker='s' ,label=labels[1],color=colors[0])

plt.tick_params(axis="both", which="major", direction="in", width=1.5, length=5)  #设置主副刻度大小
plt.tick_params(axis="both", which="minor", direction="in", width=1.5, length=3)
plt.minorticks_on()  #显示副标题
plt.gca().xaxis.set_minor_locator(MultipleLocator(.25))  #x轴主副刻度间距
plt.gca().xaxis.set_major_locator(MultipleLocator(.5))
plt.legend(fontsize=14, frameon=False, prop={'family': 'Times New Roman', 'size': 16})
plt.xlabel("Discharge Capacity [A.h]", fontsize=24, fontproperties="Times New Roman")
plt.ylabel("Temperature [℃]", fontsize=24, fontproperties="Times New Roman")
plt.tick_params(axis='x', labelsize=20)
plt.tick_params(axis='y', labelsize=20)
