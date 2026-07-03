# -*- coding: utf-8 -*-
"""
Created on Mon Mar 18 16:32:40 2024

@author: 22925
"""

import pybamm
import os  



model = pybamm.lithium_ion.DFN()

chemistry = pybamm.parameter_sets.Chen2020

params = pybamm.ParameterValues(chemistry)

params.search("capacity")
params["Nominal cell capacity [A.h]"]=3
params.search("current")
params["Current function [A]"]=3
sim = pybamm.Simulation(model, parameter_values=params)
#%%

sim.solve([0, 3600])
#sim.plot()

params["Current function [A]"] = 6

new_sim = pybamm.Simulation(model, parameter_values=params)
new_sim.solve([0, 3600])
new_sim.plot()

sols= [sim.solution, new_sim.solution]
labels=["1C", "2C"]
#pybamm.dynamic_plot(sols, labels=labels)

import matplotlib.pyplot as plt

fig, ax = plt.subplots()
for solution, label in zip(sols, labels):
    dcap = solution["Discharge capacity [A.h]"].data
    voltage = solution["Terminal voltage [V]"].data
    ax.plot(dcap, voltage, label=label)
ax.set_xlabel("Discharge capacity [Ah]")    
ax.set_ylabel("Voltage [V]")
ax.legend()