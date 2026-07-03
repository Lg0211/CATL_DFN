# -*- coding: utf-8 -*-
"""
Created on Mon Mar  4 15:05:30 2024

@author: 22925
"""
#%%
import pybamm
import numpy as np
#from Chen2020 import graphite_LGM50_ocp_Chen2020 as gr
import os

model = pybamm.lithium_ion.DFN()
#%%
model.print_parameter_info()



#print(parameter_values["Ambient temperature [K]"])


#%%
print(parameter_values["Maximum concentration in negative electrode [mol.m-3]"])
#%%
parameter_values.update({"Maximum concentration in negative electrode [mol.m-3]": 1},check_already_exists=False)
parameter_values.process_model(model)



print(model.variables["Maximum concentration in positive electrode [mol.m-3]"])


#%%
pybamm.set_logging_level("INFO")

# load model
model = pybamm.lithium_ion.DFN()
# create geometry

model.print_parameter_info()

#print(pybamm.PARAMETER_PATH)

chemistry = pybamm.parameter_sets.Chen2020
#%%
#print(parameter_values)
print(model.variables["Positive electrode stoichiometry"])
print(model.variables["Negative electrode stoichiometry"])
#model.print_parameter_info()

#{k: v for k, v in parameter_values.items() if k in model.get_parameter_info()}

#parameter_values.search("stoichiometry")