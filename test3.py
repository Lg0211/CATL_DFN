# -*- coding: utf-8 -*-
"""
Created on Thu Apr 11 22:48:11 2024

@author: 22925
"""

import pybamm
import numpy as np
import os
import matplotlib.pyplot as plt
import Parameters_test

parameter_values = pybamm.ParameterValues(Parameters_test.get_parameter_values())

geometry = pybamm.battery_geometry()
parameter_values.process_geometry(geometry)

# 更新negative particle网格类型为Exponential1DSubMesh
lims = {"x_n": {"min": 0, "max": 1}}
npts = {"x_n": 20}
submesh_types = {
    "negative electrode": pybamm.Uniform1DSubMesh,
    "separator": pybamm.Uniform1DSubMesh,
    "positive electrode": pybamm.Uniform1DSubMesh,
    "negative particle": pybamm.Exponential1DSubMesh(lims,npts),
    "positive particle": pybamm.Exponential1DSubMesh(lims,npts),
    "current collector": pybamm.SubMesh0D,
}

var = pybamm.standard_spatial_vars
var_pts = {var.x_n: 20, var.x_s: 15, var.x_p: 20, var.r_n: 20, var.r_p: 20}

mesh = pybamm.Mesh(geometry, submesh_types, var_pts)


spatial_methods = {
    "macroscale": pybamm.FiniteVolume(),
    "negative particle": pybamm.FiniteVolume(),
    "positive particle": pybamm.FiniteVolume(),
}

disc = pybamm.Discretisation(mesh, spatial_methods)