# -*- coding: utf-8 -*-
"""
Created on Thu Apr 11 21:33:29 2024

@author: 22925
"""

import pybamm
import numpy as np
import os
import matplotlib.pyplot as plt
import Parameters_test

parameter_values= pybamm.ParameterValues(Parameters_test.get_parameter_values())

geometry = pybamm.battery_geometry()
parameter_values.process_geometry(geometry)

submesh_types = {
    "negative electrode": pybamm.Uniform1DSubMesh,
    "separator": pybamm.Uniform1DSubMesh,
    "positive electrode": pybamm.Uniform1DSubMesh,
    "negative particle": pybamm.Exponential1DSubMesh,
    "positive particle": pybamm.Chebyshev1DSubMesh,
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


#set up
macroscale = ["negative electrode", "separator", "positive electrode"]
x_var = pybamm.SpatialVariable("x", domain=macroscale)
r_var = pybamm.SpatialVariable("r", domain=["negative particle"])

# Discretise
x_disc = disc.process_symbol(x_var)
r_disc = disc.process_symbol(r_var)
print(f"x_disc is a {type(x_disc)}")
print(f"r_disc is a {type(r_disc)}")

# Evaluate
x = x_disc.evaluate()
r = r_disc.evaluate()

f, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))

ax1.plot(x, "*")
ax1.set_xlabel("index")
ax1.set_ylabel(r"$x$")

ax2.plot(r, "*")
ax2.set_xlabel("index")
ax2.set_ylabel(r"$r$")

plt.tight_layout()
plt.show()
#%%
import numpy as np

def create_equal_volume_mesh(num_shells, r_max):
    """
    创建一个按等体积法划分的径向网格。
    
    参数:
    - num_shells: 球壳的数量
    - r_max: 颗粒的最大半径
    
    返回值:
    - r: 包含所有球壳分隔点的半径数组
    """
    # 每个球壳占据的体积比例
    volume_fraction = 1 / num_shells
    
    # 初始化半径数组，包含初始半径0
    r = np.zeros(num_shells + 1)
    
    for i in range(1, num_shells + 1):
        # 根据体积比例递增计算每个球壳的外径
        r[i] = np.cbrt(3 * i * volume_fraction / (4 * np.pi) + r[0]**3)
        
    # 确保最外层半径等于r_max
    r = r * (r_max / r[-1])
    
    return r

# 示例：创建一个包含5个等体积球壳的网格，最大半径为1
num_shells = 5
r_max = 1
r_mesh = create_equal_volume_mesh(num_shells, r_max)

print("径向网格点:", r_mesh)









