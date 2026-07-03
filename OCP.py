# -*- coding: utf-8 -*-
"""
Created on Tue Mar 19 11:26:42 2024

@author: 22925
"""

import numpy as np
import matplotlib.pyplot as plt


sto=np.linspace(0, 1, 1000)
u_eq1 =(
    -8020.81494*(sto**9)
    +39786.59811*(sto**8)
    -86102.41163*(sto**7)
    +106677.76244*(sto**6)
    -83401.82681*(sto**5)
    +42680.6344*(sto**4)
    -14297.87593*(sto**3)
    +3024.41277*(sto**2)
    -368.92449*sto
    -8852.55398
    +8876.89729*np.exp(-6395198*(sto**255))
) 

u_eq2=(
     0.16576
    +0.84157*np.exp(-61.25108*sto)
    +0.39197*np.exp(-500.38943*sto)
    -np.exp(2.81471*sto-4.91298)
    -0.02689*np.arctan(25.59*sto-4.099)
    -0.00717*np.arctan(32.49*sto-15.74)
    )

c_s=np.linspace(200, 2200, 1000)
num=(0.37396
     +8.94711e-5*c_s
     -6.56778e-7*c_s**2 
     +6.18161e-10*c_s**3
     -1.72576e-13*c_s**4        
    )
#%%
def sigmal_int1(x):
    y=0.0098+0.00254*x-2.29036e-6*x**2+8.00916e-10*x**3-1.077e-13*x**4
    return y
print(sigmal_int1(2200))
#%%
x=np.linspace(0, 2200, 1000)
y=3.55476e-10+2.4037e-13*x-2.23266e-16*(x**2)+3.11389e-20*(x**3)
y1=0.0098+0.00254*x-2.29036e-6*x**2+8.00916e-10*x**3-1.077e-13*x**4
fig, ax = plt.subplots()
ax.plot(sto, u_eq2)
ax.set_xlabel("sto")    
ax.set_ylabel("OCP")
#%%
A={ "0.1C":0.3991,
    "0.3C":1.1988,
    "1C":3.998,
    "2C":7.996,
    "3C":11.995,
    "5C":19.994
   }
print(A["1C"])
