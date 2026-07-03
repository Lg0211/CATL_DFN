# -*- coding: utf-8 -*-
"""
Created on Tue Mar  5 18:47:45 2024

@author: 22925
"""
import pybamm
import Parameters
import matplotlib.pyplot as plt

#%%
pulse_resistance_ohm = 0.03
discharge_duration = "0.001 seconds"
rest_duration = "0.001 seconds"
initial_rest_duration = "0.005 second"
max_cycles = 10
experiment_period = "0.00005 second"
lower_voltage_cutoff = "0 V"#2.8V
constant_resistance_duration = "10000 seconds"
constant_resistance_period = "0.005 second"

#%%
#model = pybamm.lithium_ion.DFN()
model = pybamm.lithium_ion.DFN(options={"thermal": "lumped"})
parameter_values = pybamm.ParameterValues(Parameters.get_parameter_values())
#model.variables.search("temperature")

#solver.dt_max=0.01
#var= pybamm.standard_spatial_vars
var_pts = {"x_n": 20,
           "x_s": 15,
           "x_p": 20,
           "r_n": 20,
           "r_p": 20}
#%%
solver = pybamm.IDAKLUSolver(atol=1e-6, rtol=1e-6,options={"max_step": 0.005})
discharge_step = pybamm.step.resistance(
    pulse_resistance_ohm,
    duration=discharge_duration,
    termination=lower_voltage_cutoff,
)
initial_rest_step = pybamm.step.rest(duration=initial_rest_duration)
rest_step = pybamm.step.rest(duration=rest_duration)
experiment = pybamm.Experiment(
    [initial_rest_step] + [(discharge_step, rest_step)] * max_cycles,
    period=experiment_period,
)
sim = pybamm.Simulation(
    model,
    experiment=experiment,
    parameter_values=parameter_values,
    solver=solver,
    var_pts=var_pts,
)
solution = sim.solve()
solutions = {"PWM": solution}
print("PWM discharge-rest experiment completed")

constant_discharge_step = pybamm.step.resistance(
    pulse_resistance_ohm,
    duration=constant_resistance_duration,
    termination=lower_voltage_cutoff,
)
constant_resistance_experiment = pybamm.Experiment(
    [initial_rest_step, constant_discharge_step],
    period=constant_resistance_period,
)
constant_resistance_sim = pybamm.Simulation(
    model,
    experiment=constant_resistance_experiment,
    parameter_values=parameter_values,
    solver=solver,
    var_pts=var_pts,
)
constant_resistance_solution = constant_resistance_sim.solve()
solutions["Constant_R"] = constant_resistance_solution
print("Constant resistance discharge experiment completed")
#%%
a = pybamm.dynamic_plot(
    solution,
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
time = solution["Time [s]"].data
voltage = solution["Terminal voltage [V]"].data
current = solution["Current [A]"].data
temperature = solution["Cell temperature [K]"].data[0, :] - 273.15
constant_time = constant_resistance_solution["Time [s]"].data
constant_voltage = constant_resistance_solution["Terminal voltage [V]"].data
constant_current = constant_resistance_solution["Current [A]"].data
constant_temperature = constant_resistance_solution["Cell temperature [K]"].data[0, :] - 273.15

fig, ax_voltage = plt.subplots(figsize=(12, 8), dpi=100)
ax_current = ax_voltage.twinx()
ax_temperature = ax_voltage.twinx()
ax_temperature.spines["right"].set_position(("axes", 1.18))

line_voltage, = ax_voltage.plot(time, voltage, linewidth=1.8, color="tab:blue", label="PWM Voltage")
line_current, = ax_current.plot(time, current, linewidth=1.2, color="tab:red", label="PWM Current")
line_temperature, = ax_temperature.plot(
    time,
    temperature,
    linewidth=1.8,
    color="tab:green",
    label="PWM Temperature",
)

ax_voltage.set_xlabel("Time [s]", fontsize=24, fontproperties="Times New Roman")
ax_voltage.set_ylabel("Cell Voltage [V]", fontsize=24, fontproperties="Times New Roman")
ax_current.set_ylabel("Current [A]", fontsize=24, fontproperties="Times New Roman")
ax_temperature.set_ylabel("Temperature [C]", fontsize=24, fontproperties="Times New Roman")

ax_voltage.tick_params(axis="both", which="major", direction="in", width=1.5, length=5, labelsize=20)
ax_voltage.tick_params(axis="both", which="minor", direction="in", width=1.5, length=3)
ax_current.tick_params(axis="y", which="major", direction="in", width=1.5, length=5, labelsize=20)
ax_temperature.tick_params(axis="y", which="major", direction="in", width=1.5, length=5, labelsize=20)
ax_voltage.minorticks_on()
ax_current.minorticks_on()
ax_temperature.minorticks_on()

ax_voltage.yaxis.label.set_color(line_voltage.get_color())
ax_current.yaxis.label.set_color(line_current.get_color())
ax_temperature.yaxis.label.set_color(line_temperature.get_color())
ax_voltage.tick_params(axis="y", colors=line_voltage.get_color())
ax_current.tick_params(axis="y", colors=line_current.get_color())
ax_temperature.tick_params(axis="y", colors=line_temperature.get_color())
ax_temperature.ticklabel_format(axis="y", style="plain", useOffset=False)

lines = [line_voltage, line_current, line_temperature]
labels = [line.get_label() for line in lines]
ax_voltage.legend(
    lines,
    labels,
    fontsize=14,
    frameon=False,
    prop={'family': 'Times New Roman', 'size': 16},
    loc="lower center",
    bbox_to_anchor=(0.5, 1.02),
    ncol=3,
    borderaxespad=0,
)
fig.subplots_adjust(left=0.12, right=0.74, bottom=0.12, top=0.84)

fig_constant, ax_constant_voltage = plt.subplots(figsize=(12, 8), dpi=100)
ax_constant_current = ax_constant_voltage.twinx()
ax_constant_temperature = ax_constant_voltage.twinx()
ax_constant_temperature.spines["right"].set_position(("axes", 1.18))

line_constant_voltage, = ax_constant_voltage.plot(
    constant_time,
    constant_voltage,
    linewidth=1.8,
    color="tab:blue",
    label="Constant R Voltage",
)
line_constant_current, = ax_constant_current.plot(
    constant_time,
    constant_current,
    linewidth=1.2,
    color="tab:red",
    label="Constant R Current",
)
line_constant_temperature, = ax_constant_temperature.plot(
    constant_time,
    constant_temperature,
    linewidth=1.8,
    color="tab:green",
    label="Constant R Temperature",
)

ax_constant_voltage.set_xlabel("Time [s]", fontsize=24, fontproperties="Times New Roman")
ax_constant_voltage.set_ylabel("Cell Voltage [V]", fontsize=24, fontproperties="Times New Roman")
ax_constant_current.set_ylabel("Current [A]", fontsize=24, fontproperties="Times New Roman")
ax_constant_temperature.set_ylabel("Temperature [C]", fontsize=24, fontproperties="Times New Roman")

ax_constant_voltage.tick_params(axis="both", which="major", direction="in", width=1.5, length=5, labelsize=20)
ax_constant_voltage.tick_params(axis="both", which="minor", direction="in", width=1.5, length=3)
ax_constant_current.tick_params(axis="y", which="major", direction="in", width=1.5, length=5, labelsize=20)
ax_constant_temperature.tick_params(axis="y", which="major", direction="in", width=1.5, length=5, labelsize=20)
ax_constant_voltage.minorticks_on()
ax_constant_current.minorticks_on()
ax_constant_temperature.minorticks_on()

ax_constant_voltage.yaxis.label.set_color(line_constant_voltage.get_color())
ax_constant_current.yaxis.label.set_color(line_constant_current.get_color())
ax_constant_temperature.yaxis.label.set_color(line_constant_temperature.get_color())
ax_constant_voltage.tick_params(axis="y", colors=line_constant_voltage.get_color())
ax_constant_current.tick_params(axis="y", colors=line_constant_current.get_color())
ax_constant_temperature.tick_params(axis="y", colors=line_constant_temperature.get_color())
ax_constant_temperature.ticklabel_format(axis="y", style="plain", useOffset=False)

constant_lines = [line_constant_voltage, line_constant_current, line_constant_temperature]
constant_labels = [line.get_label() for line in constant_lines]
ax_constant_voltage.legend(
    constant_lines,
    constant_labels,
    fontsize=14,
    frameon=False,
    prop={'family': 'Times New Roman', 'size': 16},
    loc="lower center",
    bbox_to_anchor=(0.5, 1.02),
    ncol=3,
    borderaxespad=0,
)
fig_constant.subplots_adjust(left=0.12, right=0.74, bottom=0.12, top=0.84)
plt.show()
#%%
