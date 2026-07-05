# -*- coding: utf-8 -*-
"""
Created on Tue Mar  5 18:47:45 2024

@author: 22925
"""
import pybamm
import Parameters
import matplotlib.pyplot as plt
import numpy as np
import Chen2020
#%%
pulse_resistance_ohm = 0.03
discharge_duration = "0.002 seconds"
rest_duration = "0.002 seconds"
initial_rest_duration = "0.005 second"
max_cycles = 3000
experiment_period = "0.00005 second"
lower_voltage_cutoff = "0 V"#2.8V
constant_resistance_voltage_cutoff = "0.2 V"#2.8V
constant_resistance_duration = "500 seconds"
constant_resistance_period = "0.005 second"

#%%
#model = pybamm.lithium_ion.DFN()
model = pybamm.lithium_ion.DFN(options={"thermal": "lumped"})
parameter_values = pybamm.ParameterValues(Parameters.get_parameter_values())
#parameter_values = pybamm.ParameterValues(Chen2020.get_parameter_values())
#model.variables.search("temperature")

#solver.dt_max=0.01
#var= pybamm.standard_spatial_vars
var_pts = {"x_n": 20,
           "x_s": 15,
           "x_p": 20,
           "r_n": 20,
           "r_p": 20}
#%%
solver = pybamm.IDAKLUSolver(atol=1e-6, rtol=1e-3,options={"max_step": 0.005})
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
    termination=constant_resistance_voltage_cutoff,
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

def print_discharge_summary(name, discharge_solution):
    time_data = discharge_solution["Time [s]"].data
    voltage_data = discharge_solution["Terminal voltage [V]"].data
    current_data = discharge_solution["Current [A]"].data
    capacity_ah = np.trapezoid(current_data, time_data) / 3600
    energy_wh = np.trapezoid(voltage_data * current_data, time_data) / 3600
    print(f"{name} discharged capacity: {capacity_ah:.6f} Ah")
    print(f"{name} discharged energy: {energy_wh:.6f} Wh")

print_discharge_summary("PWM", solution)
print_discharge_summary("Constant R", constant_resistance_solution)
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
pwm_line_alpha = 0.45
constant_line_alpha = 0.75

pwm_reaction_overpotential = np.abs(solution["X-averaged battery reaction overpotential [V]"].data)
pwm_concentration_overpotential = np.abs(solution["X-averaged battery concentration overpotential [V]"].data)

fig_decomposition, ax_polarization = plt.subplots(figsize=(12, 8), dpi=100)
line_reaction, = ax_polarization.plot(
    time,
    pwm_reaction_overpotential,
    linewidth=1.5,
    alpha=pwm_line_alpha,
    color="tab:green",
    label="PWM reaction polarization loss",
)
line_concentration, = ax_polarization.plot(
    time,
    pwm_concentration_overpotential,
    linewidth=1.5,
    alpha=pwm_line_alpha,
    color="tab:purple",
    label="PWM concentration polarization loss",
)

ax_polarization.set_xlabel("Time [s]", fontsize=24, fontproperties="Times New Roman")
ax_polarization.set_ylabel("Polarization loss magnitude [V]", fontsize=24, fontproperties="Times New Roman")
ax_polarization.tick_params(axis="both", which="major", direction="in", width=1.5, length=5, labelsize=20)
ax_polarization.tick_params(axis="both", which="minor", direction="in", width=1.5, length=3)
ax_polarization.minorticks_on()

polarization_lines = [line_reaction, line_concentration]
polarization_labels = [line.get_label() for line in polarization_lines]
ax_polarization.legend(
    polarization_lines,
    polarization_labels,
    fontsize=13,
    frameon=False,
    prop={'family': 'Times New Roman', 'size': 14},
    loc="lower center",
    bbox_to_anchor=(0.5, 1.02),
    ncol=2,
    borderaxespad=0,
)
fig_decomposition.subplots_adjust(left=0.12, right=0.92, bottom=0.12, top=0.84)
pwm_negative_cc_potential = solution["Negative current collector potential [V]"].data
pwm_positive_cc_potential = solution["Positive current collector potential [V]"].data

fig_cc_potential, ax_cc_potential = plt.subplots(figsize=(12, 8), dpi=100)
line_negative_cc, = ax_cc_potential.plot(
    time,
    pwm_negative_cc_potential,
    linewidth=1.8,
    alpha=pwm_line_alpha,
    color="tab:blue",
    label="PWM negative current collector potential",
)
line_positive_cc, = ax_cc_potential.plot(
    time,
    pwm_positive_cc_potential,
    linewidth=1.8,
    alpha=pwm_line_alpha,
    color="tab:red",
    label="PWM positive current collector potential",
)
ax_cc_potential.set_xlabel("Time [s]", fontsize=24, fontproperties="Times New Roman")
ax_cc_potential.set_ylabel("Solid potential [V]", fontsize=24, fontproperties="Times New Roman")
ax_cc_potential.tick_params(axis="both", which="major", direction="in", width=1.5, length=5, labelsize=20)
ax_cc_potential.tick_params(axis="both", which="minor", direction="in", width=1.5, length=3)
ax_cc_potential.minorticks_on()
ax_cc_potential.legend(
    [line_negative_cc, line_positive_cc],
    [line_negative_cc.get_label(), line_positive_cc.get_label()],
    fontsize=14,
    frameon=False,
    prop={'family': 'Times New Roman', 'size': 16},
    loc="lower center",
    bbox_to_anchor=(0.5, 1.02),
    ncol=2,
    borderaxespad=0,
)
fig_cc_potential.subplots_adjust(left=0.12, right=0.92, bottom=0.12, top=0.84)

fig, ax_voltage = plt.subplots(figsize=(12, 8), dpi=100)
ax_current = ax_voltage.twinx()
ax_temperature = ax_voltage.twinx()
ax_temperature.spines["right"].set_position(("axes", 1.18))

line_voltage, = ax_voltage.plot(time, voltage, linewidth=1.8, alpha=pwm_line_alpha, color="tab:blue", label="PWM Voltage")
line_current, = ax_current.plot(time, current, linewidth=1.2, alpha=0.25, color="tab:red", label="PWM Current")
line_temperature, = ax_temperature.plot(
    time,
    temperature,
    linewidth=1.8,
    alpha=pwm_line_alpha,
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
    alpha=constant_line_alpha,
    color="tab:blue",
    label="Constant R Voltage",
)
line_constant_current, = ax_constant_current.plot(
    constant_time,
    constant_current,
    linewidth=1.2,
    alpha=constant_line_alpha,
    color="tab:red",
    label="Constant R Current",
)
line_constant_temperature, = ax_constant_temperature.plot(
    constant_time,
    constant_temperature,
    linewidth=1.8,
    alpha=constant_line_alpha,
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
