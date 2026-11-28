# Advanced Battery Model Specification

Implemented in [`BatteryModel`](file:///c:/Users/Yash%20Raj/Desktop/uav_rl/src/uav_battery_rl/battery/battery_model.py) and parameterized in [`configs/battery.yaml`](file:///c:/Users/Yash%20Raj/Desktop/uav_rl/configs/battery.yaml).

## Pack Assumptions

- Chemistry / Configuration: 6S LiPo ($n_{\text{cells}} = 6$)
- Nominal Capacity: $Q_{\text{nom}} = 5.0\text{ Ah}$
- Initial SoC: $1.0$, Ambient & Initial Temperature: $25.0\,^\circ\text{C}$
- Cutoff Voltage: $18.0\text{ V}$

## Governing Equations

1. **Open Circuit Voltage (OCV):**
   $$\text{OCV}(\text{SoC}) = 6 \left[ 3.3 + 0.9 \cdot \text{SoC} - 0.3 \exp(-20 \cdot \text{SoC}) \right]$$

2. **1-RC Thevenin Circuit & Electrical Sample Timing:**
   At the electrical sample at the start of $[t, t+\Delta t]$, terminal voltage and current satisfy:
   $$V_{\text{terminal}} = \text{OCV}(\text{SoC}(t)) - I R_0 - V_1(t), \quad P = V_{\text{terminal}} I$$
   Solving $R_0 I^2 - V_{\text{eff}} I + P = 0$ where $V_{\text{eff}} = \text{OCV} - V_1$:
   $$I = \frac{V_{\text{eff}} - \sqrt{V_{\text{eff}}^2 - 4 R_0 P}}{2 R_0}$$
   If $V_{\text{eff}}^2 - 4 R_0 P < 0$ or $V_{\text{terminal}} \le 0$, `InfeasiblePowerError` is raised without silent clamping.
   Polarization voltage evolves over $\Delta t$ according to:
   $$\frac{dV_1}{dt} = -\frac{V_1}{R_1 C_1} + \frac{I}{C_1}$$
   (Default: $R_0 = 0.03\,\Omega$, $R_1 = 0.015\,\Omega$, $C_1 = 2000\text{ F}$.)

3. **Peukert Correction:**
   $$I_{\text{eff}} = I \left(\frac{I}{I_{\text{ref}}}\right)^{k - 1}, \quad k = 1.15, \; I_{\text{ref}} = 5.0\text{ A}$$

4. **Temperature-Dependent Capacity:**
   $$Q(T) = Q_{\text{nom}} \left[ 1 - \alpha \max(0, T_{\text{ref}} - T) \right], \quad \alpha = 0.005, \; T_{\text{ref}} = 20\,^\circ\text{C}$$

5. **Coulomb-Counting SoC Update:**
   $$\text{SoC}(t + 1) = \text{SoC}(t) - \frac{I_{\text{eff}} \Delta t}{3600 \, Q(T)}$$

6. **Lumped Thermal Dynamics:**
   $$C_{\text{th}} \frac{dT}{dt} = I^2 R_0 - h (T - T_{\text{amb}}), \quad C_{\text{th}} = 300\text{ J/}^\circ\text{C}, \; h = 2\text{ W/}^\circ\text{C}$$

7. **Cumulative Degradation Stress Indicator:**
   $$\text{Stress}(t + 1) = \text{Stress}(t) + \left(\frac{I}{Q_{\text{nom}}}\right)^2 \Delta t$$
   *(Cumulative stress proxy; not a direct State of Health measurement.)*

## Feature Switches

All nonlinear extensions can be toggled independently via `use_peukert`, `use_rc`, `use_thermal`, `use_temp_capacity`, and `use_degradation`.
