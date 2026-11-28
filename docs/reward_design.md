# Reward Design

Implemented in [`RewardCalculator`](file:///c:/Users/Yash%20Raj/Desktop/uav_rl/src/uav_battery_rl/environment/reward.py) and configured via [`configs/reward.yaml`](file:///c:/Users/Yash%20Raj/Desktop/uav_rl/configs/reward.yaml).

## Reward Structure

At each step $t$, the total scalar reward is:

$$r_t = r_{\text{progress}} + r_{\text{waypoint}} + r_{\text{goal}} + r_{\text{energy}} + r_{\text{time}} + r_{\text{temp}} + r_{\text{failure}}$$

1. **Target Progress ($r_{\text{progress}}$):**
   $$r_{\text{progress}} = w_{\text{prog}} \frac{\max(0, d_{\text{before}} - d_{\text{after}})}{d_{\max}}$$
   Measured against the target active *during* step $t$ (prior to target switching upon arrival), preventing artificial negative spikes when advancing to the next waypoint. Zero movement yields $0$ progress reward.
2. **Waypoint Arrival ($r_{\text{waypoint}}$):** $+10.0$ upon reaching each of waypoints 1–4.
3. **Mission Completion ($r_{\text{goal}}$):** $+50.0$ upon safely landing at home $(0, 0)$ after visiting all 4 waypoints.
4. **Energy Penalty ($r_{\text{energy}}$):** $-w_E \cdot E_{\text{step}}$ ($w_E = 1.5\text{ / Wh}$).
5. **Flight Time Penalty ($r_{\text{time}}$):** $-w_T \cdot \Delta t$ ($w_T = 0.05\text{ / s}$).
   *(With $w_E = 1.5$ and $w_T = 0.05$, $15\text{ m/s}$ achieves lower cost per meter on healthy battery states, while tight/low-SoC missions require slowing to $10\text{ m/s}$ or $5\text{ m/s}$ to avoid the $-50.0$ depletion/cutoff penalty.)*
6. **Thermal Safety Penalty ($r_{\text{temp}}$):** $-w_{\text{temp}} \max(0, T - T_{\text{thresh}})$ ($w_{\text{temp}} = 0.5$, $T_{\text{thresh}} = 45\,^\circ\text{C}$).
7. **Failure / Depletion Penalty ($r_{\text{failure}}$):** $-50.0$ on battery depletion, cutoff voltage breach, infeasible power, or episode truncation.
