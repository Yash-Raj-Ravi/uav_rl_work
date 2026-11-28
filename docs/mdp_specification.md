# MDP Specification

## Formulation

The adaptive UAV speed-control task is modeled as a finite-horizon discounted Markov Decision Process $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$ with discount factor $\gamma = 0.99$ and simulation timestep $\Delta t = 5\text{ s}$ (maximum horizon $200$ steps = $1000\text{ s}$).

## State Space ($\mathcal{S} \subseteq [0, 1]^7$)

All observations are finite `float32` scalars normalized to $[0, 1]$:

| Index | Variable | Normalization | Description |
|---:|---|---|---|
| 0 | Battery SoC | $\text{SoC} \in [0, 1]$ | Remaining charge from Coulomb counting |
| 1 | Terminal Voltage | $\frac{V_{\text{term}} - V_{\text{cutoff}}}{V_{\text{ocv}}(1) - V_{\text{cutoff}}}$ | Clipped normalized pack voltage |
| 2 | Battery Temperature | $\frac{T - T_{\min,\text{norm}}}{T_{\max,\text{norm}} - T_{\min,\text{norm}}}$ | Clipped normalized cell pack temperature |
| 3 | Current Speed | $v / v_{\max}$ | Current speed divided by $15\text{ m/s}$ ($0$ at reset) |
| 4 | Remaining Waypoints | $N_{\text{rem}} / 4$ | Unvisited waypoints divided by $4$ ($0$ during return-home) |
| 5 | Distance to Target | $d_{\text{target}} / d_{\max}$ | Distance to active waypoint or home over arena diagonal |
| 6 | Distance to Home | $d_{\text{home}} / d_{\max}$ | Distance to $(0, 0)$ over arena diagonal |

## Action Space ($\mathcal{A} = \{0, 1, 2\}$)

Discrete speed selection (`gymnasium.spaces.Discrete(3)`):

| Action | Speed (m/s) | Power $P(v)$ (W) | Energy per Distance $P(v)/v$ (J/m) |
|---:|---:|---:|---:|
| 0 | 5.0 | 120.0 | 24.00 |
| 1 | 10.0 | 180.0 | 18.00 |
| 2 | 15.0 | 280.0 | 18.67 |

## Transition & Termination

1. Power $P(v)$ is evaluated and passed to `BatteryModel.step(P(v), dt)`.
2. If `InfeasiblePowerError` or `BatteryDepletedError` occurs, or if $\text{SoC} \le 0$ or $V_{\text{term}} \le V_{\text{cutoff}}$, the episode terminates as a battery-depletion failure (`terminated=True`).
3. Otherwise, the UAV advances up to $v \cdot \Delta t$ meters toward the active target, stopping exactly on arrival without overshooting.
4. Reaching waypoint 4 switches the active target to home $(0, 0)$. Reaching home during return-home completes the mission (`terminated=True, mission_success=True`).
5. Reaching `max_episode_steps` without completing or depleting sets `truncated=True`.
