# Collective sensing

## Contents

- `collective_sensing_model.py` — agent-based dynamics, parameters, cue-change protocol, and trajectory recording.
- `collective_sensing_analysis.py` — observables, benchmarks, parameter sweeps, plots, result tables, and a compact validation suite.

## 1. Model overview

The model describes `N` self-propelled agents moving in two dimensions. Each agent has a position `r_i = (x_i, y_i)` and a heading `theta_i`. At each time step, agents:

1. receive an independent noisy measurement of a spatially uniform directional cue;
2. combine that private measurement with the headings of agents within a metric interaction radius;
3. turn towards the resulting direction, with an optional cohesion correction;
4. move at their self-propulsion speed, with an optional positional cohesion drift.

The sensory measurement is angular:

`phi_i(t) = theta_0(t) + eta_i(t)`, with `eta_i ~ Normal(0, sigma^2)`.

The decision vector is

`H_i = chi * e(phi_i) + J * sum_j W_ij * e(theta_j)`,

where `e(theta) = (cos(theta), sin(theta))`. The new information-driven heading is `arg(H_i)`. The interaction weights `W_ij` are equal for all neighbours inside the social radius and zero outside it, then normalized so each agent's weights sum to one.

The key relative parameter is `J / chi`: `chi` weights private sensory information and `J` weights social information. The default `chi` is 1, so `J / chi` is numerically equal to `J`.

## 2. Parameters retained in the code

### Agents

| Parameter | Default | Meaning |
|---|---:|---|
| `agents.n_agents` | 50 | Number of agents in each group. |
| `agents.speed` | 0.3 | Self-propulsion speed. |
| `agents.dt` | 1.0 | Integration time step. |
| `agents.relax_time` | 0.0 | Heading relaxation time; zero means an immediate turn to the target heading. |
| `agents.motor_noise` | 0.0 | Rotational motor-noise strength. |
| `agents.init_density` | 0.8 | Initial number density in the disk used to place agents. |
| `agents.init_heading` | `common` | Initial heading. A number fixes the heading; `common` assigns one shared random heading per replicate; `random` assigns independent headings. |

### Sensing

| Parameter | Default | Meaning |
|---|---:|---|
| `sensing.sigma` | 1.5 | Standard deviation of the angular sensory error, in radians. This is the noise parameter varied. |

For this angular-noise model, an isolated individual that follows its instantaneous sensory direction has expected accuracy `exp(-sigma^2 / 2)`.

### Social interactions

| Parameter | Default | Meaning |
|---|---:|---|
| `social.chi` | 1.0 | Weight of the individual's own sensory direction. |
| `social.J` | 2.0 | Strength of social influence. |
| `social.radius` | 3.0 | Metric interaction radius. Only agents closer than this distance exchange heading information. |

The interaction kernel admits all neighbours inside the radius to have equal raw weight. The weights are normalized separately for each focal agent.

### Cohesion

| Parameter | Default | Used by | Meaning |
|---|---:|---|---|
| `cohesion.model` | `steering` | All | `none`, `steering`, or `drift`. |
| `cohesion.r_rep` | 1.0 | Steering, drift | Repulsion-zone radius. |
| `cohesion.r_att` | 15.0 | Steering, drift | Attraction range. Repulsion takes priority when a neighbour is inside `r_rep`. |
| `cohesion.g_rep` | 2.0 | Steering | Weight of the summed short-range repulsion vector added to the decision direction. |
| `cohesion.g_att` | 0.7 | Steering | Weight of the mean attraction direction added to the decision direction. |
| `cohesion.k_rep` | 1.0 | Drift | Repulsive positional-velocity coefficient. |
| `cohesion.k_att` | 0.6 | Drift | Attractive positional-velocity coefficient. |
| `cohesion.max_speed` | 1.5 | Drift | Maximum magnitude of the cohesion velocity. |

The default `steering` model adds the cohesion vector to the information-derived heading before turning. Agents then move at exactly `agents.speed` along their headings. The `drift` model adds a cohesion velocity to self-propulsion, so actual displacement need not be parallel to the heading and the total speed can exceed `agents.speed`. `none` disables cohesion and is useful for analytical limiting-case checks.

## 3. Experimental protocol

The experiments use a cue-change protocol:

- Before `t = 50`, the cue points at `-pi/2` (south).
- At `t = 50`, the cue changes by 90 degrees to `0` (east).
- The group starts aligned with the pre-change direction.
- The default main experiment continues for 600 time units after the change.
- The steady-state observables are averaged over the final 25% of the post-change interval.
- Trajectories are recorded every two simulation steps.

This protocol measures collective reorientation after a change in the environment. It is not an experiment in which an initially disordered group first discovers a cue.

## 4. Measured quantities

The analysis produces the following main observables:

- **Polarization `P`:** magnitude of the mean heading vector. It measures orientational order, not whether the group points correctly.
- **Individual accuracy `A_ind`:** mean of `cos(theta_i - theta_0)` across agents. It measures the average directional correctness of individual headings.
- **Group-heading accuracy `A_grp`:** `cos(Theta - theta_0)`, where `Theta` is the mean group heading. It measures whether the collective direction is correct independently of polarization.
- **False-consensus fraction `fc`:** fraction of recorded times in the measurement window for which `P >= 0.7` and the absolute group-heading error exceeds 45 degrees.
- **Response time `t_resp`:** first time after the cue change at which `A_ind >= 0.5` for at least 10 time units. A response is marked meaningful only if the final-window mean `A_ind` is at least 0.6. Non-responses are treated as censored when calculating the median.
- **Raw sensing accuracy `A_sense`:** accuracy of the noisy sensory directions before social processing.
- **Instantaneous pooled accuracy `A_pool`:** accuracy of the circular mean of all agents' current sensory measurements.
- **Spatial diagnostics:** group RMS radius, mean number of metric neighbours, and fraction of agents in the largest connected component of the interaction network.

The identity `A_ind = P * A_grp` holds for every replicate and time point (up to numerical precision). It explains why high polarization does not necessarily imply correct collective sensing.


## 5. Running the package

Run the validation checks first:

```bash
python collective_sensing_analysis.py validate
```

Run a reduced quick suite:

```bash
python collective_sensing_analysis.py stage1 --quick --out quick_results/
```

Run the full suite:

```bash
python collective_sensing_analysis.py stage1 --out results/
```

The full suite can take several minutes. To run only selected experiments:

```bash
python collective_sensing_analysis.py stage1 --only grid --out grid_results/
python collective_sensing_analysis.py stage1 --only size --out size_results/
python collective_sensing_analysis.py stage1 --only cohesion --out cohesion_results/
```

Set a different random seed with `--seed`, for example:

```bash
python collective_sensing_analysis.py stage1 --quick --seed 123 --out seed123_results/
```