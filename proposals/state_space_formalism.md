# A unified state-space model formalism for Dynestyx

**Draft for discussion** · [Issue #272](https://github.com/BasisResearch/dynestyx/issues/272)

A model should describe the same experiment whether we simulate it, filter it, smooth it, or infer its latent path.
This proposal defines how Dynestyx assigns times and controls to states and observations.
The API examples describe proposed behavior.

Two rules motivate the design.

- **Every state distribution has a physical time.** The initial distribution lives at `t0`. A posterior used to start a forecast retains the time at which it was conditioned.
- **Every adjacent pair of discrete state times defines one transition.** The model decides how elapsed time enters that transition.

For example, observing at times `[0, 1, 3]` gives two discrete transitions by default.
Requesting a smoothed state at time 2 inserts a third transition.
That can change the likelihood. An explicit `state_times` lets the user choose the grid once and reuse it.

## 1. The proposed API

```python
dynamics = dsx.DynamicalModel(
    initial_condition=initial_condition,
    state_evolution=state_evolution,
    observation_model=observation_model,
    control_dim=control_dim,
    t0=None,
    control_alignment=dsx.ControlAlignment(
        initial=None,
        state=None,
        observation=None,
    ),
)

dsx.sample(
    "f",
    dynamics,
    state_times=None,
    obs_times=obs_times,
    obs_values=obs_values,
    predict_times=predict_times,
    ctrl_times=ctrl_times,
    ctrl_values=ctrl_values,
    ctrl_interpolation="rectilinear",
    ctrl_path=None,
)
```

Omitting `control_alignment` is equivalent to `dsx.ControlAlignment()`.
The three fields are independent. Setting only `observation` leaves initialization and evolution unchanged.
A model specifies which controls it consumes. The caller supplies either sampled controls or a callable path.
Uncontrolled models can omit both. The same conventions apply to `condition`, `simulate`, and `log_prob` wherever the corresponding inputs occur.

## 2. The state-space models

Let $\theta$ denote the parameters, $x$ the latent state, $y$ the observation, and $u$ an externally supplied control.
Let $\mathcal T_x = \{t_0,\ldots,t_K\}$ be the ordered state grid, with $t_0 < \cdots < t_K$.
The discrete index $k$ and physical time $t_k$ play different roles.

| Times | API | Meaning |
| --- | --- | --- |
| $\mathcal T_x$ | `state_times` | Times at which we represent states |
| $\mathcal T_y$ | `obs_times` | Times of supplied observation rows |
| $\mathcal T_p$ | `predict_times` | Times of requested outputs |
| $\mathcal T_u$ | `ctrl_times` | Times of supplied control samples |

The observation and prediction **indices into the state grid** are

$$
\mathcal I_y = \{k : t_k \in \mathcal T_y\},
\qquad
\mathcal I_p = \{k : t_k \in \mathcal T_p\}.
$$

For `state_times=[0, 0.5, 1, 1.5, 2]` and `obs_times=[0, 1, 2]`, the observation indices are $\{0,2,4\}$.
We use $y_k$ for the observation at $t_k$, even when observations occupy only a subset of the grid.

### Discrete time

Write $u_k^r = u^r(t_k)$ for the control consumed by role $r$ in the model.
Section 4 defines the three roles and their defaults.

$$
\begin{aligned}
\theta &\sim p(\theta),\\
x_0 &\sim \mu_\theta(\cdot \mid u_0^{\mathrm{init}},t_0),\\
x_{k+1} &\sim Q_\theta(\cdot \mid x_k,u_k^{\mathrm{state}},t_k,t_{k+1}),
&& k=0,\ldots,K-1,\\
y_k &\sim G_\theta(\cdot \mid x_k,u_k^{\mathrm{obs}},t_k),
&& k\in\mathcal I_y.
\end{aligned}
$$

The transition callable retains the signature `state_evolution(x, u, t_now, t_next)`.
A time-invariant chain may ignore both times. An interval-dependent kernel may use both.

### Continuous-discrete time

$$
\begin{aligned}
\theta &\sim p(\theta),\\
x(t_0) &\sim \mu_\theta(\cdot \mid u^{\mathrm{init}}(t_0),t_0),\\
dx(t) &= f_\theta(x(t),u^{\mathrm{state}}(t),t)\,dt
       + L_\theta(x(t),u^{\mathrm{state}}(t),t)\,dW(t),\\
y_k &\sim G_\theta(\cdot \mid x(t_k),u^{\mathrm{obs}}(t_k),t_k),
\qquad k\in\mathcal I_y.
\end{aligned}
$$

Here $W$ is Brownian motion. Setting $L_\theta=0$ gives an ODE.
The process exists throughout the modeled interval. A solver can take internal steps between represented states.
Both models retain the signature `observation_model(x, u, t)`.

## 3. Resolving the state grid and initial time

Resolve the grid independently for each trajectory, before choosing an inference algorithm.

**Explicit grid.** When `state_times` is supplied, use it as given.
It must contain every observation and prediction time, including times whose observation rows are entirely missing.
For native discrete dynamics it must also contain each control sample time within the modeled interval.
The first grid entry defines `t0` if omitted and must match an explicit `t0`.
All times must be finite, and each supplied grid must be strictly increasing.

**Default grid.** Let $\mathcal R=\mathcal T_y\cup\mathcal T_p$ and $T=\max\mathcal R$ for a call with observations or predictions.
Use the supplied `t0` when present. Otherwise infer

$$
t_0 =
\begin{cases}
\min(\mathcal R\cup\mathcal T_u) & \text{native discrete time},\\
\min\mathcal R & \text{continuous-discrete time}.
\end{cases}
$$

Treat an absent control grid as the empty set.
Reject observation or prediction times earlier than the resolved start.

$$
\mathcal T_x =
\begin{cases}
\{t_0\}\cup\mathcal R\cup(\mathcal T_u\cap[t_0,T]) & \text{native discrete time},\\
\{t_0\}\cup\mathcal R & \text{continuous-discrete time}.
\end{cases}
$$

Sort and deduplicate the union. A `Discretizer` uses the grid resolved for the original continuous model.

| `t0` | `obs_times` | `predict_times` | `state_times` | Resolved grid without controls |
| --- | --- | --- | --- | --- |
| `None` | `[0, 1, 3]` | — | `None` | `[0, 1, 3]` |
| `None` | `[0, 1, 3]` | `[2]` | `None` | `[0, 1, 2, 3]` |
| `0` | `[1, 2, 3]` | — | `None` | `[0, 1, 2, 3]` |
| `0` | — | `[1, 2, 3]` | `None` | `[0, 1, 2, 3]` |
| `None` | `[0, 1, 3]` | — | `[0, 1, 2, 3]` | `[0, 1, 2, 3]` |
| `None` | `[0, 1, 3]` | `[2]` | `[0, 1, 3]` | Error |

> [!IMPORTANT]
> **Refining the grid can change the likelihood.** With the default union, asking for a prediction at time 2 can replace one discrete transition from 1 to 3 with two.
> For a linear chain with transition matrix $A$, the conditional mean changes from $Ax$ to $A^2x$.
> A continuous model's exact law is invariant to inserting an intermediate time, but its numerical approximation may change.
> To keep the inference model fixed, supply the same `t0` and `state_times` over the observation window when fitting and predicting.
> Include this warning in the public API docstrings.

## 4. Control paths and alignment

### From samples to a path

A control path $u(t)$ must be defined wherever the model needs it.
The caller can supply `ctrl_path` directly, for example `lambda t: jnp.array([jnp.sin(t)])`,
or supply `ctrl_times` and `ctrl_values` together with an interpolation scheme.

Let $s_0<\cdots<s_M$ be the control sample times and $\bar u_j$ the corresponding values.
For $s_j\le t<s_{j+1}$, write $\lambda=(t-s_j)/(s_{j+1}-s_j)$.

$$
u(t)=
\begin{cases}
\bar u_j & \text{rectilinear (default)},\\
(1-\lambda)\bar u_j+\lambda\bar u_{j+1} & \text{linear}.
\end{cases}
$$

The default is right-continuous zero-order hold. It keeps the final value active after the last knot.
Linear interpolation includes both endpoints and requires coverage of the requested interval.
Sparse discrete controls use the same rules. User-defined paths can supply other interpolation or boundary conventions.

### Which control does each part of the model see?

Let $\alpha_0,\alpha_x,\alpha_y$ denote `ControlAlignment.initial`, `.state`, and `.observation`.
Each defaults to `None`, which means to use the value defined by the path.

| Field | Where it applies | Allowed values |
| --- | --- | --- |
| `initial` | Initial distribution at $t_0$ | `None`, `"left"`, `"right"` |
| `state` | Transition, drift, and diffusion | `None`, `"left"`, `"right"` |
| `observation` | Observation distribution | `None`, `"left"`, `"right"`, and for discrete models `"previous_transition"` |

For a control path $u$ and time $t$, define the evaluation rule

$$
\mathcal E_{\alpha}(u,t)=
\begin{cases}
u(t) & \alpha=\mathrm{None},\\
\displaystyle\lim_{\epsilon\downarrow0} u(t-\epsilon) & \alpha=\mathrm{left},\\
\displaystyle\lim_{\epsilon\downarrow0} u(t+\epsilon) & \alpha=\mathrm{right}.
\end{cases}
$$

Applying this rule independently to each field gives

$$
\begin{aligned}
u^{\mathrm{init}}(t_0) &= \mathcal E_{\alpha_0}(u,t_0),\\
u^{\mathrm{state}}(t) &= \mathcal E_{\alpha_x}(u,t),\\
u^{\mathrm{obs}}(t_k) &= \mathcal E_{\alpha_y}(u,t_k).
\end{aligned}
$$

A continuous callable has the same value from either side at interior times.
A discontinuous path must expose any requested one-sided values and identify jumps that a solver needs to respect.
A requested limit must be available at a boundary. For instance, a first control sample at $t_0$ alone gives no information about the incoming control.

**Discrete observations have one additional choice.** With `observation="previous_transition"`, reuse the actual control that drove the incoming transition.

$$
u_k^{\mathrm{obs}} =
\begin{cases}
u_{k-1}^{\mathrm{state}} & k\ge 1,\\
u(t_0^-) & k=0\text{, if available}.
\end{cases}
$$

For a right-continuous hold aligned with the state grid and default state alignment, this agrees with `"left"` at interior state times.
For $u(t)=t$ on `[0, 1, 2]`, the left limit at 2 equals 2, while the transition from 1 to 2 used 1.
A continuous transition can consume a whole path. Use `"left"` for the incoming value in a continuous model, including when a handler discretizes it.

### Initialization at a control change

Suppose the control changes from 4 to 7 at $t_0$. The following model initializes at the previous equilibrium, evolves under the new control, and measures before the change.

```python
alignment = dsx.ControlAlignment(
    initial="left",
    state="right",
    observation="left",
)
```

| Configuration | Initial condition | First transition | Initial observation |
| --- | --- | --- | --- |
| Default alignment and default hold | 7 | 7 | 7 |
| Only `observation="left"` | 7 | 7 | 4 |
| `alignment` above | 4 | 7 | 4 |

`initial_condition` can be a distribution or a callable `(u, t) -> Distribution`.
For example, an equilibrium prior could be

$$
\mu_\theta(\cdot\mid u,t)=
\mathcal N\!\left(x_{\mathrm{eq},\theta}(u,t),\Sigma_0\right).
$$

A fixed distribution ignores the control and time arguments.
A callable receives the resolved initial control and $t_0$ once per trajectory and parameter draw.
In feedback models a control computed from the yet-to-be-generated state cannot determine its prior.

**Initial observations.** With incoming alignment, allow $y_0$ if the incoming control is known or the observation needs no control.
If the required incoming control is missing, omit that observation during generation and retain $x_0$.
Reject a supplied measurement that cannot be scored. Keep observation times explicit whenever the observation and state grids differ.

> [!WARNING]
> Control data may precede `t0`. Warn when this occurs.
> Earlier controls can inform interpolation and the incoming value at initialization. State evolution starts at `t0`.
> Set `t0` or supply an explicit grid to distinguish control history from modeled steps in discrete time.

For migration, the existing discrete `observation_control_alignment="same_time"` corresponds to default observation alignment with the default hold.
The discrete `"previous_transition"` setting maps to the same name on `ControlAlignment.observation`.
Retain the old argument during a deprecation period and reject conflicting specifications.

## 5. Discretizing a controlled continuous model

Conditioned on a supplied input, the exact transition depends on the control path over the interval.

$$
Q_\theta^{s,t}(dx'\mid x,u_{[s,t]}) =
\Pr_\theta\!\left(x(t)\in dx'\mid x(s)=x,\ u_{[s,t]}\right).
$$

For example, take $\dot x=u(t)$, $x(0)=0$, and a control that switches from 0 to 1 at time 1.
With requested states at 0 and 2, the exact endpoint is $x(2)=\int_0^2 u(s)\,ds=1$.
Freezing the starting control across the entire interval gives 0. Integrating on either side of the jump recovers 1 without requiring a latent variable at time 1.

The discretizer has access to the full path and specifies how it approximates the transition.
For example, Euler–Maruyama with $h_k=t_{k+1}-t_k$ takes the step

$$
\begin{aligned}
x_{k+1} &= x_k + h_k f_\theta(x_k,u_k^{\mathrm{state}},t_k) +
  \sqrt{h_k} L_\theta(x_k,u_k^{\mathrm{state}},t_k)\,\epsilon_k,\\
\epsilon_k &\overset{\mathrm{iid}}{\sim} \mathcal N(0,I).
\end{aligned}
$$

| Method | Control handling |
| --- | --- |
| One Euler–Maruyama step | Evaluate the state control at the start of the step |
| Fixed integration grid | Precompute control values or interpolation indices and weights where possible |
| Adaptive ODE or SDE solve | Evaluate the path at solver stages and respect known jumps |
| Exact affine transition | Use a formula valid for the supplied control structure, for example composition over intervals of constant control |

At a jump, integration up to the boundary may need the incoming value and integration away from it the outgoing value.
These numerical requirements are independent of which control a measurement sees.
Preserve the original model's alignment when changing numerical methods.
Report unsupported path and method combinations explicitly.

## 6. One model across handlers

Let $Q_{\theta,k}$ denote the transition from $t_k$ to $t_{k+1}$ with its resolved controls,
and let $g_{\theta,k}$ score the observed components at $t_k$.
For fixed exogenous controls the joint model factors as

$$
\begin{aligned}
p(d\theta,dx_{0:K},y_{\mathcal I_y}\mid u)
&= p(d\theta)\,\mu_\theta(dx_0\mid u_0^{\mathrm{init}},t_0)\\
&\quad\times\prod_{k=0}^{K-1}Q_{\theta,k}(dx_{k+1}\mid x_k)\\
&\quad\times\prod_{k\in\mathcal I_y}g_{\theta,k}(y_k\mid x_k).
\end{aligned}
$$

A fully missing row contributes a factor of one. A partially missing row contributes the likelihood marginalized over the missing components.
On the same state grid, omitting an observation and supplying an entirely missing row are equivalent.

Let $Y_{\le k}$ denote all available measurements through $t_k$ and $Y_{<k}$ those strictly before it.
Conditioning on parameters and controls is implicit below.

| Handler | Target |
| --- | --- |
| `Simulator` | Draw trajectories from the initial law or propagate a supplied posterior |
| `Filter` | Compute $p(x_k\mid Y_{\le k})$ and the marginal likelihood |
| `Smoother` | Compute $p(x_k\mid Y_{\le K})$, including at unobserved state times |
| `LatentPathBuilder` | Represent the latent variables of the same joint model explicitly |
| `Evaluation` | For one-step-ahead evaluation, score $p(y_k\mid Y_{<k})$ |

For an unobserved state at time 2 between measurements at 1 and 3, filtering uses data through 1.
Smoothing also uses the measurement at 3. The requested times alone do not select the conditioning set.

### Posterior rollouts

Given a posterior $\pi_a$ at $t_a$, its forecast at $t_b$ with no intervening updates is

$$
\pi_{b\mid a}(dx_b)=
\int \pi_a(dx_a)
\prod_{k=a}^{b-1}Q_{\theta,k}(dx_{k+1}\mid x_k),
\qquad b>a,
$$

where we integrate out $x_a,\ldots,x_{b-1}$. At $b=a$ the propagation is the identity.

For a posterior at 2 and outputs at 3 and 4, propagate $x_2\to x_3\to x_4$.
Keep the control active at 2 and any changes before the first output.
On a fixed grid, requesting the additional output at 2 must leave the forecast law at 3 and 4 unchanged.
See the [posterior time alignment examples](../tests/test_posterior_time_alignment.py).

## 7. Plates

A hierarchical model can share parameters while allowing every member its own grid, control path, and initial time.

$$
\begin{aligned}
\phi &\sim p(\phi),\\
\theta^{(i)} &\sim p(\cdot\mid\phi),\\
x_0^{(i)} &\sim \mu_{\theta^{(i)}}\!\left(\cdot\mid
u^{(i),\mathrm{init}}(t_0^{(i)}),t_0^{(i)}\right).
\end{aligned}
$$

Broadcast a scalar `t0`, accept plate-shaped starts, or infer each missing start from that member's grid.
For example, with $\dot x=1$ and $x(t_0)=0$, members starting on `[0, 1]` and `[5, 6]` should both produce `[0, 1]` when their starts are inferred independently.

Resolve times and controls once where possible. Prefer `vmap` over members with compatible shapes, even for different numerical start times.
For heterogeneous grids, consider grouping or masking before sequential execution.
Each member must agree in law with the corresponding independent call.
