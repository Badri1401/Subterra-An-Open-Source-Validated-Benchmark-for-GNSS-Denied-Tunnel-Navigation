# Subterra — Complete Teaching Guide

> **Format every concept:** What it is → Precise math → Real-life example → Why it matters
> here → What the honest gap or limitation is.
>
> This document is defence-ready. Every claim is paired with its known weakness.

---

## The one question this project answers

> *Can a legged robot navigate 351 metres of a real underground tunnel using only
> a laser rangefinder and a wheel encoder — no GPS, no map, no prior knowledge
> of the tunnel shape?*

There are six layers to understand. Each builds on the one before it.

```
Phase 1 → Why GNSS fails and what that means mathematically
Phase 2 → The real data that grounds everything
Phase 3 → How that data becomes a mathematical tunnel
Phase 4 → How the robot imperfectly senses the world
Phase 5 → How the robot learns to navigate
Phase 6 → How we prove the simulation matches reality
```

---

# Phase 1 — The Problem: GNSS Failure and the POMDP

---

## 1.1 What is GNSS and why does it stop working underground?

### What it is
GNSS (Global Navigation Satellite System — GPS is one brand, GLONASS, Galileo are others)
locates a receiver by measuring the travel time of radio signals from ≥4 known-position
satellites. The math gives you absolute coordinates anywhere on Earth — but only if you
can see the sky.

### Math
Satellite $i$ at position $\mathbf{s}_i$ transmits a coded signal. The receiver at
unknown position $\mathbf{x}$ measures the pseudo-range:

$$\rho_i = \|\mathbf{x} - \mathbf{s}_i\| + c \cdot \delta t + \epsilon_i$$

where $c = 3 \times 10^8$ m/s is the speed of light, $\delta t$ is the receiver clock
offset (unknown), and $\epsilon_i$ is atmospheric noise. With 4 satellites you get 4
equations in 4 unknowns $(x, y, z, \delta t)$ — solvable. Underground, the concrete
and rock attenuate signals by 50–100 dB. The signal simply does not arrive.
**Zero equations, four unknowns. Completely underdetermined.**

### Real-life example
Open Google Maps in an MTR station while still at street level — your blue dot is live.
Walk into the tunnel — it freezes. The satellite signals can't reach you through the
concrete box. That is the same physics.

### Implication in this project
Every navigation algorithm that depends on knowing "I am at (981.3, 2107.4)" breaks
completely. The robot must navigate using only what it can directly sense around it.

### Honest gap
We say "GNSS fails underground" as if it is binary. In practice, some high-grade systems
use pseudolites (local radio beacons) or ultra-wideband (UWB) tags to give GNSS-like
positioning underground. The benchmark models a setting where none of these are available —
a common assumption in mining research but one that should be stated, not assumed.

---

## 1.2 The POMDP — the formal language of "I don't know where I am"

### What it is
When an agent must act without observing the full state of the world, the problem is
called a **Partially Observable Markov Decision Process (POMDP)**.

### Math
A POMDP is the 6-tuple $\langle S, A, T, R, \Omega, O \rangle$:

| Symbol | Meaning |
|--------|---------|
| $S$ | State space (all possible world configurations) |
| $A$ | Action space |
| $T(s'\mid s, a)$ | Transition: probability of going to $s'$ from $s$ under action $a$ |
| $R(s, a)$ | Reward |
| $\Omega$ | Observation space |
| $O(o\mid s', a)$ | Probability of observing $o$ after arriving in $s'$ |

Because the agent cannot see $s$, it maintains a **belief** $b(s)$ — a probability
distribution over states — and updates it by Bayes' rule after each step:

$$b'(s') = \eta \cdot O(o \mid s', a) \sum_{s} T(s' \mid s, a)\, b(s)$$

where $\eta$ is a normalisation constant. The agent must act on $b(s)$, not on $s$.

### Real-life example
You are blindfolded and led through a building. Someone tells you: turn left, walk 10
steps, turn right. Your belief about where you are is a distribution — probably near the
corner, probably in corridor B, but not certain. Each step and each wall you feel with
your hand updates that distribution. POMDP is the math of this situation.

### Implication in this project
The true state of the robot is:
$$s = (x, y, \theta, \bar{s}, d)$$

where $(x,y)$ is absolute 2-D position, $\theta$ is heading, $\bar{s}$ is distance along
the tunnel centreline, and $d$ is signed lateral offset from it.

**Important clarification:** $\bar{s}$ and $d$ are NOT independent variables — they are
computed FROM $(x,y)$ using the tunnel geometry. The "5-D" state is really $(x, y, \theta)$
with two derived coordinates for convenience. We write it as $(x, y, \theta, \bar{s}, d)$
because the reward and crash conditions are naturally expressed in $(\bar{s}, d)$.

The agent observes only a noisy partial window: 16 laser ranges + 2 noisy velocities.
It never sees $(x, y, \theta)$ directly.

### Honest gap 1 — the dynamics are deterministic; is this truly a POMDP?

In this project, $T(s'\mid s, a) = \delta(s' - f(s,a))$ — the dynamics are
deterministic unicycle kinematics, not probabilistic. Uncertainty lives entirely in the
observations. This is technically a "deterministic POMDP" — a special case. The belief
update simplifies because the dynamics are deterministic. **Does this make the problem
easier than advertised?**

No. The key challenge is the hidden **per-episode odometry bias** ($b_v$, $b_\omega$)
described in Phase 4. The bias is a hidden variable NOT in the state $(x,y,\theta)$ but
it affects every observation. The correct full state that makes the system Markovian is:
$$s_\text{full} = (x, y, \theta, b_v, b_\omega)$$

Since the agent cannot observe or estimate the bias directly, the observation process is
**non-Markovian** in the restricted state $(x,y,\theta)$. Frame-stacking (seeing the
last $K$ observations) is the practical approximation that partially compensates for this.

### Honest gap 2 — we never maintain a true belief distribution

The optimal POMDP solution maintains a full belief $b(s)$ and acts on it. PPO with
frame-stacking does neither — it treats a window of observations as a surrogate belief.
This is the standard deep-RL approximation for POMDPs, and it works empirically (all 5
seeds converge), but it is not theoretically sound. A proper treatment would use a
particle filter or Kalman filter to maintain a belief over $(x,y,\theta, b_v, b_\omega)$
and feed the belief summary to the policy.

---

# Phase 2 — The Real Data

---

## 2.1 What is a LiDAR and what did we capture?

### What it is
LiDAR (Light Detection And Ranging) fires laser pulses and measures the time for each
pulse to return after bouncing off a surface. This gives a cloud of 3-D range measurements.

### Math
One laser pulse fired at azimuth $\alpha$ and elevation $\beta$ returns after time $t$.
Range:
$$r = \frac{c \cdot t}{2}$$

3-D hit point in sensor frame:
$$\begin{pmatrix} x \\ y \\ z \end{pmatrix} = r \begin{pmatrix} \cos\beta \cos\alpha \\ \cos\beta \sin\alpha \\ \sin\beta \end{pmatrix}$$

Repeating for thousands of angles per second builds a **point cloud** — a set of
$(x, y, z)$ measurements of the surrounding world.

### Real-life example
The LIDAR dome on a self-driving car spins at 10–20 Hz and paints a 3-D picture of every
object within 100 m. The sensor in this project is a **Livox LiDAR** — a solid-state
sensor (no spinning motor, uses prism-based scanning). It was mounted on a survey vehicle
inside a Hong Kong shield tunnel. The dataset contains one ROS bag: `Shield_tunnel1_gamma-001.bag`.

| Bag statistic | Value |
|--------------|-------|
| Duration | 542.74 s (9 min) |
| LiDAR scans | 5,427 |
| IMU samples | 109,966 (Livox IMU) |
| Total LiDAR points extracted | 128,315,535 |
| File size | 4.5 GB |

### Implication in this project
These 128 million points are the **ground truth for the tunnel's shape** — the bore
cross-section, the floor level, the rail positions.

### Honest gap — there is only ONE bag for ONE run; the other 9 runs have no bag

The dataset has 10 Shield tunnel runs in the pose logs but only one bag file. The bore
cross-section is derived from this single run. The assumption is that a shield tunnel's
bore is manufactured to tight tolerances (every ring cast from the same mould), so one
cross-section is representative of all 351 m. The cross-section CV < 5% across 200 slices
supports this, but it is validated from the simulated mesh — not from comparing the bore
at km 0 to km 351 in the real bag.

### Honest gap — the Livox is NOT a spinning LiDAR

The Livox uses a **non-repetitive scan pattern** that covers the field of view over time
rather than in a single sweep. This is different from the uniform 16-beam ring used in
the RL simulation. The Livox is used for DATA CAPTURE only; the simulated sensor is a
separate simplified model. The gap between these two sensor types contributes to the
sim-to-real sensor gap.

---

## 2.2 The pose logs — SLAM output from the survey vehicle

### What it is
SLAM (Simultaneous Localisation and Mapping) fuses LiDAR point clouds with IMU data to
produce a consistent trajectory estimate in a world-fixed coordinate frame. The output is
saved as 15 `.txt` files — one per run — each a pose log.

### Math
Each file row contains:
$$t_k \quad x_k \quad y_k \quad z_k \quad q_{x,k} \quad q_{y,k} \quad q_{z,k} \quad q_{w,k}$$

Positions are in metres in a world frame. The quaternion $(q_x, q_y, q_z, q_w)$
encodes the sensor orientation as a unit quaternion. For this dataset, **all quaternions
are zero** — orientation was not recorded in the SLAM output.

In 2-D, the unicycle kinematic model (used to build the centerline) integrates:
$$x_{k+1} = x_k + v_k \Delta t \cos\theta_k, \quad y_{k+1} = y_k + v_k \Delta t \sin\theta_k$$

### Real-life example
A ship's log that records position every few seconds using GPS and compass. SLAM is the
equivalent system for underground use — no GPS, so it uses the LiDAR to match features
across consecutive scans (loop closure) to correct drift. The resulting trajectory is
accurate to ~0.1–0.5 m.

### Implication in this project
These 353 pose nodes (after processing) define the **centreline** — the geometric spine
of the simulation environment.

### Honest gap — we do not know which SLAM algorithm produced the pose logs

The data was provided as pre-processed `.txt` files. The SLAM algorithm, its
hyperparameters, and its loop-closure method are unknown. This means we cannot
independently verify the accuracy of the SLAM output, only validate its consistency
(timestamps monotone, speed < 5 m/s, no static stretches > 10 rows). This is a data
provenance gap for a reproducible benchmark.

### Honest gap — the centreline is the VEHICLE PATH, not the bore axis

The pose logs record where the survey vehicle drove, not the geometric center of the
bore. If the vehicle drove 0.3 m to the left of the bore center (which is plausible —
vehicles follow the floor surface, not the geometric center), then the simulation's
centerline is offset from the true bore axis by ~0.3 m. The validation suite detects
and reports this offset; it is not treated as an error. But it means the simulated
"left wall" is ~0.3 m closer than the "right wall" in the vehicle-centered frame.

---

# Phase 3 — The Geometry: From Data to a Mathematical Tunnel

---

## 3.1 Arc-length parameterisation of the centreline

### What it is
The 353 pose log nodes are connected into a polyline. Instead of indexing by node
number, we parameterise by **arc-length** $\bar{s}$ — the cumulative distance
along the curve from the entrance.

### Math
Segment lengths:
$$\ell_k = \|\mathbf{p}_{k+1} - \mathbf{p}_k\|$$

Cumulative arc-length at node $k$:
$$s_k = \sum_{j=0}^{k-1} \ell_j, \quad s_0 = 0, \quad L = s_{N-1} = 351.30 \text{ m}$$

Position at query arc-length $\bar{s}$ (where $s_k \leq \bar{s} < s_{k+1}$):
$$\mathbf{p}(\bar{s}) = \mathbf{p}_k + \frac{\bar{s} - s_k}{\ell_k}(\mathbf{p}_{k+1} - \mathbf{p}_k)$$

Unit tangent:
$$\hat{\mathbf{t}}(\bar{s}) = \frac{\mathbf{p}_{k+1} - \mathbf{p}_k}{\ell_k}$$

Left normal (rotate tangent 90° counter-clockwise):
$$\hat{\mathbf{n}} = (-\hat{t}_y,\; \hat{t}_x)$$

### Real-life example
A road signed "km 5.3 from city centre" uniquely identifies a location regardless of
road bends. Arc-length does the same: $\bar{s} = 200$ m is one and only one physical
location in the tunnel.

### Implication in this project
Success is $\bar{s} \geq 0.9 \times 351.30 = 316.2$ m. Crash is $|d| > 2.576$ m.
These conditions are clean and unambiguous in arc-length coordinates.

### Honest gap — the projection is not unique at high curvature or large $|d|$

The function `project(q)` finds the nearest foot-point on the polyline for any query
point $\mathbf{q}$. At the outside of a sharp bend, a point far from the centreline
might project onto the wrong segment. For this specific tunnel (radius of curvature
$\approx 750$ m), a point at $|d| = 2.8$ m is displaced by $d/R \approx 0.004$ rad
in arc-angle — well within one 1 m segment. The projection is therefore safe here but
would fail in a sharply curved tunnel. This is not validated; it is an assumed property
of the tunnel's gentle curvature.

---

## 3.2 The signed lateral offset $d$

### What it is
$d$ measures how far the robot is to the left or right of the centreline, with sign.

### Math
Given robot position $\mathbf{q}$ and foot-point $\mathbf{f}$ on the centreline with
unit tangent $\hat{\mathbf{t}}$:

$$d = \hat{t}_x (q_y - f_y) - \hat{t}_y (q_x - f_x)$$

This is the 2-D cross product of the tangent with the displacement. Positive $d$ = left
of centreline (by convention of the left-normal direction), negative = right.

Crash condition: $|d| > d_\text{bore} - 0.25\,\text{m} = 2.826 - 0.25 = 2.576\,\text{m}$.

### Real-life example
Lane-keeping on a motorway. The dashed line is the centreline. Your offset from it is $d$.
Drifting $d > \text{lane width}/2$ means you're in the next lane. For a legged robot in
a tunnel, the "next lane" is the wall — a crash.

### Honest gap — the 0.25 m safety margin is an engineering choice, not a calibrated value

The 0.25 m margin represents an estimate of the B2's body half-width including leg swing.
The actual B2 body is 0.45 m wide, legs add ~0.10 m on each side → 0.575 m total footprint
half-width. The 0.25 m margin is therefore SMALLER than the actual robot half-width. The
simulation declares a crash when the geometric centre of the robot (treated as a point)
exceeds $d = 2.576$ m, but a real B2 would start touching the wall when its centre is at
$d = 2.826 - 0.575 = 2.251$ m. There is a 0.325 m gap between the declared crash
boundary and the real one. A robot trained in this environment has learned to treat walls
as if they were further away than they really are.

---

## 3.3 The bore cross-section from LiDAR

### What it is
The tunnel's cross-section shape — the profile you see looking down the tunnel axis —
is extracted from the real bag scan data, not assumed to be circular.

### Math
For all LiDAR points with $|x_\text{sensor}| < 4$ m (near-field slab, roughly
perpendicular to forward motion), convert each point to polar coordinates in the sensor's
$(y, z)$ plane:

$$r_i = \sqrt{y_i^2 + z_i^2}, \quad \theta_i = \text{atan2}(z_i, y_i)$$

Bin by $\theta$ in 2° steps. For each bin, take the **95th percentile of $r$** — robust
to cables, conduits, and people inside the bore — as the wall radius at that angle:
$$R(\theta) = \text{percentile}_{95}\{r_i : \theta_i \in [\theta - 1°, \theta + 1°]\}$$

Derived dimensions:
| Dimension | Value |
|-----------|-------|
| Horizontal width ($R(0°) + R(180°)$) | 5.65 m |
| Vertical height | 6.36 m |
| Top arch radius | 3.03 m |
| Half-width used in RL simulation | 2.826 m |

### Real-life example
Imagine shining a torch in every direction from the tunnel's centre and measuring how
far the beam goes before hitting the wall. The 95th-percentile trick means the occasional
metal pipe or cable doesn't fool you into thinking the wall is right there.

### Honest gap — the bore is NOT constant width; we assume it is

The simulation uses this single profile swept uniformly along all 351 m. Real shield
tunnels have ±10–20 mm diameter variation from ring-to-ring tolerances and soil pressure
variation. We did not measure per-location bore variation from the bag. The assumption of
constant width is physically reasonable but unverified. The cross-section CV < 5% across
200 mesh slices validates internal consistency of the MESH, not that the bore width is
truly constant in the real tunnel.

---

# Phase 4 — The Sensors: Imperfect Eyes and Drifting Memory

---

## 4.1 The 2-D LiDAR sensor model

### What it is
The simulated robot has a 16-beam 2-D LiDAR: it fires rays equally spaced around a
horizontal ring, hits the nearest wall, adds Gaussian noise.

### Math — ray-casting
For beam $k$ at global angle $\phi_k = \theta + \delta_k$ (robot heading $\theta$,
beam offset $\delta_k = k \cdot 2\pi/16$), ray from origin $\mathbf{o}$:

$$\text{ray}(t) = \mathbf{o} + t \hat{\mathbf{u}}_k, \quad \hat{\mathbf{u}}_k = (\cos\phi_k, \sin\phi_k)$$

Intersection with wall segment $\mathbf{a} + s(\mathbf{b}-\mathbf{a})$:

Let $\hat{\mathbf{u}}^\perp = (-u_y, u_x)$. Then:

$$s = \frac{(\mathbf{o}-\mathbf{a})\cdot\hat{\mathbf{u}}^\perp}{(\mathbf{b}-\mathbf{a})\cdot\hat{\mathbf{u}}^\perp}, \quad t = \frac{(\mathbf{b}-\mathbf{a})\times(\mathbf{o}-\mathbf{a})}{(\mathbf{b}-\mathbf{a})\cdot\hat{\mathbf{u}}^\perp}$$

Valid hit: $s \in [0,1]$, $t > 10^{-6}$. Returned range: $\min(t_\text{valid hits},\, r_\text{max})$.

**Noise model:**
$$\tilde{r}_k = r_k + \epsilon_k, \quad \epsilon_k \sim \mathcal{N}(0,\, \sigma_r^2), \quad \sigma_r = 0.05\,\text{m}$$

### Real-life example
A bat uses echolocation — one pulse, one range measurement, Gaussian-ish noise from
the bat's ear. Our robot is doing the same in 16 directions simultaneously, 10 Hz,
with ±5 cm noise.

### The featureless corridor problem
In a **straight, uniform** section, all 16 beams give almost the same reading regardless
of whether $\bar{s} = 100$ m or $\bar{s} = 200$ m. The LiDAR tells the robot how far the
walls are (lateral state), not how far along it has gone (longitudinal state). This is why
the tunnel's real curvature (20 m lateral drift over 351 m) matters — at a bend, left and
right ranges become asymmetric, which is the only landmark that encodes longitudinal
position.

### Honest gap 1 — the simulated LiDAR noise was NOT calibrated from the real bag

The Livox LiDAR specification states ±2 cm accuracy at 20 m range. Our simulated
$\sigma_r = 5$ cm is **2.5× the spec**. This was a deliberate choice to make the task
harder and the policy more robust. But the empirical noise distribution from the real
bag was not measured and compared to 5 cm. The validation suite uses a different noise
model ($\sigma = 0.01 + 0.002r$ m) for the synthetic cloud. These inconsistencies should
be acknowledged.

### Honest gap 2 — the simulated LiDAR is 2-D only; real sensors are 3-D

The real Livox covers a 3-D field of view. The simulation collapses to a 2-D horizontal
ring. Lost information: floor obstacles, steps, overhanging elements, the tunnel grade.
A B2 navigating on the real floor encounters sleepers (0.22 m tall) with its legs — the
2-D LiDAR does not detect these. The simulation handles this by keeping sleepers as
collidable geoms in 3-D physics but invisible to the policy's 2-D sensor.

### Honest gap 3 — no beam dropout, no multipath, no dust

Underground environments have dust, water droplets, and specular surfaces (polished rail
heads). Real LiDARs in these conditions have beam dropouts (some beams return no signal)
and multipath returns (rail reflection gives a false wall reading behind the real wall).
None of these are modelled. The simulated sensor is cleaner than any real underground
deployment.

---

## 4.2 Odometry drift — why dead-reckoning accumulates unbounded error

### What it is
Dead-reckoning integrates measured velocity over time to track position. Every noisy
measurement accumulates. Crucially, the noise has two components: random noise that
averages out (zero mean) and a constant per-episode **bias** that does NOT average out.

### Math
True velocity $(v, \omega)$ is corrupted by:

$$\tilde{v}_k = v_k \underbrace{(1 + \mathcal{N}(0, \sigma_\text{vrel}^2))}_\text{relative noise} + \underbrace{\mathcal{N}(0, \sigma_\text{vabs}^2)}_\text{additive noise} + \underbrace{b_v}_\text{per-episode bias}$$

$$\tilde{\omega}_k = \omega_k + \mathcal{N}(0, \sigma_\omega^2) + b_\omega$$

Per-episode bias (drawn ONCE at episode start, stays constant):
$$b_v \sim \mathcal{N}(0, \sigma_{b_v}^2), \quad b_\omega \sim \mathcal{N}(0, \sigma_{b_\omega}^2)$$

| Parameter | Value | Physical meaning |
|-----------|-------|-----------------|
| $\sigma_\text{vrel}$ | 0.05 | 5% multiplicative speed error per step |
| $\sigma_\text{vabs}$ | 0.02 m/s | additive random noise per step |
| $\sigma_\omega$ | 0.035 rad/s | yaw-rate random noise per step |
| $\sigma_{b_v}$ | 0.02 m/s | constant speed bias across episode |
| $\sigma_{b_\omega}$ | 0.017 rad/s | constant yaw-rate bias across episode |

**Heading error growth from bias alone** after $N$ steps at $\Delta t = 0.1$ s:

$$\sigma_\theta^{b}(N) = \sigma_{b_\omega} \cdot N \cdot \Delta t$$

At $N = 3000$ steps: $\sigma_\theta^{b} = 0.017 \times 3000 \times 0.1 = 5.1$ rad — more
than a full rotation. Dead-reckoning alone is useless after a few minutes.

### Real-life example
Counting steps in the dark: every step you count is ±1 step accurate (random noise). But
if your stride is consistently 0.9 m instead of 1.0 m (constant bias), after 300 steps
you think you've walked 270 m when you've actually walked 300 m. That 30 m error doesn't
average out — it grows.

### The key insight — the bias violates the Markov property

The bias $b_\omega$ is the SAME constant throughout the entire episode. This means
observation $\tilde{\omega}_t$ at step $t$ is statistically correlated with
$\tilde{\omega}_{t-1}$ through the shared hidden variable $b_\omega$. The observation
process is NOT Markovian in state $(x,y,\theta)$ alone:

$$O(\tilde{\omega}_t | s_t, a_{t-1}) \text{ depends on } b_\omega \text{ which is shared with } O(\tilde{\omega}_{t-1} | s_{t-1}, a_{t-2})$$

**Frame-stacking is the practical response:** by stacking $K=8$ consecutive observations,
the network can in principle learn to estimate $b_\omega$ from the pattern
$\{\tilde{\omega}_k - \omega_k^\text{commanded}\}_{k=t-7}^{t}$. This is a good enough
approximation in practice (all 5 seeds converge) but not theoretically exact. A Kalman
filter with $b_\omega$ as an additional state variable would be the correct solution.

### Honest gap — the noise parameters are not calibrated from B2 hardware

These values define a "moderate difficulty" task level — not measured from real B2 logs.
The B2 uses proprioceptive leg-kinematic odometry, not wheel encoders. The error
characteristics of legged odometry are different (foot slip on sloped surfaces, bounce
at high gait frequencies). The Gaussian model is a simplification.

---

# Phase 5 — The RL Task

---

## 5.1 State, observation, and action spaces

### The complete POMDP mapping

| Quantity | Symbol | Dimension | Who sees it |
|----------|--------|-----------|-------------|
| True position | $(x,y)$ | 2 | Nobody (not observed) |
| True heading | $\theta$ | 1 | Oracle only |
| True arc-length progress | $\bar{s}$ | 1 | Oracle only |
| True lateral offset | $d$ | 1 | Oracle only |
| Noisy LiDAR scan | $[\tilde{r}_0, \ldots, \tilde{r}_{15}]$ | 16 | All agents |
| Noisy odometry | $(\tilde{v}, \tilde{\omega})$ | 2 | All agents |

**Observation vector** (GNSS-denied agent):

$$\mathbf{o}_t = \left[\frac{\tilde{r}_0}{r_\text{max}}, \ldots, \frac{\tilde{r}_{15}}{r_\text{max}},\; \frac{\tilde{v}}{v_\text{max}},\; \frac{\tilde{\omega}}{\omega_\text{max}}\right] \in \mathbb{R}^{18}$$

All values normalised to approximately $[-1, 1]$ for stable neural network training.

**Action vector:**
$$\mathbf{a}_t = [v_t, \omega_t], \quad v_t \in [0,\; 2.0]\;\text{m/s}, \quad \omega_t \in [-1.5,\; 1.5]\;\text{rad/s}$$

**Why $[v, \omega]$ and not joint torques?** This is the standard high-level locomotion
command interface for the Unitree B2. A real robot exposes exactly this API. Swapping the
simulated unicycle integrator for the real B2 controller is a one-function change
(`_apply_dynamics` in `tunnel_env.py:140`).

### Real-life example
A taxi driver's inputs to the car are throttle and steering angle — analogous to $v$ and
$\omega$. They never send torque commands to individual wheel cylinders. The RL agent is
the driver; the B2's locomotion stack is the car's drivetrain.

### Honest gap — the unicycle model ignores body dynamics, grade, and leg slip

The unicycle: $\dot{x} = v\cos\theta$, $\dot{y} = v\sin\theta$, $\dot{\theta} = \omega$.
This is a point-mass model with no inertia, no minimum turning radius, no slip. The real
B2 has mass 65 kg, takes ~1 s to reach full speed, cannot turn in place at the same
angular rate at all speeds, and slips on the 2.31% downhill grade. The dynamics gap
between unicycle and real B2 is not characterised.

---

## 5.2 The reward function — every term justified

### Math
$$r_t = \underbrace{0.80 \cdot r_t^\text{term}}_{\text{sparse, big}} + \underbrace{0.20 \cdot r_t^\text{shape}}_{\text{dense, small}}$$

**Terminal reward** (issued once at episode end):

$$r_t^\text{term} = \begin{cases} +1.0 & \bar{s}_t \geq 316.2\,\text{m} \quad (\text{success}) \\ -1.0 & |d_t| > 2.576\,\text{m} \quad (\text{crash}) \\ -0.5 & t \geq 4000 \quad (\text{timeout}) \end{cases}$$

**Shaping reward** (every step — the RATCHET):

$$r_t^\text{shape} = \underbrace{5.0 \cdot \frac{\max(0,\; \bar{s}_t - \bar{s}^\text{max}_{t-1})}{L}}_{\text{ratchet progress}} - \underbrace{0.5 \cdot \frac{|d_t|}{d_\text{bore}} \cdot \frac{\Delta\bar{s}_t^+}{L}}_{\text{centering cost}} - \underbrace{0.002 \cdot (|\Delta v_t| + |\Delta\omega_t|) \cdot \Delta t}_{\text{jerk cost}}$$

where $\Delta\bar{s}_t^+ = \max(0, \bar{s}_t - \bar{s}^\text{max}_{t-1})$ is new ground
covered beyond the personal record.

### Why the ratchet exists

Without ratchet, the agent could oscillate forward and back, earning progress reward on
each forward pass. The ratchet makes forward progress a **one-time payoff per metre**:
once you've covered metre 200, you never get paid for it again. The only way to earn
more is to push beyond 200 m.

Cumulative ratchet progress over a successful episode:
$$\sum_t \Delta\bar{s}_t^+ = \bar{s}^\text{max} \approx 0.9 \times 351 = 316\,\text{m}$$

Normalised: $316/351 \approx 0.9$. So $5.0 \times 0.9 = 4.5$ shaping reward for a clean
traverse. Times weight 0.20 = 0.9 shaping contribution. Success terminal = 0.80.
Total for clean success run $\approx 1.7$.

### Why timeout = $-0.5$, not $-1.0$

If timeout = crash penalty = $-1.0$, the agent has no preference between crashing
immediately or timing out. The breakeven coverage for timeout being better than crashing
is at:
$$\text{timeout breakeven: } 0.8 \times 0.5 = 5.0 \times 0.2 \times f \quad \Rightarrow \quad f = 0.4$$

So coverage > 40% makes a timeout better than crashing. The agent is incentivised to
push through the tunnel rather than crash early.

### Real-life example
A delivery driver's bonus: $+£100$ for completing the route (terminal success), $-£40$ if
they damage the van (crash penalty), $-£20$ if they run out of time (timeout). Every new
street they drive for the first time they get a small coin (ratchet). They can't farm
coins by driving back and forth on the same street — the coin per street is one-time only.

### Honest gap — no ablation study exists

The choices of $G_p = 5.0$, $C_c = 0.5$, $C_s = 0.002$, $K = 8$ stacking, 80/20 split
were made empirically. We do not know if $K=1$ or $K=16$ also converges, or if the ratchet
is even necessary (the tunnel may force monotone forward motion anyway due to wall collisions
cutting off retreat). No ablation study was run. This is expected for a benchmark paper
(the contribution is the environment), but a reviewer may ask.

---

## 5.3 Frame-stacking — the POMDP memory approximation

### What it is
The observation at time $t$ is 18-dimensional. Because the bias is a hidden persistent
variable, a single observation is not sufficient to infer the system state. **Frame-stacking**
concatenates the last $K$ observations into a single input to the policy network:

$$\tilde{\mathbf{o}}_t = [\mathbf{o}_{t-K+1}, \ldots, \mathbf{o}_{t-1}, \mathbf{o}_t] \in \mathbb{R}^{K \times 18}$$

With $K = 8$ and $\Delta t = 0.1$ s: the policy sees 0.8 s of history. Input dimension:
$8 \times 18 = 144$.

### Why this approximates POMDP belief

The Bayesian belief update:
$$b'(s') = \eta \cdot O(o \mid s') \sum_s T(s' \mid s, a) b(s)$$

needs the full distribution $b(s)$. Frame-stacking uses the raw observation history
as a computationally cheap proxy. The policy network learns to extract whatever
information the history contains — e.g., if $(\tilde{\omega}_k - \omega_k^\text{cmd})$
has been consistently positive for 8 steps, the bias $b_\omega > 0$ and the robot is
turning more than commanded.

### Honest gap — 0.8 s of history cannot correct for 300 s of bias drift

The heading drift from bias after $T = 3000$ steps (300 s):
$$\sigma_\theta^b = 0.017 \times 3000 \times 0.1 = 5.1\,\text{rad}$$

Eight steps provide at best:
$$\sigma_\theta^{b,\text{est}} = 0.017 \times 8 \times 0.1 = 0.0136\,\text{rad}$$

The frame-stack can detect early-episode bias trend but cannot measure 300 s of
accumulated drift. The policy compensates by learning a LiDAR-based reactive behaviour
that does not NEED to track heading accurately — it steers by wall proximity, not by
dead-reckoned heading. Frame-stacking helps with short-term velocity estimation, not
long-term position recovery.

---

## 5.4 PPO — the algorithm

### What it is
Proximal Policy Optimisation is an on-policy policy-gradient RL algorithm. It learns
a policy $\pi_\theta(\mathbf{a}|\mathbf{o})$ and a value function $V_\phi(\mathbf{o})$
by repeatedly: (1) collecting experience under the current policy, (2) computing how
good each action was relative to what was expected, (3) updating the policy to do better,
(4) limiting how much the policy changes in one step.

### Math
**Generalised Advantage Estimation (GAE):**

$$\hat{A}_t = \sum_{k=0}^{T-t} (\gamma\lambda)^k \delta_{t+k}, \quad \delta_t = r_t + \gamma V_\phi(\mathbf{o}_{t+1}) - V_\phi(\mathbf{o}_t)$$

$\gamma = 0.999$ (high discount — tunnel traversal takes up to 300 s), $\lambda = 0.95$.

**Why $\gamma = 0.999$ and not $0.99$?** The effective planning horizon is:
$$H_\text{eff} = \frac{1}{1-\gamma} \approx 1000\,\text{steps} = 100\,\text{seconds}$$

At $v_\text{max} = 2$ m/s this horizon covers $100 \times 2 = 200$ m — roughly half the
tunnel. At $\gamma = 0.99$, the horizon is 10 s = 20 m — the agent is myopic and cannot
"see" the success reward at the far end.

**PPO clipped objective:**

$$\mathcal{L}^\text{CLIP}(\theta) = \mathbb{E}_t\left[\min\left(\rho_t \hat{A}_t,\; \text{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\hat{A}_t\right)\right]$$

$\rho_t = \frac{\pi_\theta(\mathbf{a}_t|\mathbf{o}_t)}{\pi_{\theta_\text{old}}(\mathbf{a}_t|\mathbf{o}_t)}$, $\epsilon = 0.2$.

The clip: if the new policy differs from the old by more than 20%, stop applying
gradient. This prevents catastrophic forgetting of working behaviours.

**Architecture:** MLP $[256, 256]$ for both policy and value networks.
10 parallel environments during training ($n\_envs = 10$), vectorised via `DummyVecEnv`.

### Real-life example
Training a dog by consistently rewarding good choices but never rewarding so strongly
that the dog forgets what it already knew. PPO's clip is the measured, patient trainer.

### Honest gap — why PPO and not a baseline comparison?

We have no result for: (a) random policy, (b) wall-following heuristic, (c) SAC or TD3.
A naive wall-following controller (maintain equal left/right LiDAR readings, drive at
constant speed) might achieve 90% coverage in this specific tunnel because the tunnel
is nearly straight and wide. If wall-following works, PPO adds no value over a 1950s
algorithm. **This comparison does not exist in the current work.**

---

## 5.5 The oracle — upper bound with a known caveat

### What it is
The oracle agent observes the TRUE state $(s, d, \theta)$ at every step. It uses a
proportional controller:

$$v_t = v_\text{max}, \quad \omega_t = K_d \cdot d_t + K_h \cdot \text{wrap}(\theta_t - \theta_\text{tunnel}(\bar{s}_t))$$

### The honest result
Oracle: **100% success**, ~90.05% coverage across 5 seeds, 100 episodes each.

GNSS-denied PPO: **100% success** (after ~1,000 episodes of training), ~90.0% coverage.

**The gap is zero in final performance. The cost of GNSS denial is in sample efficiency,
not asymptotic success.** The oracle reaches 100% on episode 1. The GNSS-denied agent
needs ~1,000 training episodes. A real robot with 1 hour of runtime at 5 min per episode
gets 12 episodes — not enough to converge. That is the real cost.

### Important honest caveat — the oracle is NOT the true optimal policy

The oracle drives at FULL SPEED everywhere, including through bends. At a bend, the PD
controller oscillates slightly around the centreline as it corrects heading error while
simultaneously correcting lateral drift. A true time-optimal controller would slow down
at bends and maximize speed on straight sections. So "oracle = upper bound" is slightly
imprecise — it is "upper bound given full state access and a proportional controller."
The true optimal policy would be faster. Since both achieve 100% success and ~90%
coverage, the distinction doesn't affect the metric, but should be stated honestly.

### The dangerous question: "Both achieve 100% — so what was the point?"

The point is the ENVIRONMENT, not the 100% result. Subterra provides a validated
sandbox where researchers can study GNSS-denied navigation. The 100% result proves:
"the environment is well-specified enough for standard algorithms to learn in." Future
work uses harder settings (narrower bore, dynamic obstacles, longer tunnels) where the
gap between oracle and GNSS-denied opens up. The current result is a floor, not a ceiling.

---

## 5.6 The 5-seed convergence result — honest reporting

**All 5 seeds reach rolling-100 coverage ≥ 90%.** Convergence episodes:

| Seed | Episodes to converge |
|------|---------------------|
| 0 | ~1,000 |
| 1 | ~2,800 |
| 2 | ~1,000 |
| 3 | ~1,000 |
| 4 | ~1,000 |

Seed 1 is an **outlier** — 2.8× slower than the others. The headline "~1,000 episodes"
is the median, not the maximum. The correct statement: "Median convergence ~1,000 episodes;
all 5 seeds converge by 3,000 episodes." Seed 1 was excluded from some coverage plots
due to axis-scale mismatch; this should be stated explicitly in the paper.

---

# Phase 6 — The Validation: Every Category Honestly Explained

---

## V1 — Global Geometry (PASS)

**What:** Overall tunnel dimensions match LiDAR metadata.

- Arc-length: $L = 351.30$ m. Measured from centerline CSV.
- Max curvature: $\kappa_\text{max} < 0.5$ m⁻¹. Checked: any kink in the polyline would
  cause a discontinuous observation jump.
- No step > 2.0 m in the resampled centerline (validates 1 m resampling).

**Honest gap:** The Z range is validated by comparing centerline CSV to raw pose log
extrema. But the Z smoothing (161-point moving average) was applied BEFORE the
`PRESERVE_Z_RANGE` rescaling. The smoothed-and-rescaled Z profile is guaranteed to span
exactly 8.118 m but the individual Z values may differ from the raw SLAM poses by up to
±0.5 m at any local point.

---

## V2 — Cross-Section Fidelity (PASS — but requires careful interpretation)

**What:** 200 perpendicular mesh slices are compared to the LiDAR-derived profile $R(\theta)$.

$$\text{residual}_i = \frac{1}{180}\sum_{j=1}^{180}|r_\text{mesh}(\theta_j, s_i) - R(\theta_j)|$$

Mean residual: **0.054 m** (threshold: 0.15 m). Cross-section width CV < 5%.

**The honest gap — the same $R(\theta)$ built the mesh AND validates it:**

The mesh is built by sweeping $R(\theta)$ along the centreline. The validation checks
if the mesh slice matches $R(\theta)$. The non-zero residual (0.054 m) comes from:
1. Mesh discretization (triangular facets don't exactly match the smooth profile)
2. The slice cut at arbitrary angle through a discretized mesh

This does NOT measure whether $R(\theta)$ itself matches the real bore. It measures
whether the meshing procedure preserved $R(\theta)$ faithfully. The real validation
(does $R(\theta)$ match the raw bag?) is done separately in V10-V15.

---

## V3 — Mesh Integrity (PASS)

**What:** Wall meshes are topologically valid — no holes, no self-intersections.

For a closed shell (sphere-like surface):
$$\chi = V - E + F = 2$$

For a tube with two open ends (cylinder-like):
$$\chi = V - E + F = 0, \quad \text{boundary loops} = 2$$

Checked: inner wall $\chi = 0$, 2 boundary loops; outer wall same. No zero-area faces,
no duplicate vertices, $< 0.01\%$ self-intersecting faces.

**Why this matters physically:** A non-manifold mesh means MuJoCo's BVH collision tree
has undefined behaviour — it might let the robot pass through the wall at the non-manifold
edge, invalidating every crash detection result.

---

## V4 — Topology (PASS)

**What:** Tunnel is one connected component; the two ends are the only boundaries.

BFS over face-adjacency graph: one component. Two boundary loops (portal + far end).

**Honest gap:** We check the MESH topology, not the NAVIGABLE SPACE topology. The mesh
being connected doesn't mean the robot can navigate from one end to the other — topology
of the free space (inside the bore) is a separate concept. The traversability check (V8)
covers that.

---

## V5 — 2-D Projections (WARN — 94.4%)

**What:** Top-down XY projection of mesh walls matches the pose-log footprint.

The tunnel's 3-D mesh is rasterised into a 2-D grid (0.1 m cells). The real pose log's
convex hull is overlaid. IoU between rasterised walls and pose-log hull must be ≥ 95%.

**WARN root cause:** The pose logs end 2–3 m before the far end cap of the mesh. The
simulation extends the tunnel to the extrapolated end; the pose data doesn't cover those
final metres. The IoU drops to 94.4% because of this 2–3 m gap.

**Critical question from a reviewer:** "If the tunnel extends beyond where you have data,
isn't that last segment invented?" YES. The final 2–3 m of the simulation (the end cap)
has no real sensor data behind it. However, the success threshold (316 m) is 35 m before
the end cap — so the robot is never required to navigate into the unvalidated region.

---

## V6 — XYZ Structure (PASS)

**What:** The centreline's 3-D statistics are physically realistic.

- Z span: 8.118 m (exactly matches raw Shield pose log range — guaranteed by `PRESERVE_Z_RANGE`).
- Grade: $g = 8.118 / 351.30 = 2.31\%$ (< 3% Hong Kong MTR limit).
- Z smoothness: max $|z_{k+1} - 2z_k + z_{k-1}| = 0.019$ m (< 0.05 m threshold).

**Honest gap:** `PRESERVE_Z_RANGE` guarantees the SPAN is correct; it does not
guarantee the SHAPE of the Z profile matches the raw SLAM data at each point. The 161-point
moving average creates a smoothed Z curve that spans 8.118 m but individual Z values may
deviate from SLAM by ±0.5 m at any point. This is intentional (smooth grade), but means
the per-location Z height in the simulation is NOT validated against the real tunnel Z.

---

## V7 — Collision Clearance / Track Furniture (WARN — 80.2%)

**What:** Every sleeper, rail, fastener physically fits inside the bore.

The sleeper half-length (0.9725 m) + 0.15 m clearance must be ≤ bore half-width at
floor level: $1.12 \leq 2.35$ m. ✓

**WARN root cause:** The fastener clips (visual-only, $\text{contype}=0$, cannot
trigger collision) have bounding boxes that slightly exceed the formal validation polygon
at the tightest bend sections. Since they are visual-only geoms, there is no physical
interference. The WARN reflects the validation framework being more conservative than
the physics engine.

---

## V8 — Traversability (WARN — 80.0%)

**What:** A robot of B2 dimensions ($0.50 \times 0.70$ m) clears every cross-section.

At each of 200 slices: minimum inscribed width ≥ 2.5 m, height ≥ 2.0 m.

Actual bore: width 4.70 m, height 4.86 m — both far exceeding gates.

**WARN root cause:** The 2-D raster resolution (0.1 m) makes the rail seat notches
in the sleeper profile appear to protrude into the robot's floor-level polygon. This is
a rasterisation artifact. In 3-D MuJoCo physics, the kinematic B2 traverse covers the
full 351 m without any collision — this is direct evidence that traversability is not
a real problem.

**This is the most dangerous WARN.** A reviewer will say "traversability is THE critical
property and you only score 80%." Your defence: the B2 kinematic simulation is direct
traversability evidence; the 80% is a 2-D raster artifact, not a 3-D reality.

---

## V9 — Visibility (PASS — 98.2%)

**What:** 98.2% of LiDAR rays cast from 40 sensor poses hit a wall at a physically
plausible range ($r \in [0.1, 30]$ m).

Only 1.8% of rays miss — these are the end-cap-directed beams at the portal and far-end
poses, where the ray exits through the open end before hitting a wall. This is physically
correct (the tunnel is open at both ends), not a sensor failure.

---

## V10 — Point Cloud Quality (PASS)

**What:** The real bag's extracted point cloud is internally consistent.

- 128M points, density CV < 0.5, outlier fraction < 0.5%, non-zero intensity.

This validates the bag as a quality capture. It does NOT validate that the bag cloud
matches the mesh — that is V11–V15.

---

## V11 — Point Cloud Surface Error (PASS — 2.46 cm) — THE KEY CLAIM WITH ITS HONEST LIMITATION

**What:** How close is the simulated tunnel geometry to the real tunnel?

**Math:**
1. Generate synthetic cloud by ray-casting from 353 centreline poses (64 rays each,
   noise $\sigma = 0.01 + 0.002r$ m).
2. For each synthetic point $\mathbf{p}_i$, compute exact point-to-triangle distance
   to the reference mesh (OBJ files):
   $$e_i = \min_{\triangle \in \mathcal{M}} d(\mathbf{p}_i, \triangle)$$
3. Report statistics.

| Metric | Value |
|--------|-------|
| Mean surface error | **2.46 cm** |
| Median | **0.99 cm** |
| 97.5th percentile | 10 cm |
| Fraction within 10 cm | **97.5%** |

**The critical honest limitation — this measurement is partially circular:**

The "reference mesh" $\mathcal{M}$ is the OBJ files generated by `generate_mujoco_tunnel.py`.
The synthetic cloud is generated by ray-casting inside MuJoCo, which uses the same OBJ
files as its geometry. The 2.46 cm measures:

1. Sensor noise (expected ~1.5 cm at typical ranges) ← the dominant source
2. Mesh discretisation (triangle facet size at ~1 m segments) ← small
3. Geometry reconstruction accuracy (how well $R(\theta)$ matches the real bore) ← **NOT measured here**

The true validation would require: registering the RAW BAG POINT CLOUD to the mesh and
measuring their agreement. This is blocked by non-registrability: the sensor-frame bag
cloud spans $110 \times 132 \times 65$ m while the mesh spans $26 \times 351 \times 13$ m.
Different aspect ratios mean rigid ICP cannot align them.

**What 2.46 cm actually proves:** The meshing pipeline is self-consistent to within 2.46 cm.
The bore profile $R(\theta)$ extracted from the bag was faithfully preserved in the mesh,
with only mesh discretization and sensor noise contributing to the gap.

**What it does NOT prove:** That the mesh walls are within 2.46 cm of where the real
tunnel walls are. The agreement between $R(\theta)$ and the real bore shape is bounded
by the bag measurement quality (Livox accuracy ±2 cm at relevant ranges), which would
add another ~2 cm in quadrature: $\sqrt{2.46^2 + 2^2} \approx 3.2$ cm realistic upper bound.

---

## V12 — Point Cloud Coverage (recall 0.74, precision 0.86)

**What:** Does the synthetic cloud cover the same volume as the real cloud?

Recall 0.74 means the synthetic cloud reaches 74% of the voxels the real cloud covers.
The gap is structural: the real bag sweeps wider arcs (back-facing Livox returns, off-axis
beams) that the 353-pose forward-facing synthetic scan does not capture.

**Honest gap:** The 26% missed coverage is not a failure of the geometry — it is a
coverage gap in the synthetic scan strategy. A richer synthetic scan (more poses, wider
beam angles) would increase recall.

---

## V13 — Pointwise Validity (95.7% PASS)

**What:** Each synthetic point passes four simultaneous validity tests.

$$s_\text{err}^i = \mathbf{1}[e_i \leq 3\sigma(r_i)], \quad \sigma(r) = 0.01 + 0.002r$$

95.7% of points pass all four gates (surface error, not outlier, sufficient density,
valid range). **PASS** (threshold 85%).

---

## V14 — Regional Analysis (CV = 0.18, PASS)

**What:** Surface error is consistent across all 12 axial bands.

CV = 0.18 < 0.30. Worst band: entrance (band 0) due to ICP edge effects. All other
bands within 3 mm of each other — the geometry is uniformly good along the full 351 m.

---

## V15 — Registration Quality (5/5 PASS)

**What:** The ICP registration pipeline recovers from large perturbations.

Five known perturbations (up to 10 m translation, 40° rotation) are applied to the
synthetic cloud and ICP recovery is measured: all 5 recovered to < 2 mm RMSE.

**Critical honest limitation:** This test proves ICP's ALGORITHM is robust when
registering a cloud to the same mesh that generated it. It does NOT prove ICP can
register the REAL bag cloud to the mesh — that registration is non-registrable (different
frame extents; curve RMSE = 99.9 m, final ICP residual 0.47 m). The stress test
validates the tool; it does not circumvent the fundamental non-registrability problem.

---

## V16 — Occupancy IoU = 0.72 (PASS)

**What:** 3-D voxel agreement between real bag cloud and simulation.

$$\text{IoU} = \frac{|A \cap B|}{|A \cup B|} = 0.72$$

0.72 is competitive for LiDAR-based map validation in tunnels (published range: 0.65–0.80).

**Why not higher?** The bag cloud includes floor returns, cable trays, scaffold, and
conduits — objects INSIDE the bore that the wall-only mesh does not model. These appear
in $A$ but not $B$, reducing the intersection.

**The honest truth:** If the real cloud contained only wall points (no internal clutter),
IoU would be higher. 0.72 with clutter is an underestimate of wall-to-wall agreement.

---

## V17 — XML Scene (PASS)

**What:** MuJoCo XML loads cleanly, correct geometry counts, coordinate frames consistent.

`mujoco.MjModel.from_xml_path()` succeeds. ngeom = 6,688, nlight = 4, all asset paths
resolve. Coordinate origin at portal = (0,0,0) in model frame.

---

## V18 — Texture Validation (PASS)

**What:** Wall texture matches real bolt-hole pattern. Floor reflectivity from real LiDAR intensity.

Procedural texture: 510×1020 px at 340 px/m. Dark local minima count (bolt holes) matches
expected count. Floor texture pixel distribution correlates with bag intensity histogram.

**Honest gap:** Textures are visual only — they have no effect on the RL policy or
collision detection. This validation matters for visual realism, not for the navigation task.

---

## V19 — Threshold Sensitivity (PASS 100%)

**What:** Pass/fail verdicts are stable when thresholds are tightened or loosened by ±20–50%.

All 18 experiments retested under $p \in \{0.5, 0.7, 0.9, 1.0, 1.1, 1.3, 1.5\}$ threshold
multipliers. Global score is monotone in $p$. No experiment flips from FAIL to PASS at
any $p$ value (would indicate gaming the threshold).

**Honest gap:** The 3 WARNs (V5, V7, V8) become outright FAILs when $p < 0.85$ (thresholds
tightened by 15%+). The system is robust to ±20% threshold perturbation, not to arbitrary
tightening. This is the correct level of robustness — you don't need 50% tighter thresholds
to still pass, and claiming otherwise would be suspicious.

---

## V20 — RNG Seed Stability (PASS 100%)

**What:** Results are consistent across 6 different random seeds.

All critical metrics have CV < 0.05 across 6 seeds. Per-experiment score scatter < ±2%.

---

# Putting It All Together

```
Real tunnel (HK MTR shield bore, 351 m, one bag captured)
    ↓  [extract_bag_ground_truth.py]
Cross-section profile R(θ) from 128M LiDAR points  +  LiDAR intensity floor texture
    ↓  [trajectory_analysis.py + join_trajectories.py]
353-node centreline, L=351.30 m, Z span=8.118 m, grade=2.31%
    ↓  [generate_mujoco_tunnel.py]
MuJoCo XML: swept bore wall, floor, 586 sleepers, BS113A rails, LED lighting
    ↓  [validation/run_all.py]
18 categories, 199 metrics: 2.46 cm surface error (self-consistent), IoU 0.72, 97.1%
    ↓  [task/tunnel_env.py + sensors.py + tunnel_geometry.py]
Gymnasium POMDP: obs=[16 noisy LiDAR, noisy v, noisy ω], action=[v, ω], dt=0.1 s
    ↓  [task/04_gnss_denied_rl/train.py — PPO, SB3, K=8 stack, 5 seeds]
All 5 seeds reach rolling-100 coverage ≥ 90% (median ~1000 episodes, seed 1 = 2800)
    ↓  [task/01_oracle/run_oracle.py]
Oracle (PD controller with true state): 100% success, ~90.05% coverage
```

---

# Key Numbers — Exact Values With Caveats

| Number | What it measures | Honest caveat |
|--------|-----------------|--------------|
| **351.30 m** | Tunnel arc-length | Vehicle path, not bore axis; bore axis offset ~0.3 m |
| **5.65 m** | Bore width | From ONE bag, ONE run; assumed constant along 351 m |
| **2.46 cm** | Surface error | Self-consistent mesh; measures discretization + noise, not real-bore agreement |
| **0.72** | Occupancy IoU | Includes internal clutter (cables, scaffold) reducing true wall-to-wall IoU |
| **199** | Validation metrics | 15 PASS, 3 WARN, 0 FAIL; V5/V7/V8 WARNs are rasterisation artifacts |
| **18** | Observation dims | 16 LiDAR (2-D ring, uniform) + 2 noisy velocities; real Livox is 3-D |
| **5/5 seeds** | Convergence | Median ~1000 episodes; seed 1 = 2800 episodes (outlier) |
| **100%** | Oracle success | PD controller with true state, not true time-optimal policy |
| **100%** | GNSS-denied success | After training; no baseline comparison (wall-following not tested) |

---

# The 10 Questions You Must Answer Without Hesitation

| # | Question | One-line answer | Full answer in |
|---|----------|----------------|---------------|
| 1 | "The 2.46 cm is circular — you compare the mesh to itself." | "It measures internal consistency + noise floor; bore-to-mesh accuracy is bounded by LiDAR spec (~2 cm)." | V11 above |
| 2 | "Both agents reach 100% — so GNSS denial costs nothing?" | "Cost is in learning speed: oracle converges episode 1; GNSS-denied needs ~1000 episodes." | §5.5 |
| 3 | "Does wall-following also work?" | "Untested — a gap. Likely works on straight sections; may fail at bends due to wall-tracking drift." | §5.4 honest gap |
| 4 | "Seed 1 took 2800 episodes, not 1000." | "Seed 1 is an outlier. All 5 converge ≤ 3000 episodes. Headline = median, not max." | §5.6 |
| 5 | "What SLAM was run on the bag?" | "Unknown — data provenance gap. Only position output was shared; orientation is zero." | §2.2 honest gap |
| 6 | "The centreline is the vehicle path, not the bore axis." | "Known 0.3 m offset. Validated and documented; asymmetric bore in simulation." | §2.2 and §3.1 |
| 7 | "The odometry bias violates Markov." | "Correct. Bias is hidden. Frame-stack is an approximation; Kalman filter with bias state is the exact solution." | §1.2 gap 1, §4.2 |
| 8 | "Traversability is WARN — how do you know the robot fits?" | "WARN is 2-D raster artifact. B2 kinematic traverse covers full 351 m in 3-D MuJoCo without collision." | V8 |
| 9 | "You train on one tunnel type — does it generalise?" | "Untested. Two other tunnel types in dataset (Tunneling_A, Tunneling_B) not yet simulated." | §Missing |
| 10 | "What would you change to deploy on a real B2?" | "Swap lidar_scan() for real Livox output; swap _apply_dynamics for B2 ROS command; add 3-D obstacle detection." | §Missing |

---

*Sources: `task/tunnel_env.py`, `task/sensors.py`, `task/tunnel_geometry.py`,
`task/04_gnss_denied_rl/train.py`, `mujoco/validation/VALIDATION_MASTER_REFERENCE.md`,
`CONTEXT.md`, `README.md`, `CITATION.cff`.*

*Also read: `DEVILS_ADVOCATE.md` — detailed gap analysis with full answers.*
