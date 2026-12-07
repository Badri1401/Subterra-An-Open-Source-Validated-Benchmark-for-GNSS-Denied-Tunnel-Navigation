# Devil's Advocate — Every Gap, Every Missing Question

> Purpose: Find every assumption that is wrong, every claim that is under-defended,
> every question the document does not answer, and every reviewer attack that
> has no rebuttal prepared. Read this BEFORE the presentation.
> Organized by the same phases as TEACH_ME.md.

---

# Phase 1 — The Problem

---

## GAP 1.1 — The state space has a hidden redundancy you haven't explained

**The document says:** true state is $(x, y, \theta, \bar{s}, d)$.

**The attack:** $\bar{s}$ and $d$ are NOT independent variables. Given $(x, y)$ and the
centerline geometry, you can compute $\bar{s}$ and $d$ exactly with the `project()`
function. So your "5-dimensional state" is actually a 3-dimensional state
$(x, y, \theta)$ with two derived coordinates bolted on. Why did you define it this way?

**The real answer you must give:** We define the state in $(\bar{s}, d, \theta)$ coordinates
because they are the *natural* coordinates for a tunnel navigation task. The agent's
success condition (`s >= 0.9L`) and crash condition (`|d| > drivable_half_width`) are
immediately readable in these coordinates. The $(x,y)$ representation is redundant but
geometrically equivalent — and $(x,y)$ are what the unicycle integrator tracks in code.

**Why this matters:** If you cannot explain this, the professor will think you don't
understand your own state space.

---

## GAP 1.2 — Your POMDP has deterministic dynamics — is it really a POMDP?

**The document says:** "dynamics are deterministic."

**The attack:** A POMDP with deterministic transitions $T(s'|s,a) = \delta(s' - f(s,a))$
is technically a degenerate POMDP. The entire uncertainty comes from the sensor noise
$O(o|s,a)$. Some would call this a "deterministic POMDP" or a "system with noisy
observations." The Bayes belief update becomes:

$$b'(s') = \eta \cdot O(o|s', a) \cdot \delta(s' - f(b_\text{mean}, a))$$

which collapses the belief distribution — you only need to track sensor uncertainty,
not dynamics uncertainty. Is this really the hard POMDP setting you claim?

**The real answer:** Yes, it is still a POMDP because the belief is non-trivial. Even
with deterministic dynamics, if you start with uncertainty about the state (which you
do — because you don't know your exact position when you start), that uncertainty
propagates. More importantly, the **per-episode odometry bias** ($b_v$, $b_\omega$)
is a hidden variable that persists throughout the episode and is never directly observable.
This makes the effective state space include the bias: $s = (x, y, \theta, b_v, b_\omega)$.
The dynamics of $(x,y,\theta)$ given the TRUE velocities are deterministic, but the
observation $(v_\text{meas}, \omega_\text{meas})$ is a **noisy function of both the
true velocity AND the hidden bias**. This is genuinely non-Markovian in the state
$(x,y,\theta)$ alone.

**Why this matters:** This is a fundamental question about the formalism. If you say
"it's a POMDP" you need to be ready to defend the full tuple.

---

## GAP 1.3 — The odometry bias makes the observation process non-Markovian — and you haven't said so

**The document says:** per-episode bias $b_v \sim \mathcal{N}(0, \sigma_{b_v}^2)$.

**The attack:** The Markov property for a POMDP requires:

$$O(o_t | s_t, a_{t-1}) \perp \{s_0, a_0, o_0, \ldots, s_{t-1}, a_{t-1}, o_{t-1}\}$$

But because the bias $b_v$ is the SAME constant throughout the episode, the current
measurement $\tilde{v}_t = v_t (1 + \epsilon_t) + b_v$ is correlated with ALL past
measurements through the shared hidden variable $b_v$. This violates the Markov property
in the observation model. **The observations are not conditionally independent given the state.**

**The real answer:** You are correct. The observation process is not Markovian. This is
why frame-stacking (K=8) is used — the network can look at the pattern of $(v_\text{meas} -
v_\text{command})$ over multiple steps to estimate what the bias likely is. But this is
an approximation. The correct treatment is a Bayesian filter that explicitly estimates
the bias as a hidden variable. The frame-stack approximation is good enough in practice
(convergence results show this) but is not theoretically exact.

**Why this matters:** A professor with a controls background will spot this immediately.
"Your observation is not Markovian" is a strong critique. You must acknowledge it.

---

## GAP 1.4 — You never explain HOW the agent knows it has moved forward

**The document says:** "the featureless corridor problem — cannot tell if at 100m or 200m."

**The attack:** If the agent cannot tell where it is longitudinally, how does it know
to keep going forward? What stops it from just spinning in place or going backward?
The reward (ratchet progress) measures TRUE $\bar{s}$ — but the agent cannot observe
$\bar{s}$. So how does it learn to maximize a reward it cannot sense?

**The real answer:** This is the key insight of the RL approach. The agent does NOT need
to know $\bar{s}$ explicitly. The reward signal tells it after-the-fact that an episode
that went further earned more reward. Over thousands of episodes, the agent learns the
*policy* (map from observations to actions) that *tends* to produce forward progress
— not by knowing its position, but by recognizing patterns (slight wall angle changes
at bends, balance of left/right ranges) that correlate with being on-track and moving
forward. This is exactly what deep RL does: it learns a behavioral shortcut that does
not require explicit state estimation.

**Why this matters:** This is the core conceptual question. If you cannot answer it,
the professor will think you don't understand why RL solves this problem.

---

# Phase 2 — The Raw Data

---

## GAP 2.1 — Only ONE bag file exists, but there are 10 pose logs. Where are the other 9 bags?

**The document says:** "5,427 LiDAR scans from Shield_tunnel1_gamma-001.bag."

**The attack:** There are 10 Shield tunnel runs (Shield_tunnel1 through Shield_tunnel10)
in the pose logs. But only ONE .bag file is in the dataset. The cross-section profile is
derived from this ONE bag. Were the other 9 runs done without recording a bag? If so:
- Why is the bore shape derived from only 1 of 10 runs?
- How do you know the bore shape is representative?
- What if run 1 had a camera obstruction or dusty conditions that affected the 5th-percentile cuts?

**The real answer (honest):** Only one bag was captured (or only one was shared in the
dataset). The pose logs from the other 9 runs are SLAM outputs — they give position but
not raw sensor data. This is a dataset limitation. The bore shape from run 1 is assumed
representative because shield tunnels are manufactured with tight tolerances (every segment
is cast from the same mould), so the cross-section should be nearly identical across all
10 runs. The validation cross-section CV < 5% supports this.

**Why this matters:** A reviewer will ask "how do you validate the bore shape?" The
honest answer is: from one bag only. This should be stated clearly.

---

## GAP 2.2 — All quaternions in the pose logs are zero. What SLAM was run?

**The document says:** "Quaternions all zero — orientation not recorded."

**The attack:** SLAM (Simultaneous Localisation and Mapping) uses sensor data AND
orientation to build a consistent map. If orientation was not recorded in the output,
either: (a) the SLAM algorithm only outputs position, not orientation, OR (b) orientation
was stripped from the file. Which is it? And if orientation was not recorded, how reliable
is the position output? Typical LiDAR SLAM (e.g., LeGO-LOAM, LIO-SAM, LOAM) outputs
both position and orientation.

**The real answer (honest):** The quaternions are zero across all 15 files. The most
likely explanation is that this was an output format choice — the SLAM system used
(which we do not know the exact name of) was configured to save position-only, or the
orientation was zeroed before sharing for data privacy/simplicity reasons. The centerline
reconstruction only needs $(x, y, z)$ positions (not orientation) to define the tunnel
path, so the lack of orientation data does not affect the environment geometry. However,
**we do not know what SLAM algorithm was used**, which is a gap in the data provenance.

**Why this matters:** Data provenance is critical for reproducibility. "We don't know
what SLAM was run" is a significant gap for a benchmark paper.

---

## GAP 2.3 — The Livox is a solid-state LiDAR. Your real-life example uses a spinning LiDAR.

**The document says:** "A self-driving car's spinning dome on the roof is a LiDAR."

**The attack:** A Livox LiDAR is NOT a spinning mechanical LiDAR. It uses a prism-based
non-repetitive scan pattern that covers a region over time rather than spinning a uniform
ring. This means: (1) the scan pattern is NOT a uniform ring of angles, (2) accumulating
multiple Livox scans covers a denser 3-D area than a single mechanical scan, (3) the
Livox does not have a clean "16 uniform beams in a ring" pattern that the simulation uses.

**The real answer:** The Livox was used for DATA CAPTURE (to build the ground truth).
The SIMULATION uses a simplified 16-beam uniform ring LiDAR model. These are two different
things. The real Livox produces the point cloud that validates the geometry; the simulated
16-beam model is the sensor the RL agent uses. The gap between a real Livox observation
and the simulated 16-beam observation is part of the sim-to-real gap, and it is NOT
currently quantified.

**Why this matters:** If a reviewer asks "how would your trained policy behave with a
real Livox?" the answer is: we don't know. The simulated sensor is simpler than the real one.

---

## GAP 2.4 — The centerline is the vehicle path, NOT the bore axis. This is a 0.3m systematic offset.

**The document says (only in CONTEXT.md, NOT in TEACH_ME.md):**
"bore centroid sits ~0.3 m off centerline."

**The attack:** You build the simulation by sweeping the bore shape ALONG the vehicle path.
If the vehicle drove 0.3 m to the left of the bore center (which is likely — vehicles follow
the road surface, not the geometric center), then:
- Your "left wall" is actually 0.3 m closer than the true left wall.
- Your "right wall" is 0.3 m further than the true right wall.
- Your "constant bore half-width of 2.826 m" applies to a circle centered on the vehicle
  path, not the bore center.

This means the tunnel in simulation is NOT symmetric — the effective clearance to the
left wall is 2.826 - 0.3 = 2.526 m and to the right is 2.826 + 0.3 = 3.126 m.
A robot trained in this simulation would be trained on an asymmetric tunnel.

**The real answer:** This is correctly identified in the validation suite (reported, not flagged
as error). But it should be stated explicitly in the paper as a known limitation. The 0.3 m
offset is within the 0.25 m safety margin + bore clearance, so it does not make the tunnel
impossible to navigate. But it does mean the simulation is not perfectly centered on the
real bore axis.

**Why this matters:** If you claim "2.46 cm surface error" but have a 30 cm systematic
offset in the bore center, a reviewer will ask how those two numbers are consistent. The
answer: the 2.46 cm is measured for the WALL SURFACE position, not for the bore center.
Wall surface agreement and bore-center agreement are different things.

---

# Phase 3 — The Geometry

---

## GAP 3.1 — The constant bore width assumption is an approximation you never quantify

**The document says:** "corridor is constant width on purpose... the aggregate bore profile
is a single cross-section."

**The attack:** Real shield tunnels have bore diameter variations of ±10–20 mm due to:
- Ring-to-ring segment alignment tolerances
- Bolted segment joint gaps
- Ground settlement causing slight ovalization
- Water infiltration and erosion over decades

Your simulation uses a SINGLE cross-section swept uniformly along 351 m. What is the
actual bore diameter variation along the tunnel? You have the bag — you could measure it.
If the real variation is ±10 mm and your model uses a constant value, the bore width error
is ±10 mm — smaller than your 2.46 cm surface error. If the variation is ±50 mm, your
model has a systematic per-location error that dwarfs your surface error metric.

**The real answer (honest gap):** We did not measure per-location bore variation from the
bag because the near-field slab approach (|x| < 4m) aggregates all scans at all positions.
A per-location bore measurement would require segmenting the point cloud by arc-length,
which was not done. This is a gap in the validation. The assumption that bore variation is
small is physically reasonable for a shield tunnel (manufactured in moulds) but not proven
from data.

---

## GAP 3.2 — The `project()` function has an edge case at high curvature — you never test it

**The code (`tunnel_geometry.py:157`):** projects any point onto the centerline polyline
by finding the nearest foot-point.

**The attack:** For a point that is far from the centerline (e.g., near the wall, $|d|
\approx 2.8$ m), and at a section where the centerline bends sharply, the "nearest
foot-point" algorithm might project onto the WRONG segment. Consider a point at the
outside of a bend — the nearest centerline node might be several segments back. In that
case, the computed $\bar{s}$ is wrong, the computed $d$ is wrong, and the reward signal
fires on incorrect values.

At what curvature does this become a problem? The tunnel bends 20 m in 351 m (curvature
radius $\approx R = L^2 / (8 \cdot \Delta y) \approx 751$ m). At this radius, a point
at $d = 2.8$ m from the centerline is displaced by arc-angle $\alpha = d/R \approx
0.0037$ rad from the foot-point — well within one 1m segment. So this edge case is
unlikely to trigger in practice for this specific tunnel.

**Why this matters:** You must be able to explain WHY the tunnel's curvature is gentle
enough that `project()` is safe. If someone asks "what if the tunnel had a sharp corner?"
your answer is: the code would fail there, but the real tunnel doesn't have sharp corners.

---

## GAP 3.3 — You collapse 3-D to 2-D and never quantify what you lose

**The document says:** "We collapse to a top-down (x, y) corridor."

**The attack:** The real tunnel has an 8.12 m Z range (vertical grade). The RL environment
is purely 2-D. This means:
1. The floor slopes at 2.31% grade. The robot is physically fighting gravity when going uphill
   (the first ~175 m) and sliding downhill when going back down. The 2-D model ignores this.
2. The sleepers are 0.22 m above the floor. In 3-D, a quadruped would step over them.
   In 2-D, they don't exist in the observation — the agent cannot "see" obstacles on the floor.
3. The 2-D LiDAR beams are horizontal only. Vertical obstacles (like a fallen sleeper)
   are invisible to the simulated sensor.

**The real answer:** The 2.31% grade is within the autonomous operation limits of a B2
(which handles up to 20–30% grades). The 2-D simplification is a conscious choice to
make the RL problem tractable while preserving the key challenge (lateral navigation under
GNSS denial). The 3-D MuJoCo model exists and has been traversed by a kinematic B2
simulation — the 3-D physics were verified to be navigable. The 2-D RL environment is an
abstraction layer for policy learning, not a claim that height doesn't exist.

**Why this matters:** This is a significant simplification that directly limits sim-to-real
transfer. Any floor obstacle or grade effect is invisible to the policy.

---

# Phase 4 — The Sensors

---

## GAP 4.1 — Your simulated LiDAR noise model was NOT calibrated against the real Livox

**The document says:** $\sigma_r = 0.05$ m (5 cm noise).

**The attack:** Where does 5 cm come from? A Livox Horizon LiDAR has a specified accuracy
of ±2 cm at 20 m range. Your simulated noise is 2.5× the spec. Did you measure the actual
noise in the bag? The bag has 128M points — you could compute the residual of each point
to a fitted surface and get the empirical noise distribution. Have you done this?

**The real answer (honest gap):** The 5 cm value is a conservative design choice to make
the GNSS-denied task appropriately hard — harder than the real sensor so that a policy
trained here is robust. The real Livox noise was not directly measured from the bag and
compared to the 5 cm value. This is a gap. The validation suite uses
$\sigma = 0.01 + 0.002r$ for the synthetic cloud (which is closer to spec at typical
ranges) — different from the 5 cm used in the RL environment. These two noise models
being inconsistent should be explained.

**Why this matters:** If the RL sensor noise is 2.5× the real sensor noise, the trained
policy has been hardened against a sensor that is worse than reality. This is
conservative (good) but the gap is unexplained.

---

## GAP 4.2 — No beam dropout model, no multipath, no dust scattering

**The document says nothing about this.**

**The attack:** Underground mining environments are among the harshest sensor environments:
- **Dust**: Fine particles scatter laser beams, reducing range and causing false returns.
- **Water droplets**: Tunnel seepage creates fog-like conditions near leaks.
- **Multipath reflections**: The polished rail heads act as mirrors for 905nm laser light.
  A laser hitting a rail at shallow incidence gets reflected to a different location —
  the measurement is false.
- **Beam dropout**: Highly absorptive black surfaces (rubber seal strips) return no signal.

None of these are modelled. The simulated sensor is cleaner than any real underground sensor.

**The real answer:** This is a deliberate simplification. A paper could add these models
later. For the benchmark's current scope (prove the environment is geometrically faithful
and that standard RL can learn in it), simple Gaussian noise is sufficient. The acknowledgement
of these gaps belongs in the Limitations section of the paper.

---

## GAP 4.3 — The odometry noise parameters have no justification

**The document says:** $\sigma_{b_v} = 0.02$ m/s, $\sigma_{b_\omega} = 0.017$ rad/s.

**The attack:** Where do these numbers come from? Are they measured from the Unitree B2
odometry? From the literature? Made up? A Unitree B2 uses proprioceptive leg kinematics
for odometry, not wheel encoders. The drift characteristics of legged odometry are
fundamentally different from wheel odometry — legged robots have foot slip and terrain
interaction effects. Your model uses a simple Gaussian with no correlated errors, no
terrain dependence, and no slip model.

**The real answer (honest gap):** These values were chosen to represent "moderate difficulty"
— they produce drift that makes the task hard but learnable. They are not calibrated from
B2 hardware measurements. The intent is to define a difficulty level, not to replicate
any specific hardware. A future version could calibrate these from real B2 logs.

---

## GAP 4.4 — Frame-stacking K=8 at dt=0.1s gives only 0.8 seconds of history

**The document says:** K=8, 8×18 = 144-D input.

**The attack:** The heading drift from bias alone after T=3000 steps (300 seconds at
dt=0.1s) is:

$$\sigma_\theta(3000) = \sqrt{3000 \cdot (0.035)^2 \cdot (0.1)^2 + (0.017)^2 \cdot 3000^2 \cdot (0.1)^2}$$
$$= \sqrt{0.01225 \cdot 0.01 + 0.000289 \cdot 90000 \cdot 0.01} = \sqrt{0.0001225 + 26.01} \approx 5.1 \text{ rad}$$

After 300 seconds, the heading could be off by 5 radians — more than a full rotation.
Only 0.8 seconds of history (K=8) in the frame-stack cannot correct for 300 seconds of
drift. The agent cannot estimate the heading bias from 8 steps of observation.

**The real answer:** This is exactly the POMDP challenge. The agent does NOT estimate the
bias — it learns a policy that is robust to any bias in the trained range. The policy
doesn't try to correct the dead-reckoning; it learns to navigate by LiDAR wall-following,
using the odometry only as a coarse signal. The frame-stack helps with short-term
velocity estimation, not long-term drift correction. This is why the task is hard: the
agent must navigate WITHOUT knowing where it is, using only the current wall geometry.

---

# Phase 5 — The RL Task

---

## GAP 5.1 — The success metric (coverage) is measured on TRUE state, which the agent never sees

**The document says:** success = $\bar{s} \geq 0.9L$.

**The attack:** The agent observes noisy LiDAR + noisy odometry. It does NOT observe $\bar{s}$.
So the agent is being evaluated on a quantity it cannot measure. How does it know when it
has succeeded? And more fundamentally: the coverage metric reported (rolling-100 coverage ≥ 90%)
is computed from the TRUE $\bar{s}$ logged internally by the environment. This number is
**not representative of what a real robot would measure** — a real robot cannot log its
true arc-length without GNSS.

**The real answer:** This is not a problem for training — the RL environment terminates
the episode and returns the reward based on TRUE state. The agent doesn't need to observe
$\bar{s}$; the environment does the bookkeeping. In deployment, coverage is measured by
an external observer (human, camera system, surveying beacon) rather than by the robot
itself. The robot's job is to navigate without crashing; verification of coverage is a
separate supervisory function.

**Why this matters:** This distinction between "agent-measurable" and "evaluator-measurable"
metrics is important for real deployments. You must be clear about it.

---

## GAP 5.2 — The agent always starts at the entrance (s=0). What about reverse or middle starts?

**The document says:** `p0, t0 = self.geom.point_at(0.0)` — always starts at arc-length 0.

**The attack:** A trained policy that always starts at $\bar{s} = 0$ has never seen the
tunnel from the middle. If the robot is deployed mid-tunnel (e.g., after a battery swap,
or navigating back), the policy may fail because it has never been trained on observations
from those positions. This is a fundamental generalization failure — the policy is coupled
to the entry point.

**The real answer:** The tunnel geometry is such that the agent's LiDAR observation at
any point in the straight sections is nearly identical regardless of $\bar{s}$ (featureless
corridor). The only distinguishing features are the bends. A policy that works from the
entrance probably works from anywhere in the tunnel, because it relies on wall-following
behavior, not landmark recognition. However, this has NOT been tested. It is an assumption.

---

## GAP 5.3 — Oracle vs GNSS-denied: both achieve 100% — so what was the point of the GNSS-denied task?

**The document says:** "Oracle: 100% success. GNSS-denied PPO: 100% success."

**The attack:** If both achieve 100% success, the GNSS denial cost is ZERO in final
performance. Why do we care about GNSS denial if a standard algorithm can match the oracle?
The task is too easy. A tunnel that's 5 km long, much narrower (1.5 m bore), or with
random dynamic obstacles would be a genuinely hard test where the gap between oracle and
GNSS-denied matters.

**The real answer:** The cost of GNSS denial appears in LEARNING DIFFICULTY, not final
performance. The oracle reaches 100% on episode 1. The GNSS-denied agent needs ~1,000
episodes of training. The gap is in the sample efficiency required to achieve the same
behavior, not in the asymptotic success rate. The implication: if you only have a few
hours of robot time (real deployments), the GNSS-denied agent might not have converged
yet — that is the real cost.

The deeper answer is that Subterra's contribution is NOT "GNSS denial is hard and we
solve it." The contribution is "here is a validated environment where you can study
GNSS-denied navigation." The 100% success result is evidence that the environment is
tractable. More interesting future experiments would use harder tasks (narrower bore,
dynamic obstacles, longer tunnels) where the gap opens up.

**Why this matters:** This is the most dangerous question. If you can't explain why
100% = 100% is still interesting, you will lose the argument.

---

## GAP 5.4 — No ablation study exists. You cannot prove any design choice matters.

**The document implies:** the reward design (ratchet, 80/20, K=8 stacking) is correct.

**The attack:** What if: (a) K=1 (no stacking) also converges to 90%? Then stacking
adds complexity with no benefit. (b) K=16 converges faster? Then K=8 is underperforming.
(c) No ratchet also works (the agent doesn't oscillate anyway because the tunnel forces
forward motion)? (d) A 50/50 reward split also works? You have no ablation data.

**The real answer (honest):** No ablation study was performed. The design choices were
made empirically: K=8, ratchet, 80/20 all represent choices that worked. Whether other
values also work, or work better, is unknown. This is a gap for a journal submission —
ablations are expected in a methods paper but less critical in a benchmark paper, where
the contribution is the environment, not the algorithm.

---

## GAP 5.5 — Seed 1 reached convergence at 2800 episodes, not 1000. You excluded it from some plots.

**The code comment in train.py says:** "seeds 0,2,3,4 to match old 02a_coverage.png x-scale;
seed1=2800eps excluded."

**The attack:** You claim "~1,000 episodes to converge" but seed 1 took 2,800 episodes.
That's 2.8× longer than your headline number. Why was seed 1 so different? Is this
convergence instability in PPO? Does the 5-seed result hide the fact that one seed is
a clear outlier?

**The real answer (honest gap):** Seed 1 did converge to 90% coverage, but took 2,800
episodes. This is NOT a failure — it is convergence to the goal, just slower. The variance
across seeds (1000–2800 episodes) is expected in PPO due to exploration dynamics. The claim
"all 5 seeds reach the 90% goal" is correct. The claim "~1,000 episodes to converge" is the
MEDIAN or MODE, not the maximum. When presenting, say "median convergence ~1,000 episodes;
all 5 seeds converge by 3,000 episodes."

---

## GAP 5.6 — The 90% coverage goal: why not 100%? The last 10% of the tunnel is unexplained.

**The document says:** success = 90% coverage.

**The attack:** Why 90%? The last 35 m of the tunnel exists — why doesn't the robot go
there? What happens at the far end? Is there a wall (end cap)? Does the robot have to
stop exactly at 90%? Or does the episode end mid-stride?

**The real answer:** The 90% threshold is pragmatic. A real mining robot needs to survey
the tunnel, perform a task (inspection, drilling, surveying), and return. Requiring 100%
coverage would mean the robot must navigate to within the goal tolerance (`goal_tol = 3.0 m`)
of the far end cap — adding a stopping problem on top of the navigation problem. 90%
keeps the task clean: "traverse the tunnel" without "park at the end."

The episode terminates the instant $\bar{s} \geq 0.9L$ — the robot is still moving forward
at that moment. In a real deployment, the episode continues until the robot physically stops.

---

## GAP 5.7 — The oracle's PD controller is NOT the true optimal policy

**The document says:** "oracle: upper bound."

**The attack:** The oracle uses a PD controller:
$v_t = v_\text{max}$, $\omega_t = K_d d_t + K_h (\theta - \theta_\text{tunnel})$.

The TRUE optimal policy for the oracle problem would be a time-optimal controller:
drive at maximum speed in straight sections, slow down at bends to maintain $|d| \leq
d_\text{safe}$. But your oracle drives at FULL SPEED EVERYWHERE, including through bends.
This means the oracle sometimes oscillates on bends because the PD gains are not perfectly
tuned — it takes longer to traverse bends than necessary.

So the oracle is NOT the true upper bound. It is an "upper bound with access to true state
using a simple controller." The true upper bound would be a minimum-time controller that
also has access to true state. Since both achieve 100% success and ~90.05% coverage, the
distinction doesn't affect the final metric, but the claim "oracle = upper bound" is slightly
imprecise.

---

# Phase 6 — The Validation

---

## GAP 6.1 — CRITICAL: The 2.46 cm surface error is measured on a SYNTHETIC cloud vs the SAME mesh that generated it

**The document says:** "Generate synthetic cloud from 353 centerline poses, compute
error to the real mesh."

**The attack:** Wait. Let me re-read this carefully.

The surface error is: distance from **synthetic points** (ray-cast inside MuJoCo) to the
**real mesh** (the OBJ file derived from LiDAR).

The synthetic points come from MuJoCo's `mj_ray` function hitting... the MuJoCo mesh,
which IS the same OBJ file. So you are measuring the distance from:
"points on the MuJoCo mesh" to "the OBJ file" — which ARE THE SAME OBJECT.

This gives a surface error that largely measures:
- Sensor noise ($\sigma = 0.01 + 0.002r$)
- Discretization of the OBJ mesh (triangle facet size)

But NOT the agreement between simulation and reality, because both the synthetic cloud
AND the reference mesh come from the same reconstruction pipeline.

**The real answer:** This is the core circular validation problem. The "real mesh" ($\mathcal{M}$)
is the OBJ files generated by `generate_mujoco_tunnel.py`. These OBJ files ARE the swept
bore profile from the LiDAR cross-section. So the validation is:

"Does a cloud ray-cast from the OBJ agree with the OBJ?"

The answer is trivially: yes (within noise and tessellation error).

The TRUE validation would require: comparing the synthetic cloud to the RAW BAG POINT CLOUD
(not to the OBJ). But the CONTEXT.md shows the raw bag cloud cannot be registered to the
mesh (different frame extents). This is the biggest gap in the whole project.

You have two options when a reviewer asks:
1. Acknowledge this honestly: "The 2.46 cm measures internal consistency of the reconstruction
   pipeline. Direct comparison to the raw bag is limited by the non-registrability of the
   sensor-frame cloud."
2. Add the missing validation: segment the bag cloud by arc-length, register each segment
   to the corresponding mesh slice, and measure actual sim-vs-bag surface error.

**Why this matters:** This is THE question that could sink the paper. You must have a clear,
honest answer.

---

## GAP 6.2 — The global score of 97.1% — how is it computed? Is it meaningful?

**The document says:** "97.1%, 15 PASS / 3 WARN / 0 FAIL."

**The attack:** How do 15 PASS + 3 WARN + 0 FAIL across 18 experiments give 97.1%?
Simple fractional score: 15/18 = 83.3% PASS, not 97.1%. So the score is NOT just
"fraction of experiments passing." Each experiment has its own sub-score, and the
97.1% is a weighted average of those sub-scores. But what are the weights? Are all
199 metrics equally weighted? Are WARN experiments given partial credit?

**The real answer:** Each experiment produces a score between 0 and 100 based on how
many of its constituent metrics pass their individual gates. The global 97.1% is the
unweighted mean of per-experiment scores. An experiment that scores 80% (WARN threshold)
contributes 80, not 0. Three experiments at 80%, 80.2%, 94.4% WARN threshold drag the
mean below 100% but not to 83.3%.

**Why this matters:** If you cannot explain the scoring formula, the reviewer will say
"97.1% is a cherry-picked number that hides 3 failures." You must be able to say:
"97.1% is the mean of per-experiment scores; the 3 WARNs are at [specific values]."

---

## GAP 6.3 — V8 (Traversability) is WARN — and traversability is THE critical property

**The document says:** "WARN (80.0%). The shortfall comes from raster resolution."

**The attack:** Traversability is not a cosmetic metric. If the robot cannot physically
pass through the tunnel, the whole experiment fails. You are assigning a WARN to the most
safety-critical check and dismissing it as "raster resolution." A reviewer will say:
"If traversability is only 80%, how do you know the robot doesn't get stuck?"

**The real answer:** The 80% score is a RASTER RESOLUTION ARTIFACT. The traversability
check rasterises the cross-section at 0.1 m resolution — at this resolution, the rail seat
notches in the sleepers appear to protrude into the robot's path polygon. In 3-D MuJoCo
physics, the B2 kinematic traverse covers the full 351 m without any collision — this is
the direct evidence of traversability. The 2-D raster check fails because it cannot
distinguish between a 0.22 m tall sleeper in the path (which a 0.5 m tall robot steps
over easily) and a 0.5 m wall (which blocks the robot).

The 80.2% track furniture WARN has the same root cause.

**The fix for the paper:** Add a note: "The V7 and V8 WARNs are artifacts of 2-D
raster resolution; the B2 kinematic simulation confirms full traversability in 3-D."

---

## GAP 6.4 — V5 (2-D Projections) is WARN because pose logs don't cover the last 2–3 m

**The document says:** "the pose logs end 2–3 m before the tunnel end cap."

**The attack:** If the pose logs end before the tunnel end cap, then the TUNNEL in
the simulation is LONGER than the survey path. Specifically, the last ~2–3 m of the
simulated tunnel has NO real sensor data behind it — you EXTRAPOLATED the centerline
and bore shape into that region. So the last segment of your "real" tunnel is actually
made up.

And then you define SUCCESS as reaching 90% = 316 m, when the tunnel is 351 m. The last
35 m (from 316 m to 351 m) is unvalidated. Is the pose log gap in this unvalidated region?

**The real answer:** The 2–3 m gap is at the very end of the tunnel. The success threshold
(90% = 316 m) is 35 m before the end — well within the surveyed region. The unvalidated
2–3 m is the final end cap only, which the robot is never required to reach. This should
be stated explicitly.

---

## GAP 6.5 — The ICP stress test proves the ALGORITHM is robust, not that the GEOMETRY is accurate

**The document says:** "5/5 known perturbations recovered to <2mm RMSE."

**The attack:** The ICP stress test takes the SYNTHETIC cloud, perturbs it by a known
rigid transform, runs ICP to recover, and measures recovery error. This proves:
"ICP converges reliably when the reference and target are the same object."

But it does NOT prove: "ICP aligns the REAL cloud to the MESH accurately." If the real
cloud and the mesh have different shapes (due to reconstruction error), ICP might converge
to a local minimum that looks like good alignment but actually maps one shape onto a
nearby-but-wrong location of the other.

**The real answer:** Correct — the stress test validates ICP algorithm robustness, not
geometric accuracy. The actual alignment of the real bag cloud to the mesh was shown to
be non-registrable (different extents). The stress test provides algorithmic confidence
for the synthetic-cloud-to-mesh registration (which is what V11/V12 use), not for any
real-to-sim comparison.

---

## GAP 6.6 — V2 measures bore shape residual at 200 slices — but the SAME bore profile generated the mesh

**The document says:** "200 slices compared to LiDAR reference profile R(θ)."

**The attack:** The same $R(\theta)$ extracted from the bag was used to BUILD the wall mesh
AND to validate the wall mesh. You are checking "does the mesh built from R(θ) agree with
R(θ)?" The answer is trivially yes.

**The real answer:** The residual (0.054 m) is NOT zero because the mesh generation
process discretizes and approximates the profile. The `build_swept_mesh()` function
generates discrete triangle faces from the profile, and the planar-slice cuts through
these faces at arbitrary angles — the intersection polygon will not exactly match $R(\theta)$
due to facet size and projection effects. So the 0.054 m measures the combined effect of
mesh discretization and the slice approximation, not the reconstruction accuracy.

**Why this matters:** You must be able to explain that 0.054 m is not zero because of
discretization, not because of reconstruction error.

---

# Critical Missing Concepts (Not in Any Phase)

---

## MISSING A — No explanation of what "sim-to-real transfer" concretely requires

The document never answers: if you deploy the trained PPO policy on a real Unitree B2 in
this tunnel, what would you need to change? Specifically:

1. The observation must change from `lidar_scan(geom, x, y, theta, ...)` to real
   Livox measurements — different beam count, different scan pattern, 3-D not 2-D.
2. The action must change from direct $(v, \omega)$ integration to a B2 ROS command.
3. The `_apply_dynamics` function must be swapped for the real robot's response.
4. The environment termination conditions cannot be measured (no true $\bar{s}$).

None of this is in TEACH_ME.md. A professor will ask: "What would you actually change to
run this on a real robot?"

---

## MISSING B — The tunnel is not the only environment. What about Tunneling_A and Tunneling_B?

The dataset has 3 tunnel environments:
- Shield_plus_Tunneling_tunnel4: the one used (351 m)
- Tunneling_A: a drill-and-blast tunnel, much smaller cross-section (58–100 m X, 202–286 m Y)
- Tunneling_B: a single-run isolated tunnel

The paper uses ONLY the shield tunnel. Why? What happens if you train in the shield tunnel
and test in Tunneling_A (different cross-section, different curvature, smaller bore)?
Does the policy transfer? This is the most direct generalization test available in your
own dataset and you haven't done it.

---

## MISSING C — The "featureless corridor" problem: you never test how much the curvature helps

The document mentions curvature as the only longitudinal landmark. But HOW MUCH does
it help? Consider: if you straightened the tunnel (removed the 20 m lateral drift),
would the policy still converge? If yes, curvature doesn't actually matter for learning,
and the claim about curvature is wrong. If no, curvature is essential and you should
demonstrate it with an ablation (train in a straight version of the tunnel and show the
policy fails or takes much longer).

---

## MISSING D — The discount factor gamma=0.999 is very high. Explain why.

At $\gamma = 0.999$ and $T = 3000$ steps, the effective planning horizon is:
$$H_\text{eff} = \frac{1}{1-\gamma} = 1000 \text{ steps} = 100 \text{ seconds}$$

At $v_\text{max} = 2$ m/s and $T = 3000$, the agent could physically cover 600 m. But
the tunnel is 351 m. So $\gamma = 0.999$ makes the agent care about reward 100 seconds
from now — this is approximately the time to traverse half the tunnel. This is appropriate.

But if $\gamma = 0.99$:
$$H_\text{eff} = 100 \text{ steps} = 10 \text{ seconds at } v_\text{max} = 20 \text{ m}$$

With this horizon, the agent cannot "see" the success reward at the far end of the tunnel.
The choice of $\gamma = 0.999$ is critical. Why isn't this justified in the document?

---

## MISSING E — The rolling-100 success criterion has an edge case: what if seed stops at exactly episode 1000?

The early-stop fires `EARLY_STOP_PATIENCE = 1`: training stops the FIRST time rolling-100
coverage ≥ 0.90. But early stopping after ONE window means the policy might not be stable.
It could be at a local maximum and would diverge if training continued. There's no
verification that the policy is stable at early-stop, only that it met the threshold once.

---

## MISSING F — You never compare against classical baselines

What does a WALL-FOLLOWING controller achieve in this environment? A purely reactive
wall-following heuristic (maintain $d = 0$ by balancing left/right LiDAR readings,
drive forward at constant speed) might achieve 90% coverage without ANY learning. If it
does, then PPO doesn't add value over a 1950s algorithm.

This is the most dangerous comparison the professor might ask about. You must know
whether wall-following works in your environment.

**The likely truth:** Wall-following might work, but would be brittle. At bends, a naive
wall-follower would track one wall instead of the centerline, gradually drifting to the
wall. But over 351 m with only moderate curvature, a PD wall-follower might succeed
just as often as PPO. You don't know. This is an experiment you should run.

---

## MISSING G — The paper never defines what "benchmark" means in the contribution claim

A benchmark typically means: multiple methods can be evaluated and compared on the same
task, producing comparable numbers. Subterra provides the environment and one result (PPO).
But without a leaderboard, standardized evaluation protocol, or multiple submitted baselines,
is it really a "benchmark" or just "a validated simulation environment with one RL experiment"?

A reviewer will ask: "What makes this a benchmark rather than just one paper's RL
experiment in a custom environment?"

---

# Summary: The 10 Hardest Questions to Be Asked

| # | Question | Why it's dangerous |
|---|----------|-------------------|
| 1 | "The 2.46 cm error is measured on a synthetic cloud vs the same mesh that generated it — isn't this circular?" | Could invalidate the entire validation claim |
| 2 | "Oracle and GNSS-denied both achieve 100% — so GNSS denial costs you nothing. Why does this environment matter?" | Could make the whole RL result look trivial |
| 3 | "Does a wall-following heuristic also achieve 90% in your environment?" | Could make PPO look like overkill |
| 4 | "Seed 1 took 2800 episodes. Why does your headline say ~1000?" | Undermines convergence claim |
| 5 | "What SLAM algorithm produced your pose logs, and why are all quaternions zero?" | Data provenance gap |
| 6 | "What specific things would you change to deploy this policy on a real B2?" | Tests transfer readiness |
| 7 | "The odometry bias violates the Markov property — your observation process is not Markovian. How does PPO handle this?" | Formal POMDP theory gap |
| 8 | "Traversability and track furniture are both WARN — these are safety-critical checks. How do you know the robot can traverse?" | Could suggest the environment is physically invalid |
| 9 | "You trained on one tunnel type. What happens in Tunneling_A?" | Generalization gap |
| 10 | "The bore center is 0.3m off the vehicle path. How does this affect the navigation task?" | Systematic asymmetry in the environment |

---

*This document is a preparation tool. The answers above are not evasions — they are
the HONEST answers you must be able to give. Any claim you cannot defend with a number
or a code reference should be changed to a limitation in the paper.*
