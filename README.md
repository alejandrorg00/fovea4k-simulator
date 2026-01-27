# ActiveVisSim
 Bio-inspired active vision simulator of 3D objects.

This codebase implements a **camera-coupled DVS sensor** whose pose is driven by a composite “oculomotor” model with (i) fixational dynamics **drift** and **microsaccades**, and (ii) goal-directed **attention saccades**. The online script additionally computes **foveated representations** in both frame space and event space.

The intended usage pattern is:

- **Offline pipeline**: drift + microsaccades only (dataset generation, no attention saccades).
- **Online pipeline**: drift + microsaccades + attention-driven saccades (closed-loop active vision).

---

## 1. State decomposition of gaze orientation

The instantaneous gaze orientation is expressed in **pan/tilt angles** (camera yaw/pitch-like coordinates). Define the angular state

$$
\boldsymbol{\theta}(t) \equiv
\begin{bmatrix}
\theta_{\mathrm{pan}}(t)\\
\theta_{\mathrm{tilt}}(t)
\end{bmatrix}.
$$

The model decomposes gaze into four additive components

$$
\boldsymbol{\theta}(t)
=
\boldsymbol{\theta}_{\mathrm{base}}
+
\boldsymbol{\theta}_{\mathrm{drift}}(t)
+
\boldsymbol{\theta}_{\mathrm{ms}}(t)
+
\boldsymbol{\theta}_{\mathrm{sac}}(t).
$$

- **Baseline** $\boldsymbol{\theta}_{\mathrm{base}}$ is the persistent gaze center.
- **Drift** $\boldsymbol{\theta}_{\mathrm{drift}}(t)$ is a slow stochastic perturbation around the baseline.
- **Microsaccades** $\boldsymbol{\theta}_{\mathrm{ms}}(t)$ are brief ballistic fixational jumps around the baseline.
- **Saccades** $\boldsymbol{\theta}_{\mathrm{sac}}(t)$ are attention-driven gaze shifts executed as a finite-duration ramp; upon completion their net displacement is committed into the baseline.

This architecture is implemented in `Blender_DvsSensor` and explicitly documented in its header comment.

---

## 2. Drift dynamics (fixational random walk)

Drift is implemented as a per-step stochastic increment in pan and tilt, with user-configured standard deviations (in degrees, converted to radians). Conceptually:

### 2.1 Discrete-time drift update
Let $\Delta t$ denote the simulation step (seconds). Drift is modeled as

$$
\boldsymbol{\theta}_{\mathrm{drift}}(t+\Delta t)
=
\boldsymbol{\theta}_{\mathrm{drift}}(t)
+
\boldsymbol{\epsilon}(t),
\qquad
\boldsymbol{\epsilon}(t)\sim\mathcal{N}\!\left(\mathbf{0},
\begin{bmatrix}
\sigma^2_{\mathrm{pan}} & 0\\
0 & \sigma^2_{\mathrm{tilt}}
\end{bmatrix}\right).
$$

where $\sigma_{\mathrm{pan}}$ and $\sigma_{\mathrm{tilt}}$ are set via `drift_sigma_deg=(...)` in `enable_look_at_drift_and_microsaccades`.

**Note**: The implementation includes an option to **freeze drift during microsaccades** (to prevent unrealistic superposition of a ballistic movement with continuous drift), controlled by `drift_freeze_during_ms`.

---

## 3. Microsaccades (Poisson-triggered ballistic steps)

Microsaccades are modeled as intermittent, short-duration ramps relative to the baseline.

### 3.1 Trigger process
Microsaccade onsets are governed by a homogeneous Poisson counting process

$$
M(t) \sim \text{Poisson}(r_\text{ms}t)
$$

where $M(t)$ denotes the total number of microssacades that have occured ip to time $t$ and $r_\text{ms}$ is the event rate in Hz (configured by `microsaccade_rate_hz`). Hence, for a sufficiently small simulation time step $\Delta t$, the probability that the microsaccade counting process increases by exactly one event in the interval $[t, t+\Delta t]$ is given by

$$
\Pr\!\big(M(t+\Delta t) - M(t) = 1\big)
= r_{ms}\,\Delta t + O(\Delta t^2),
$$

with the probability of two or more events being $O(\Delta t^2)$.

### 3.2 Sampled amplitude and duration
On each microssacade trigger $M(t)$, the model samples:
- amplitude $A \sim \mathcal{U}(A_{\min}, A_{\max})$ (degrees),
- duration $T_{\mathrm{ms}} \sim \mathcal{U}(T_{\min}, T_{\max})$ (ms),
- a random direction $\phi \sim \mathcal{U}(0,2\pi)$.

These are configured by `microsaccade_amp_deg=(A_min,A_max)` and `microsaccade_dur_ms=(T_min,T_max)`.

### 3.3 Ramp execution
Define the total angular displacement vector (converted to radians)

$$
\Delta\boldsymbol{\theta}_{\mathrm{ms}}
=
\mathrm{rad}(A)\begin{bmatrix}\cos\phi\\ \sin\phi\end{bmatrix}.
$$

If the microsaccade lasts $N_{\mathrm{ms}}$ simulation frames, then each step applies

$$
\delta\boldsymbol{\theta}_{\mathrm{ms}} = \frac{1}{N_{\mathrm{ms}}}\Delta\boldsymbol{\theta}_{\mathrm{ms}},
$$

and the instantaneous microsaccade component evolves as

$$
\boldsymbol{\theta}_{\mathrm{ms}}(t+k\Delta t)=k\,\delta\boldsymbol{\theta}_{\mathrm{ms}},\qquad k=1,\dots,N_{\mathrm{ms}},
$$

after which $\boldsymbol{\theta}_{\mathrm{ms}}$ is reset to $\mathbf{0}$ (baseline is **not** updated).

---

## 4. Attention-driven saccades (online closed loop)

Online, the attention module selects a peak location $(x^\star,y^\star)$ in image coordinates (pixels) from an event-window representation, and the sensor executes a saccade to that location.

### 4.1 Pixel-to-angle mapping (camera intrinsics)
The mapping from pixel coordinates to angular offsets uses the camera field-of-view:

Let image size be $(W,H)$ and the principal point

$$
c_x=\tfrac{1}{2}(W-1),\qquad c_y=\tfrac{1}{2}(H-1).
$$

Let horizontal/vertical FOV angles be $\alpha_x$ and $\alpha_y$ (from Blender camera intrinsics). Define normalized coordinates

$$
d_x=\frac{x-c_x}{c_x},\qquad d_y=\frac{y-c_y}{c_y}.
$$

Then the angular offsets are

$$
\Delta\theta_{\mathrm{pan}}=\arctan\!\big(d_x\tan(\alpha_x/2)\big),
\qquad
\Delta\theta_{\mathrm{tilt}}=-\arctan\!\big(d_y\tan(\alpha_y/2)\big).
$$

This is implemented as `pixel_to_angle()` in `Blender_DvsSensor`.

### 4.2 Saccade ramp dynamics
Given the target offset
$$
\Delta\boldsymbol{\theta}_{\mathrm{sac}} =
\begin{bmatrix}\Delta\theta_{\mathrm{pan}}\\ \Delta\theta_{\mathrm{tilt}}\end{bmatrix},
$$
a saccade is executed as a finite-duration ramp over $N_{\mathrm{sac}}$ frames that lasts $T_\text{sac}$ ms:

$$
\delta\boldsymbol{\theta}_{\mathrm{sac}}=\frac{1}{N_{\mathrm{sac}}}\Delta\boldsymbol{\theta}_{\mathrm{sac}},
\qquad
\boldsymbol{\theta}_{\mathrm{sac}}(t+k\Delta t)=k\,\delta\boldsymbol{\theta}_{\mathrm{sac}},
\quad k=1,\dots,N_{\mathrm{sac}}.
$$



### 4.3 Baseline commitment (end of saccade)
At completion, the baseline is updated (“the attentional point becomes the new center”):

$$
\boldsymbol{\theta}_{\mathrm{base}}
\leftarrow
\boldsymbol{\theta}_{\mathrm{base}}+\Delta\boldsymbol{\theta}_{\mathrm{sac}},
\qquad
\boldsymbol{\theta}_{\mathrm{sac}}\leftarrow\mathbf{0}.
$$

This baseline-commit design is explicitly stated in the sensor wrapper docstring.

---

## 5. Offline vs online regimes in this codebase

### 5.1 Offline simulation (fixational only)
In `simulation_offline.py`, the loop advances time via:

- `ppsee.update_time(dt_s)` to update drift and microsaccade timers,
- DVS updates on rendered luminance,
- no attention-network call, hence no saccade commands are issued.

### 5.2 Online simulation (fixation + attention saccades)
In `simulation_v.py`, the loop additionally:

- accumulates an event window,
- runs `run_attention(...)` to compute saliency and the next attentional peak,
- queues/executess a saccade toward that peak while continuing drift/microsaccades.

---

## 6. Foveation models (frame-space and event-space)

The online script provides multiple foveation mechanisms.

### 6.1 Continuous multiscale (blur) foveation in frame space
For a fovea center $(x_f,y_f)$, define radial distance

$$
r(x,y)=\sqrt{(x-x_f)^2+(y-y_f)^2},
\qquad
r_{\max}=\sqrt{W^2+H^2}.
$$

A spatially varying blur scale is defined as

$$
\sigma(x,y)=\sigma_0+(\sigma_{\max}-\sigma_0)\frac{r(x,y)}{r_{\max}}.
$$

Let $\{ \sigma_k \}_{k=1}^{K}$ be a set of blur levels and let
$I_k(x,y)$ be the image blurred with Gaussian kernel of std $\sigma_k$.
The output is a per-pixel mixture

$$
I_{\mathrm{fov}}(x,y)=\sum_{k=1}^{K} w_k(x,y)\,I_k(x,y),
\qquad
\sum_{k=1}^{K}w_k(x,y)=1,
$$

with weights chosen as a Gaussian function of the difference between local target scale and discrete blur scales:

$$
w_k(x,y)\propto
\exp\!\left(
-\frac{(\sigma(x,y)-\sigma_k)^2}{2\Delta^2}
\right).
$$

This is implemented in `foveate_frame_gray()` and `foveate_frame_color()` via a blurred stack and normalized weights.

### 6.2 “Foveate-to-black” (Gaussian masking)
A simpler foveation mode multiplies the image by a Gaussian mask centered at the peak:

$$
g(x,y)=\exp\!\left(
-\frac{1}{2}\left[\left(\frac{x-x^\star}{\sigma}\right)^2+\left(\frac{y-y^\star}{\sigma}\right)^2\right]
\right),
\qquad
I_{\mathrm{black}}(x,y)=I(x,y)\,g(x,y).
$$


where $\tilde g$ is the normalized version of $g$ (rescaled to $[0,1]$). Implemented in `foveate_black_gray()` and `foveate_black_color()`.

### 6.3 Event-space foveation (probabilistic thinning around the peak)
Given an event window binned into a frame, the code constructs a 2D Gaussian density centered at $(x^\star,y^\star)$:

$$
G(x,y)=\exp\!\left(-\tfrac{1}{2}(\mathbf{p}-\mathbf{p}^\star)^\top\Sigma^{-1}(\mathbf{p}-\mathbf{p}^\star)\right),
\quad \mathbf{p}=(x,y),
$$

with $\Sigma$ set by a percentage of the image size (anisotropic support allowed). Events at coordinates $\{(x_i,y_i)\}$ are retained by sampling indices with probability proportional to $G(x_i,y_i)$, then re-binned into an image.

This mechanism is implemented in `gaussian_2D()` + `event_foveate_from_window()`.

---


