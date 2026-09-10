# -*- coding: utf-8 -*-
"""
Alejandro Rodriguez-Garcia 01/02/2026

    Blender DVS sensor wrapper with fixational eye movements.
    Implements a Blender-based camera + DVS sensor interface with:
        - baseline gaze center
        - drift (Gaussian random walk)
        - microsaccades (Poisson-triggered ballistic ramps)
        - attention-driven saccades (finite-duration ramp, commits to baseline)
    Adapted from: ICNS Event Based Camera Simulator (Damien Joubert, 17-01-2020)
    https://github.com/neuromorphicsystems/IEBCS

"""

import bpy
import math
import numpy as np
from mathutils import Vector, Quaternion

from dvs_sensor import DvsSensor


class Blender_DvsSensor(DvsSensor):
    """
        Camera + DVS wrapper with fixational eye movements:
            - Baseline (persistent) gaze center
            - Drift (relative to baseline)
            - Microsaccades (relative to baseline)
            - Attention-driven saccades (ramp). When finished, baseline is updated.
    """

    def __init__(self, name="Sensor"):
        super().__init__(name)

        cam_data = bpy.data.cameras.new(name)
        self.cam = bpy.data.objects.new(name, cam_data)

        # -----------------------
        # Geometry / intrinsics
        # -----------------------
        self.def_x = 128
        self.def_y = 128
        self.pixel_pitch = 0.015
        self.focal = 50.0

        # Some code expects ppsee.shape
        self.shape = (self.def_x, self.def_y)

        self.cam.data.sensor_width = self.pixel_pitch * self.def_x
        self.cam.data.sensor_height = self.pixel_pitch * self.def_y

        # -----------------------
        # Pose
        # -----------------------
        self.position = np.zeros(3, dtype=float)
        self.speed = np.zeros(3, dtype=float)
        self.angular_speed = np.zeros(3, dtype=float)  # kept for compat

        self.cam.location = Vector(self.position.tolist())
        self.cam.rotation_mode = "QUATERNION"
        self.cam.rotation_quaternion = Quaternion((1, 0, 0, 0))

        # -----------------------
        # Baseline (persistent gaze center)
        # -----------------------
        self._base_pan = 0.0
        self._base_tilt = 0.0

        # -----------------------
        # Drift (relative)
        # -----------------------
        self._drift_pan = 0.0
        self._drift_tilt = 0.0
        self._drift_sigma_pan = math.radians(0.01)
        self._drift_sigma_tilt = math.radians(0.01)

        # -----------------------
        # Microsaccades (relative)
        # -----------------------
        self._ms_rate_hz = 10.0
        self._ms_amp_deg = (0.2, 1.0)
        self._ms_dur_ms = (10, 30)

        self._ms_active = False
        self._ms_frames_left = 0
        self._ms_pan_step = 0.0
        self._ms_tilt_step = 0.0
        self._ms_pan = 0.0
        self._ms_tilt = 0.0

        self._freeze_drift_during_ms = True

        # -----------------------
        # Attention saccade (transient ramp)
        # -----------------------
        self._sac_active = False
        self._sac_frames_left = 0
        self._sac_pan_step = 0.0
        self._sac_tilt_step = 0.0
        self._sac_pan = 0.0
        self._sac_tilt = 0.0

        # Target total delta of the current saccade (for committing into baseline)
        self._sac_target_pan = 0.0
        self._sac_target_tilt = 0.0

        self._rng = np.random.default_rng()

        # Make sure camera FOV matches current sensor + focal
        self.set_sensor_optics(self.focal)

    # ------------------------------------------------------------------
    # API 
    # ------------------------------------------------------------------
    def set_sensor(self, nx, ny, pp):
        self.def_x = int(nx)
        self.def_y = int(ny)
        self.pixel_pitch = float(pp)

        self.shape = (self.def_x, self.def_y)

        self.cam.data.sensor_width = self.pixel_pitch * self.def_x
        self.cam.data.sensor_height = self.pixel_pitch * self.def_y

        return self.shape

    def set_sensor_optics(self, focal):
        self.focal = float(focal)
        sw = float(self.cam.data.sensor_width)
        sh = float(self.cam.data.sensor_height)
        if sw <= 0 or sh <= 0:
            raise ValueError("sensor_width/sensor_height must be > 0 before set_sensor_optics().")

        self.cam.data.angle_x = 2.0 * math.atan(sw / (2.0 * self.focal))
        self.cam.data.angle_y = 2.0 * math.atan(sh / (2.0 * self.focal))

    def set_position(self, position):
        self.position = np.asarray(position, dtype=float)
        self.cam.location = Vector(self.position.tolist())


    def enable_look_at_drift_and_microsaccades(
        self,
        target_obj=None,  # kept for compatibility, not used
        drift_sigma_deg=(0.01, 0.01),
        microsaccade_rate_hz=10.0,
        microsaccade_amp_deg=(0.2, 1.0),
        microsaccade_dur_ms=(10, 30),
        seed=None,
        drift_freeze_during_ms=True,
    ):
        self._drift_sigma_pan = math.radians(float(drift_sigma_deg[0]))
        self._drift_sigma_tilt = math.radians(float(drift_sigma_deg[1]))
        self._ms_rate_hz = float(microsaccade_rate_hz)
        self._ms_amp_deg = tuple(microsaccade_amp_deg)
        self._ms_dur_ms = tuple(microsaccade_dur_ms)
        self._freeze_drift_during_ms = bool(drift_freeze_during_ms)

        if seed is not None:
            self._rng = np.random.default_rng(int(seed))

    # ------------------------------------------------------------------
    # Eye pixel (where optical axis hits image plane)
    # ------------------------------------------------------------------
    def pixel_to_angle(self, x_px, y_px, W, H):
        cx = 0.5 * (W - 1)
        cy = 0.5 * (H - 1)

        ax = float(self.cam.data.angle_x)
        ay = float(self.cam.data.angle_y)

        dx = (x_px - cx) / cx
        dy = (y_px - cy) / cy

        pan = math.atan(dx * math.tan(ax / 2.0))
        tilt = -math.atan(dy * math.tan(ay / 2.0))
        return pan, tilt

    def get_eye_angles(self):
        """Current controller eye orientation in radians."""
        pan = float(
            self._base_pan
            + self._drift_pan
            + self._ms_pan
            + self._sac_pan
        )

        tilt = float(
            self._base_tilt
            + self._drift_tilt
            + self._ms_tilt
            + self._sac_tilt
        )

        return pan, tilt
    
    def get_eye_pixel(self, W, H):
        cx = 0.5 * (W - 1)
        cy = 0.5 * (H - 1)

        ax = float(self.cam.data.angle_x)
        ay = float(self.cam.data.angle_y)

        # TOTAL instantaneous offsets (baseline + drift + ms + sac ramp)
        pan, tilt = self.get_eye_angles()
        # pan = float(self._base_pan + self._drift_pan + self._ms_pan + self._sac_pan)
        # tilt = float(self._base_tilt + self._drift_tilt + self._ms_tilt + self._sac_tilt)
        
        # Map angular offsets -> pixels
        dx = cx * (math.tan(pan) / (math.tan(ax / 2.0) + 1e-12))
        dy = cy * (-math.tan(tilt) / (math.tan(ay / 2.0) + 1e-12))

        x_px = float(cx + dx)
        y_px = float(cy + dy)

        x_px = float(np.clip(x_px, 0.0, W - 1.0))
        y_px = float(np.clip(y_px, 0.0, H - 1.0))
        return x_px, y_px

    # ------------------------------------------------------------------
    # Attention saccade (compute delta from CURRENT eye center, not image center)
    # ------------------------------------------------------------------
    def queue_attention_saccade_to_pixel(
            self,
            peak_x, peak_y, W, H,
            dt_s,
            dur_s=0.05,
    ):
        if self._sac_active:
            return False

        # offset angular necesario para llevar el eje óptico al peak
        pan_off, tilt_off = self.pixel_to_angle(peak_x, peak_y, W, H)
        
        # signos según tu convención (tu fix de derecha/izquierda)
        pan = -pan_off
        tilt =  tilt_off
        
        frames = max(1, int(round(dur_s / dt_s)))
        
        # rampa lineal: paso por frame = delta / frames
        self._sac_pan = 0.0
        self._sac_tilt = 0.0
        self._sac_pan_step = pan / frames
        self._sac_tilt_step = tilt / frames
        self._sac_frames_left = frames
        self._sac_active = True
        
        self._sac_target_pan = pan
        self._sac_target_tilt = tilt
        return True

    # ------------------------------------------------------------------
    # Update eye motion
    # ------------------------------------------------------------------
    def update_time(self, dt):
        dt = float(dt)

        # Translation (optional)
        self.position = self.position + self.speed * dt
        self.cam.location = Vector(self.position.tolist())

        # Drift: optionally freeze during microsaccades and/or attention saccades
        freeze_drift = (self._freeze_drift_during_ms and self._ms_active) or self._sac_active
        if not freeze_drift:
            self._drift_pan += float(self._rng.normal(0.0, self._drift_sigma_pan))
            self._drift_tilt += float(self._rng.normal(0.0, self._drift_sigma_tilt))

        # Microsaccades (disabled during large attention saccades)
        if (not self._ms_active) and (not self._sac_active):
            if self._ms_rate_hz > 0.0 and (self._rng.random() < self._ms_rate_hz * dt):
                dur_ms = int(self._rng.integers(int(self._ms_dur_ms[0]), int(self._ms_dur_ms[1]) + 1))
                frames = max(1, int(round((dur_ms / 1000.0) / dt)))

                amp = float(math.radians(self._rng.uniform(float(self._ms_amp_deg[0]), float(self._ms_amp_deg[1]))))
                phi = float(self._rng.uniform(0.0, 2.0 * math.pi))

                self._ms_pan_step = (amp * math.cos(phi)) / frames
                self._ms_tilt_step = (amp * math.sin(phi)) / frames
                self._ms_frames_left = frames
                self._ms_active = True

        if self._ms_active:
            self._ms_pan += self._ms_pan_step
            self._ms_tilt += self._ms_tilt_step
            self._ms_frames_left -= 1
            if self._ms_frames_left <= 0:
                self._ms_active = False
                # Optional: decay ms offset back to 0 (or keep as is). Keeping is fine.

        # Attention saccade ramp
        if self._sac_active:
            self._sac_pan += self._sac_pan_step
            self._sac_tilt += self._sac_tilt_step
            self._sac_frames_left -= 1

            # If finished: COMMIT into baseline (this is the critical fix)
            if self._sac_frames_left <= 0:
                self._sac_active = False

                # Move baseline so the new fixation center becomes the attentional point
                self._base_pan += float(self._sac_target_pan)
                self._base_tilt += float(self._sac_target_tilt)

                # Clear transient ramp offsets
                self._sac_pan = 0.0
                self._sac_tilt = 0.0
                self._sac_pan_step = 0.0
                self._sac_tilt_step = 0.0
                self._sac_target_pan = 0.0
                self._sac_target_tilt = 0.0

                # Important: DO NOT reset drift/ms here (they are relative perturbations)

        # Apply rotation (pan around Y, tilt around X)
        pan = float(self._base_pan + self._drift_pan + self._ms_pan + self._sac_pan)
        tilt = float(self._base_tilt + self._drift_tilt + self._ms_tilt + self._sac_tilt)

        q_pan = Quaternion((0.0, 1.0, 0.0), pan)
        q_tilt = Quaternion((1.0, 0.0, 0.0), tilt)
        self.cam.rotation_mode = "QUATERNION"
        self.cam.rotation_quaternion = q_pan @ q_tilt
