"""
Real-time Hand VFX System with Neon Effects
Webcam application with glowing neon effects around hand movements.

Dependencies: OpenCV, MediaPipe, NumPy
"""

import cv2
import os
import urllib.request
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np
import random
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class Config:
    """Configuration class for all visual effects parameters"""

    # Visual Effects
    glow_intensity: int = 6          # Number of glow layers (kept small to avoid fat bars)
    line_thickness: int = 2
    smoothing_factor: float = 0.3

    # Performance
    max_hands: int = 2
    detection_confidence: float = 0.5
    tracking_confidence: float = 0.5

    # Effects toggles
    enable_particles: bool = False
    enable_trails: bool = False
    enable_aura: bool = False
    enable_fingertip_pulse: bool = True
    enable_beam: bool = False
    enable_skeleton: bool = False

    # Dr Strange sling-ring mandala
    enable_strange: bool = True
    strange_radius_scale: float = 2.1      # mandala radius relative to hand size
    strange_rotation_speed: float = 1.0
    strange_spark_rate: float = 40.0       # fine embers per second per hand
    strange_dim: float = 0.35              # how much the room darkens when active
    fire_rate: float = 520.0               # flame particles per second (one hand)

    # Cinematic VFX
    cinematic_darkening: float = 0.25
    bloom_intensity: float = 0.3
    pulse_speed: float = 3.0

    # Beam effect
    beam_fade_speed: float = 4.0

    # Neon line blend weight (higher = more visible lines)
    beam_blend_alpha: float = 0.85

    # Fingertip Join Effect
    join_effect_distance_threshold: float = 60.0
    join_effect_intensity: float = 1.0
    join_effect_max_size: int = 40
    join_effect_fade_speed: float = 8.0

    # Magic Shield Effect
    enable_shield: bool = False
    shield_radius: int = 120
    shield_rotation_speed: float = 2.0
    shield_glow_intensity: float = 0.6
    shield_color: Tuple[int, int, int] = (0, 140, 255)  # BGR orange

    # Skeleton glow falloff (lower = thinner/softer outer glow)
    skeleton_glow_alpha: float = 0.35

    # Aura enable/intensity
    aura_alpha: float = 0.08

    # Colors (BGR format for OpenCV)
    colors: dict = field(default_factory=lambda: {
        'primary':   (0, 255, 255),      # Cyan
        'secondary': (255, 0, 255),      # Magenta
        'accent':    (255, 255, 0),      # Yellow
        'energy':    (0, 255, 0),        # Green
        'purple':    (128, 0, 255),      # Purple
        'pink':      (255, 105, 180),    # Pink

        # Beam core colors
        'beam_core':      (255, 255, 255),
        'beam_highlight': (200, 220, 255),

        # Per-finger neon colors (BGR)
        'thumb_line':  (20, 80, 255),    # Orange-red
        'index_line':  (255, 255, 0),    # Cyan
        'middle_line': (220, 0, 255),    # Magenta
        'ring_line':   (255, 60, 140),   # Purple-blue
        'pinky_line':  (0, 220, 255),    # Yellow-green
    })

# ============================================================================
# HAND TRACKING
# ============================================================================

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "hand_landmarker.task")


def ensure_model(path: str = MODEL_PATH) -> str:
    """Download the hand landmarker model next to this script if missing."""
    if not os.path.exists(path):
        print("[VFX] Downloading hand_landmarker.task (one-time, ~8 MB)...")
        try:
            urllib.request.urlretrieve(MODEL_URL, path)
        except Exception as e:
            if os.path.exists(path):
                os.remove(path)
            raise RuntimeError(
                f"Could not download the model ({e}).\n"
                f"Download it manually from:\n  {MODEL_URL}\n"
                f"and save it as:\n  {path}"
            )
        print("[VFX] Model downloaded.")
    return path


class HandTracker:
    """Handles hand detection using the MediaPipe Tasks HandLandmarker"""

    def __init__(self, config: Config):
        self.config = config
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=ensure_model()),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=config.max_hands,
            min_hand_detection_confidence=config.detection_confidence,
            min_hand_presence_confidence=config.detection_confidence,
            min_tracking_confidence=config.tracking_confidence,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts_ms = -1

        # Hand skeleton connections
        self.connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),       # Thumb
            (0, 5), (5, 6), (6, 7), (7, 8),        # Index
            (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
            (9, 13), (13, 14), (14, 15), (15, 16), # Ring
            (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
            (0, 17)                                 # Palm base
        ]

    def detect_hands(self, frame: np.ndarray) -> Optional[List[List[Tuple[int, int]]]]:
        """Detect hands and return pixel landmark positions"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                            data=np.ascontiguousarray(rgb_frame))

        # VIDEO mode requires strictly increasing timestamps (ms)
        ts_ms = int(time.monotonic() * 1000)
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        result = self.landmarker.detect_for_video(mp_image, ts_ms)

        if not result.hand_landmarks:
            return None

        h, w = frame.shape[:2]
        all_landmarks = []
        for hand in result.hand_landmarks:
            all_landmarks.append([(int(lm.x * w), int(lm.y * h)) for lm in hand])

        return all_landmarks

    def close(self):
        self.landmarker.close()

# ============================================================================
# NEON RENDERING
# ============================================================================

class NeonRenderer:
    """Handles neon skeleton and aura rendering"""

    def __init__(self, config: Config):
        self.config = config
        self.pulse_time = 0.0
        self.connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19), (19, 20),
            (0, 17)
        ]

    def update(self, dt: float):
        self.pulse_time += dt

    def draw_neon_line_on_overlay(self, overlay: np.ndarray,
                                   pt1: Tuple[int, int], pt2: Tuple[int, int],
                                   color: Tuple[int, int, int],
                                   base_thickness: int = 2):
        """
        Draw a neon glow line onto an overlay image.
        Uses only colored layers — no black, no dark outlines.
        Outer layers are dim, inner core is bright.
        """
        n = self.config.glow_intensity  # e.g. 6

        for i in range(n, 0, -1):
            # i=n is outermost, i=1 is innermost core
            thickness = base_thickness + (i - 1) * 2
            # Alpha: very faint outer, solid bright inner
            alpha = self.config.skeleton_glow_alpha * (1.0 - (i - 1) / n)
            alpha = max(0.0, min(1.0, alpha))
            if i == 1:
                alpha = 0.9  # Core line: nearly full brightness

            glow_color = tuple(int(c * alpha) for c in color)
            cv2.line(overlay, pt1, pt2, glow_color, thickness, cv2.LINE_AA)

    def draw_hand_skeleton(self, frame: np.ndarray,
                            landmarks: List[Tuple[int, int]],
                            color: Tuple[int, int, int]):
        """
        Draw hand skeleton using overlay blending so lines look glowing,
        not painted. Blends onto frame in-place.
        """
        h, w = frame.shape[:2]
        overlay = np.zeros((h, w, 3), dtype=np.uint8)

        for c0, c1 in self.connections:
            if c0 < len(landmarks) and c1 < len(landmarks):
                pt1 = (int(landmarks[c0][0]), int(landmarks[c0][1]))
                pt2 = (int(landmarks[c1][0]), int(landmarks[c1][1]))
                self.draw_neon_line_on_overlay(overlay, pt1, pt2, color,
                                               self.config.line_thickness)

        # Blend skeleton overlay onto frame: additive-style blending
        # cv2.add clamps at 255 which gives the glow-on-dark look
        cv2.add(frame, overlay, dst=frame)

    def draw_hand_aura(self, frame: np.ndarray,
                       landmarks: List[Tuple[int, int]],
                       color: Tuple[int, int, int]):
        """
        Draw a soft pulsing aura ring around the palm center.
        Uses overlay blending — no dark blobs.
        """
        if not self.config.enable_aura or len(landmarks) < 21:
            return

        palm_indices = [0, 5, 9, 13, 17]
        palm_x = int(sum(landmarks[i][0] for i in palm_indices) / len(palm_indices))
        palm_y = int(sum(landmarks[i][1] for i in palm_indices) / len(palm_indices))

        pulse = math.sin(self.pulse_time * self.config.pulse_speed) * 0.15 + 1.0
        base_radius = int(35 * pulse)

        h, w = frame.shape[:2]
        overlay = np.zeros((h, w, 3), dtype=np.uint8)

        # Draw soft rings — only on overlay, blended additively
        num_rings = 5
        for i in range(num_rings):
            radius = base_radius + i * 7
            # Fades out toward outer rings
            alpha = self.config.aura_alpha * (1.0 - i / num_rings)
            ring_color = tuple(int(c * alpha) for c in color)
            cv2.circle(overlay, (palm_x, palm_y), radius, ring_color, 2, cv2.LINE_AA)

        cv2.add(frame, overlay, dst=frame)

# ============================================================================
# BEAM / FINGERTIP CONNECTION EFFECT
# ============================================================================

class BeamEffect:
    """Renders RGB neon finger-to-finger connection lines between two hands"""

    def __init__(self, config: Config):
        self.config = config
        self.beam_alpha = 0.0
        self.target_alpha = 0.0
        self.time = 0.0
        self.hand1_landmarks: Optional[List[Tuple[int, int]]] = None
        self.hand2_landmarks: Optional[List[Tuple[int, int]]] = None

        # Tracking alpha for each finger's join effect
        self.join_alphas = {idx: 0.0 for idx in [4, 8, 12, 16, 20]}

        # Fingertip index → color
        self.finger_colors = {
            4:  config.colors['thumb_line'],
            8:  config.colors['index_line'],
            12: config.colors['middle_line'],
            16: config.colors['ring_line'],
            20: config.colors['pinky_line'],
        }

    def update(self, dt: float, landmarks_list):
        """Update fade state and store landmark data"""
        self.time += dt

        current_hand_count = len(landmarks_list) if landmarks_list else 0
        self.target_alpha = 1.0 if current_hand_count >= 2 else 0.0

        alpha_diff = self.target_alpha - self.beam_alpha
        self.beam_alpha += alpha_diff * dt * self.config.beam_fade_speed
        self.beam_alpha = max(0.0, min(1.0, self.beam_alpha))

        if landmarks_list and len(landmarks_list) >= 2:
            self.hand1_landmarks = landmarks_list[0]
            self.hand2_landmarks = landmarks_list[1]
            
            # Update join effect alphas based on distance
            hand1 = self.hand1_landmarks
            hand2 = self.hand2_landmarks
            for idx in self.join_alphas.keys():
                if idx < len(hand1) and idx < len(hand2):
                    x1, y1 = hand1[idx]
                    x2, y2 = hand2[idx]
                    dist = math.hypot(x2 - x1, y2 - y1)
                    
                    target = 1.0 if dist < self.config.join_effect_distance_threshold else 0.0
                    j_diff = target - self.join_alphas[idx]
                    new_alpha = self.join_alphas[idx] + j_diff * dt * self.config.join_effect_fade_speed
                    self.join_alphas[idx] = max(0.0, min(1.0, new_alpha))
                else:
                    self._fade_out_join_alpha(idx, dt)
        else:
            self.hand1_landmarks = None
            self.hand2_landmarks = None
            for idx in self.join_alphas.keys():
                self._fade_out_join_alpha(idx, dt)

    def _fade_out_join_alpha(self, idx: int, dt: float):
        j_diff = 0.0 - self.join_alphas[idx]
        new_alpha = self.join_alphas[idx] + j_diff * dt * self.config.join_effect_fade_speed
        self.join_alphas[idx] = max(0.0, min(1.0, new_alpha))

    def _draw_neon_line(self, overlay: np.ndarray,
                        pt1: Tuple[int, int], pt2: Tuple[int, int],
                        color: Tuple[int, int, int]):
        """
        Draw a single neon fingertip connection line onto overlay.
        Multiple passes with decreasing thickness for soft glow.
        No black border — only colored layers.
        """
        # Outer soft glow layers - upgraded for richer, more premium spread
        glow_passes = [
            (40, 0.06),   # furthest spread, very soft bloom
            (28, 0.12),   # wide halo
            (18, 0.20),   # mid halo
            (10, 0.40),   # inner bright halo
            (5,  0.75),   # thick core
            (2,  1.00),   # intense center
        ]
        for thickness, alpha_mult in glow_passes:
            layer_color = tuple(int(c * alpha_mult) for c in color)
            cv2.line(overlay, pt1, pt2, layer_color, thickness, cv2.LINE_AA)

    def _draw_join_effect(self, overlay: np.ndarray, center: Tuple[int, int], color: Tuple[int, int, int], alpha: float):
        """
        Draw a concentrated energy orb/burst at the contact area.
        Combines a pulsing bright core with a delicate magic cross-flare.
        """
        intensity = self.config.join_effect_intensity * alpha
        base_size = self.config.join_effect_max_size
        
        # Orb pulse dynamic sizing (fast subtle pulsing jitter)
        pulse = math.sin(self.time * 20.0) * 0.1 + 1.0
        size = int(base_size * pulse * alpha)
        
        if size <= 0:
            return
            
        # Energy burst glowing layers
        passes = [
            (size, 0.10, color),                 # faint far glow
            (int(size * 0.65), 0.35, color),     # bright corona
            (int(size * 0.35), 0.70, color),     # intense primary core
            (int(size * 0.15) + 1, 1.0, (255, 255, 255)) # tiny pure white center spark
        ]
        
        for radius, a_mult, c in passes:
            if radius <= 0:
                continue
            effective_a = min(1.0, a_mult * intensity)
            layer_color = tuple(int(ch * effective_a) for ch in c)
            cv2.circle(overlay, center, radius, layer_color, -1, cv2.LINE_AA)
            
        # Draw a sleek magical 4-point star flash (lens flare style)
        star_len = int(size * 1.8)
        if star_len > 0:
            star_color = tuple(int(ch * 0.5 * intensity) for ch in color)
            # Horizontal flare
            cv2.line(overlay, (center[0] - star_len, center[1]), (center[0] + star_len, center[1]), star_color, 2, cv2.LINE_AA)
            cv2.line(overlay, (center[0] - int(star_len*0.5), center[1]), (center[0] + int(star_len*0.5), center[1]), (255,255,255), 1, cv2.LINE_AA)
            # Vertical flare
            cv2.line(overlay, (center[0], center[1] - star_len), (center[0], center[1] + star_len), star_color, 2, cv2.LINE_AA)
            cv2.line(overlay, (center[0], center[1] - int(star_len*0.5)), (center[0], center[1] + int(star_len*0.5)), (255,255,255), 1, cv2.LINE_AA)

    def draw(self, frame: np.ndarray) -> np.ndarray:
        """
        Draw fingertip-to-fingertip neon connections and join effects.
        Returns the modified frame (IMPORTANT: caller must use return value).
        """
        if self.beam_alpha <= 0.01:
            return frame
        if self.hand1_landmarks is None or self.hand2_landmarks is None:
            return frame

        h, w = frame.shape[:2]
        
        # Overlay for connection lines
        overlay = np.zeros((h, w, 3), dtype=np.uint8)
        
        # Dedicated overlay for join effects (for 100% additive sparks)
        join_overlay = np.zeros((h, w, 3), dtype=np.uint8)
        has_join_effect = False

        fingertip_indices = [4, 8, 12, 16, 20]
        hand1 = self.hand1_landmarks
        hand2 = self.hand2_landmarks

        for idx in fingertip_indices:
            if idx < len(hand1) and idx < len(hand2):
                pt1 = (int(hand1[idx][0]), int(hand1[idx][1]))
                pt2 = (int(hand2[idx][0]), int(hand2[idx][1]))
                color = self.finger_colors.get(idx, self.config.colors['beam_core'])
                
                # Render beam neon line
                self._draw_neon_line(overlay, pt1, pt2, color)
                
                # Render join effect if fingers are close
                join_alpha = self.join_alphas.get(idx, 0.0)
                if join_alpha > 0.01:
                    has_join_effect = True
                    mx = int((pt1[0] + pt2[0]) / 2)
                    my = int((pt1[1] + pt2[1]) / 2)
                    self._draw_join_effect(join_overlay, (mx, my), color, join_alpha)

        # Blend connection lines softly
        # beam_blend_alpha controls how visible the lines are
        effective_alpha = self.config.beam_blend_alpha * self.beam_alpha
        cv2.addWeighted(overlay, effective_alpha, frame, 1.0, 0, dst=frame)
        
        # Add join effects directly on top (bright additive blend without muting)
        if has_join_effect:
            cv2.add(frame, join_overlay, dst=frame)

        return frame

# ============================================================================
# MAGIC SHIELD EFFECT
# ============================================================================

class MagicShieldEffect:
    """Dr Strange style magical circular shield effect"""

    def __init__(self, config: Config):
        self.config = config
        self.time = 0.0
        self.current_alpha = 0.0
        self.fade_speed = 8.0
        self.last_center = None

    def update(self, dt: float, landmarks_list):
        self.time += dt
        
        target_alpha = 0.0
        
        # Activate ONLY when exactly one hand is detected
        if landmarks_list and len(landmarks_list) == 1:
            landmarks = landmarks_list[0]
            
            # Simple open palm gesture check:
            # Check if fingertips are further from wrist than PIP joints
            wrist = (landmarks[0][0], landmarks[0][1])
            is_open = True
            for tip_idx, pip_idx in zip([8, 12, 16, 20], [6, 10, 14, 18]):
                tip = (landmarks[tip_idx][0], landmarks[tip_idx][1])
                pip = (landmarks[pip_idx][0], landmarks[pip_idx][1])
                dist_tip = math.hypot(tip[0] - wrist[0], tip[1] - wrist[1])
                dist_pip = math.hypot(pip[0] - wrist[0], pip[1] - wrist[1])
                if dist_tip < dist_pip:
                    is_open = False
                    break
                    
            if is_open:
                target_alpha = 1.0
                # Update last known center safely
                palm_indices = [0, 5, 9, 13, 17]
                cx = int(sum(landmarks[i][0] for i in palm_indices) / len(palm_indices))
                cy = int(sum(landmarks[i][1] for i in palm_indices) / len(palm_indices))
                self.last_center = (cx, cy)
                
        alpha_diff = target_alpha - self.current_alpha
        self.current_alpha += alpha_diff * dt * self.fade_speed
        self.current_alpha = max(0.0, min(1.0, self.current_alpha))

    def draw(self, frame: np.ndarray) -> np.ndarray:
        if not self.config.enable_shield or self.current_alpha <= 0.01:
            return frame
        if self.last_center is None:
            return frame

        h, w = frame.shape[:2]
        shield_overlay = np.zeros((h, w, 3), dtype=np.uint8)
        
        # Mild flicker on glow intensity
        flicker = 1.0 + math.sin(self.time * 30.0) * 0.05
        intensity = self.config.shield_glow_intensity * self.current_alpha * flicker
        
        # Subtle scale pulsing
        pulse = math.sin(self.time * 5.0) * 0.02 + 1.0
        base_radius = int(self.config.shield_radius * pulse)
        
        color = self.config.shield_color
        
        angle_outer = self.time * self.config.shield_rotation_speed
        angle_inner = -self.time * self.config.shield_rotation_speed * 1.5
        
        self._draw_magic_circle(shield_overlay, self.last_center, base_radius, angle_outer, angle_inner, color, intensity)
        
        cv2.add(frame, shield_overlay, dst=frame)
        return frame

    def _draw_magic_circle(self, overlay: np.ndarray, center, radius, angle_outer, angle_inner, color, intensity):
        """Draw circular magic shield elements onto overlay with neon glow technique"""
        # Multi-layer drawing for neon glow
        thick_passes = [
            (24, 0.05),
            (16, 0.15),
            (8,  0.40),
            (3,  0.80),
            (1,  1.0)
        ]
        
        cx, cy = center
        
        for thickness, alpha in thick_passes:
            layer_alpha = alpha * intensity
            if layer_alpha <= 0: continue
            
            # gradient color effect: core is closer to white/bright yellow
            if thickness <= 3:
                r_c = min(255, color[0] + 100)
                g_c = min(255, color[1] + 100)
                b_c = min(255, color[2] + 100)
                c = (r_c, g_c, b_c)
            else:
                c = color
                
            layer_color = tuple(int(ch * layer_alpha) for ch in c)
            
            # 1. Main Outer Ring
            cv2.circle(overlay, center, radius, layer_color, thickness, cv2.LINE_AA)
            cv2.circle(overlay, center, max(1, radius - 15), layer_color, max(1, thickness - 1), cv2.LINE_AA)
            
            # 2. Outer Octagon
            if radius > 15:
                pts_oct = []
                for i in range(8):
                    theta = angle_outer + i * (math.pi / 4)
                    x = int(cx + (radius - 15) * math.cos(theta))
                    y = int(cy + (radius - 15) * math.sin(theta))
                    pts_oct.append((x, y))
                for i in range(8):
                    cv2.line(overlay, pts_oct[i], pts_oct[(i + 1) % 8], layer_color, max(1, thickness-1), cv2.LINE_AA)
            
            # 3. Inner Rotating Squares (giving that layered look)
            inner_r = max(5, radius - 45)
            pts_sq = []
            for i in range(4):
                theta = angle_inner + i * (math.pi / 2)
                x = int(cx + inner_r * math.cos(theta))
                y = int(cy + inner_r * math.sin(theta))
                pts_sq.append((x, y))
            for i in range(4):
                cv2.line(overlay, pts_sq[i], pts_sq[(i + 1) % 4], layer_color, thickness, cv2.LINE_AA)
                
            # 4. Connecting Radial Lines from Inner to Outer
            for i in range(12):
                theta = angle_outer + i * (math.pi / 6)
                x1 = int(cx + inner_r * math.cos(theta))
                y1 = int(cy + inner_r * math.sin(theta))
                x2 = int(cx + max(1, radius - 15) * math.cos(theta))
                y2 = int(cy + max(1, radius - 15) * math.sin(theta))
                cv2.line(overlay, (x1,y1), (x2,y2), layer_color, max(1, thickness-1), cv2.LINE_AA)
                
            # 5. Glowing Core (soft blend orb + small dot)
            core_r = int(25 * (1.0 + 0.1 * math.sin(self.time * 10.0)))
            if thickness > 3:
                cv2.circle(overlay, center, core_r, layer_color, -1, cv2.LINE_AA)
            elif thickness == 1:
                cv2.circle(overlay, center, 8, layer_color, -1, cv2.LINE_AA)
                
            # 6. Outer Runes/Arcs
            # Drawing disjoint arcs via cv2.ellipse
            arc_radius = int(radius + 20)
            axes = (arc_radius, arc_radius)
            for i in range(4):
                theta_mid = angle_inner * 1.5 + i * (math.pi / 2)
                start_rad = theta_mid - 0.2
                end_rad = theta_mid + 0.2
                cv2.ellipse(overlay, center, axes, 0, math.degrees(start_rad), math.degrees(end_rad), layer_color, thickness, cv2.LINE_AA)

# ============================================================================
# DR STRANGE SLING RING EFFECT
# ============================================================================

def is_open_palm(landmarks: List[Tuple[int, int]]) -> bool:
    """True when all four fingers are extended (open palm)"""
    if len(landmarks) < 21:
        return False
    wx, wy = landmarks[0]
    for tip_idx, pip_idx in zip([8, 12, 16, 20], [6, 10, 14, 18]):
        d_tip = math.hypot(landmarks[tip_idx][0] - wx, landmarks[tip_idx][1] - wy)
        d_pip = math.hypot(landmarks[pip_idx][0] - wx, landmarks[pip_idx][1] - wy)
        if d_tip < d_pip:
            return False
    return True


def is_fist(landmarks: List[Tuple[int, int]]) -> bool:
    """True when at least three fingers are curled in (closed fist)"""
    if len(landmarks) < 21:
        return False
    wx, wy = landmarks[0]
    curled = 0
    for tip_idx, pip_idx in zip([8, 12, 16, 20], [6, 10, 14, 18]):
        d_tip = math.hypot(landmarks[tip_idx][0] - wx, landmarks[tip_idx][1] - wy)
        d_pip = math.hypot(landmarks[pip_idx][0] - wx, landmarks[pip_idx][1] - wy)
        if d_tip < d_pip:
            curled += 1
    return curled >= 3


def ease_out_back(x: float) -> float:
    """Overshooting ease: the mandala 'snaps' open slightly past full size"""
    x = max(0.0, min(1.0, x))
    c1 = 1.70158
    c3 = c1 + 1.0
    return 1.0 + c3 * (x - 1.0) ** 3 + c1 * (x - 1.0) ** 2


class MandalaInstance:
    """State for one mandala attached to one hand"""

    def __init__(self):
        self.cx = 0.0
        self.cy = 0.0
        self.radius = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.alpha = 0.0
        self.target = 0.0
        self.phase = random.uniform(0, math.tau)
        self.matched = False
        self.kind = 'mandala'   # 'mandala' (open palm) or 'vortex' (fist)


class SlingRingEffect:
    """
    Doctor Strange style sling-ring mandala.
    Open your palm to the camera: a layered orange mandala snaps open,
    spins, and throws sparks. Works on both hands.
    """

    ORANGE = (0, 70, 235)      # BGR deep orange
    GOLD = (10, 125, 255)      # warm orange-gold
    HOT = (120, 200, 255)      # hot highlight (not pure white)

    def __init__(self, config: Config):
        self.config = config
        self.time = 0.0
        self.rings = [MandalaInstance(), MandalaInstance()]
        self.sparks: List[list] = []   # [x, y, vx, vy, life, max_life, scale]
        self.glyphs = self._make_glyphs(24)
        # Vortex: 9 concentric rings, each with evenly spaced streak arcs.
        # (radius fraction, arc count, arc length, angular speed, thickness)
        self.vortex_rings = []
        for i in range(9):
            rf = 0.22 + i * 0.105
            direction = 1 if i % 2 == 0 else -1
            speed = direction * (1.0 + 0.32 * (8 - i))
            count = 3 if i % 2 == 0 else 4
            length = (math.tau / count) * 0.62
            self.vortex_rings.append((rf, count, length, speed, 2 if i % 3 == 0 else 1))

    @staticmethod
    def _make_glyphs(count: int, seed: int = 0):
        """Hand-designed rune set; the ring repeats them in a regular pattern."""
        base = [
            [[(-1, 1), (1, 1), (0, -1), (-1, 1)]],                       # triangle
            [[(0, -1), (0, 1)], [(-1, 0), (1, 0)]],                      # cross
            [[(-1, -1), (0, 0), (1, -1)], [(-1, 0.3), (0, 1), (1, 0.3)]],  # chevrons
            [[(0, -1), (1, 0), (0, 1), (-1, 0), (0, -1)]],               # diamond
            [[(-1, -1), (-1, 1)], [(1, -1), (1, 1)], [(-1, 0), (1, 0)]],  # H
            [[(-1, -1), (0, 0), (1, -1)], [(0, 0), (0, 1)]],             # Y
        ]
        return [base[i % len(base)] for i in range(count)]

    # ------------------------------------------------------------------ update
    def update(self, dt: float, landmarks_list):
        dt = max(1e-4, min(dt, 0.1))
        self.time += dt

        for ring in self.rings:
            ring.matched = False

        detections = []
        for lm in (landmarks_list or []):
            if is_open_palm(lm):
                kind = 'mandala'
            elif is_fist(lm):
                kind = 'vortex'
            else:
                continue
            idx = [0, 5, 9, 13, 17]
            cx = sum(lm[i][0] for i in idx) / len(idx)
            cy = sum(lm[i][1] for i in idx) / len(idx)
            size = math.hypot(lm[9][0] - lm[0][0], lm[9][1] - lm[0][1])
            detections.append((cx, cy, size * self.config.strange_radius_scale, kind))

        follow = 1.0 - math.exp(-dt * 18.0)
        for cx, cy, radius, kind in detections:
            # Prefer the nearest already-active mandala so hands don't swap
            best, best_d = None, 350.0
            for ring in self.rings:
                if ring.matched or ring.alpha <= 0.02:
                    continue
                d = math.hypot(ring.cx - cx, ring.cy - cy)
                if d < best_d:
                    best, best_d = ring, d
            if best is None:
                free = [r for r in self.rings if not r.matched]
                if not free:
                    continue
                best = min(free, key=lambda r: r.alpha)
                if best.alpha <= 0.02:
                    best.cx, best.cy, best.radius = cx, cy, radius
                    best.phase = random.uniform(0, math.tau)
            if best.kind != kind:
                best.kind = kind
                best.alpha = min(best.alpha, 0.25)   # re-animate on gesture change
            best.matched = True
            best.target = 1.0
            px, py = best.cx, best.cy
            best.cx += (cx - best.cx) * follow
            best.cy += (cy - best.cy) * follow
            best.radius += (radius - best.radius) * follow
            best.vx = (best.cx - px) / dt
            best.vy = (best.cy - py) / dt

        for ring in self.rings:
            if not ring.matched:
                ring.target = 0.0
                ring.vx = ring.vy = 0.0
            if ring.target > ring.alpha:
                ring.alpha = min(1.0, ring.alpha + dt * 2.4)    # snap open ~0.4s
            else:
                ring.alpha = max(0.0, ring.alpha - dt * 4.0)    # close faster
            if ring.alpha > 0.02:
                self._emit_sparks(ring, dt)

        self._update_sparks(dt)

    def _emit_sparks(self, ring: MandalaInstance, dt: float):
        if len(self.sparks) > 500:
            return
        r = ring.radius * ease_out_back(ring.alpha)
        scale = max(0.4, r / 150.0)
        speed = math.hypot(ring.vx, ring.vy)

        n_edge = self.config.strange_spark_rate * ring.alpha * dt
        n_move = min(speed / 500.0, 1.0) * 90.0 * dt
        for kind, n in (("edge", n_edge), ("move", n_move)):
            count = int(n) + (1 if random.random() < (n - int(n)) else 0)
            for _ in range(count):
                th = random.uniform(0, math.tau)
                tx, ty = -math.sin(th), math.cos(th)    # tangent
                ux, uy = math.cos(th), math.sin(th)     # radial
                if kind == "edge":
                    rr = r * random.uniform(0.94, 1.04)
                    s_t = random.uniform(80, 300) * random.choice((-1, 1)) * scale
                    s_r = random.uniform(-30, 180) * scale
                else:
                    rr = r * random.uniform(0.2, 1.0)
                    s_t = random.uniform(-120, 120) * scale
                    s_r = random.uniform(0, 160) * scale
                vx = tx * s_t + ux * s_r + ring.vx * 0.25
                vy = ty * s_t + uy * s_r + ring.vy * 0.25 - random.uniform(0, 60)
                life = random.uniform(0.4, 1.1)
                self.sparks.append([ring.cx + ux * rr, ring.cy + uy * rr,
                                    vx, vy, life, life, scale])

    def _update_sparks(self, dt: float):
        alive = []
        drag = math.exp(-1.6 * dt)
        for s in self.sparks:
            s[4] -= dt
            if s[4] <= 0:
                continue
            s[2] *= drag
            s[3] = s[3] * drag + 420.0 * dt     # gravity: sparks drift downward
            s[0] += s[2] * dt
            s[1] += s[3] * dt
            alive.append(s)
        self.sparks = alive

    # -------------------------------------------------------------------- draw
    @staticmethod
    def _c(color, b):
        b = max(0.0, min(1.0, b))
        return (int(color[0] * b), int(color[1] * b), int(color[2] * b))

    def max_alpha(self) -> float:
        return max((r.alpha for r in self.rings), default=0.0)

    def has_content(self) -> bool:
        return self.max_alpha() > 0.01 or bool(self.sparks)

    def render(self, core: np.ndarray):
        """Draw mandalas/vortices and sparks onto the shared additive overlay"""
        for ring in self.rings:
            if ring.alpha <= 0.01:
                continue
            if ring.kind == 'vortex':
                self._draw_vortex(core, ring)
            else:
                self._draw_mandala(core, ring)
        self._draw_sparks(core)

    def _draw_sparks(self, core: np.ndarray):
        for x, y, vx, vy, life, max_life, scale in self.sparks:
            age = 1.0 - life / max_life
            b = (1.0 - age) ** 1.3
            color = self.HOT if age < 0.25 else (self.GOLD if age < 0.6 else self.ORANGE)
            p1 = (int(x), int(y))
            p0 = (int(x - vx * 0.025), int(y - vy * 0.025))
            cv2.line(core, p0, p1, self._c(color, b * 0.8), 1, cv2.LINE_AA)

    def _draw_mandala(self, core: np.ndarray, ring: MandalaInstance):
        """
        Clean, symmetric mandala. Rings unfold from the centre outward one after
        another (each overshooting slightly into place), then spin steadily in
        alternating directions.
        """
        vis = ring.alpha
        Rfull = ring.radius
        if Rfull < 6:
            return
        cx, cy = ring.cx, ring.cy
        center = (int(cx), int(cy))
        t = self.time * self.config.strange_rotation_speed + ring.phase
        C = self._c
        line = cv2.LINE_AA

        def reveal(k):          # 0..1 progress for ring k (outer = 0 appears last)
            return max(0.0, min(1.0, vis * 1.9 - (5 - k) * 0.16))

        def sc(k):              # ring radius scale: pops outward into place
            return 0.55 + 0.45 * ease_out_back(reveal(k))

        def polar(r, th):
            return (int(cx + r * math.cos(th)), int(cy + r * math.sin(th)))

        # Soft warm fill behind everything
        for frac, a in ((0.98, 0.03), (0.72, 0.04), (0.45, 0.05)):
            cv2.circle(core, center, int(Rfull * frac * sc(0)), C(self.ORANGE, a * vis), -1, line)

        # ---------- ring 0: outer frame, fine ticks, twin comets ----------
        k = 0; R = Rfull * sc(k); b = reveal(k)
        cv2.circle(core, center, int(R), C(self.GOLD, b), 2, line)
        cv2.circle(core, center, int(R * 0.975), C(self.ORANGE, b * 0.8), 1, line)
        spin = t * 0.18
        for i in range(120):
            th = spin + i * math.tau / 120
            long_tick = (i % 10 == 0)
            r1 = R * 0.935
            r2 = R * (0.962 if long_tick else 0.95)
            cv2.line(core, polar(r1, th), polar(r2, th),
                     C(self.GOLD if long_tick else self.ORANGE, b * (1.0 if long_tick else 0.7)),
                     1, line)
        for base in (t * 1.4, t * 1.4 + math.pi):          # two comets, opposite sides
            for i in range(24):
                fade = 1.0 - i / 24.0
                a0 = base - i * 0.045
                cv2.line(core, polar(R, a0), polar(R, a0 - 0.045),
                         C(self.HOT, fade * b), 3 if i < 8 else 2, line)
            cv2.circle(core, polar(R, base), 3, C(self.HOT, b), -1, line)

        # ---------- ring 1: bold arc segments (clockwise) ----------
        k = 1; R = Rfull * sc(k); b = reveal(k)
        r_arc = int(R * 0.88)
        for i in range(8):
            start = math.degrees(t * 0.55) + i * 45
            cv2.ellipse(core, center, (r_arc, r_arc), 0, start, start + 33,
                        C(self.GOLD, b), 3, line)
        cv2.circle(core, center, int(R * 0.80), C(self.ORANGE, b * 0.8), 1, line)

        # ---------- ring 2: lens / petal ring (counter-clockwise) ----------
        k = 2; R = Rfull * sc(k); b = reveal(k)
        n_l = 24
        for i in range(n_l):
            th = -t * 0.4 + i * math.tau / n_l
            lens = np.array([polar(R * 0.695, th), polar(R * 0.745, th + 0.05),
                             polar(R * 0.79, th), polar(R * 0.745, th - 0.05)],
                            dtype=np.int32)
            cv2.polylines(core, [lens], True, C(self.GOLD, b * 0.9), 1, line)
            cv2.circle(core, polar(R * 0.745, th), 1, C(self.HOT, b), -1, line)
        cv2.circle(core, center, int(R * 0.695), C(self.ORANGE, b * 0.8), 1, line)

        # ---------- ring 3: rune band (clockwise) ----------
        k = 3; R = Rfull * sc(k); b = reveal(k)
        cv2.circle(core, center, int(R * 0.545), C(self.ORANGE, b * 0.8), 1, line)
        g = R * 0.028
        n_g = len(self.glyphs)
        for i, strokes in enumerate(self.glyphs):
            th = t * 0.28 + i * math.tau / n_g
            ux, uy = math.cos(th), math.sin(th)
            tx, ty = -uy, ux
            rc = R * 0.62
            for pts in strokes:
                poly = np.array([[cx + ux * rc + tx * x * g + ux * y * g,
                                  cy + uy * rc + ty * x * g + uy * y * g]
                                 for x, y in pts], dtype=np.int32)
                cv2.polylines(core, [poly], False, C(self.GOLD, b * 0.95), 1, line)

        # ---------- ring 4: single hexagram in a circle (counter-clockwise) ----------
        k = 4; R = Rfull * sc(k); b = reveal(k)
        cv2.circle(core, center, int(R * 0.50), C(self.GOLD, b), 2, line)
        for off in (0.0, math.pi / 3):
            tri = np.array([polar(R * 0.50, -t * 0.35 + off + j * math.tau / 3)
                            for j in range(3)], dtype=np.int32)
            cv2.polylines(core, [tri], True, C(self.GOLD, b * 0.9), 1, line)
        for j in range(6):
            cv2.circle(core, polar(R * 0.50, -t * 0.35 + j * math.pi / 3), 3,
                       C(self.HOT, b), -1, line)

        # ---------- ring 5: lotus petals, dot ring, centre ----------
        k = 5; R = Rfull * sc(k); b = reveal(k)
        for i in range(12):
            th = t * 0.7 + i * math.tau / 12
            petal = np.array([polar(R * 0.10, th), polar(R * 0.20, th + 0.20),
                              polar(R * 0.33, th), polar(R * 0.20, th - 0.20)],
                             dtype=np.int32)
            cv2.polylines(core, [petal], True, C(self.HOT, b * 0.85), 1, line)
        for i in range(12):
            cv2.circle(core, polar(R * 0.38, -t * 0.5 + i * math.tau / 12), 1,
                       C(self.GOLD, b), -1, line)
        pulse = 1.0 + 0.10 * math.sin(self.time * 5.0)
        cv2.circle(core, center, int(R * 0.12 * pulse), C(self.GOLD, b), 1, line)
        cv2.circle(core, center, max(2, int(R * 0.05 * pulse)), C(self.HOT, b), -1, line)


    def _draw_vortex(self, core: np.ndarray, ring: MandalaInstance):
        """Fist gesture: tidy concentric streak rings spinning in opposite directions"""
        vis = ring.alpha
        R = ring.radius * 1.25 * ease_out_back(vis)
        if R < 6:
            return
        cx, cy = ring.cx, ring.cy
        t = self.time * self.config.strange_rotation_speed + ring.phase
        C = self._c
        line = cv2.LINE_AA
        center = (int(cx), int(cy))

        for frac in (0.45, 0.28):
            cv2.circle(core, center, int(R * frac), C(self.ORANGE, 0.05 * vis), -1, line)
        cv2.circle(core, center, int(R * 1.0), C(self.ORANGE, 0.45 * vis), 1, line)

        for rf, count, length, speed, thick in self.vortex_rings:
            r0 = R * rf
            for j in range(count):
                a_head = speed * t + j * math.tau / count
                n = 18
                pts = []
                for k in range(n + 1):
                    a = a_head - np.sign(speed) * length * k / n   # tail trails behind the head
                    pts.append((cx + r0 * math.cos(a), cy + r0 * math.sin(a)))
                pts = np.array(pts, dtype=np.int32)
                third = n // 3
                for q, fade in enumerate((1.0, 0.6, 0.28)):
                    seg = pts[q * third: (q + 1) * third + 1]
                    col = self.HOT if (q == 0 and rf < 0.5) else self.GOLD
                    cv2.polylines(core, [seg], False, C(col, fade * vis), thick, line)

        pulse = 1.0 + 0.1 * math.sin(self.time * 8.0)
        cv2.circle(core, center, int(R * 0.09 * pulse), C(self.GOLD, 0.5 * vis), -1, line)


class FireEffect:
    """One hand in view: flames licking off the hand, wrapped in a glowing wireframe web"""

    BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
             (9, 10), (10, 11), (11, 12), (13, 14), (14, 15), (15, 16),
             (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17), (0, 17)]
    TIPS = {(3, 4), (7, 8), (11, 12), (15, 16), (19, 20)}
    # age 0 -> 1 colour ramp (BGR): white-yellow -> orange -> red -> dark ember
    RAMP = [(0.0, (140, 225, 255)), (0.2, (25, 160, 255)),
            (0.55, (0, 80, 250)), (1.0, (0, 25, 140))]
    MAX_PARTICLES = 650

    def __init__(self, config: Config):
        self.config = config
        self.time = 0.0
        self.alpha = 0.0
        self.center = None
        self.size = 120.0
        self.vel = np.zeros(2)
        self.lm = None
        self.p = np.zeros((0, 2), np.float32)
        self.v = np.zeros((0, 2), np.float32)
        self.life = np.zeros(0, np.float32)
        self.max_life = np.ones(0, np.float32)
        self.rad = np.zeros(0, np.float32)
        self.bone_a = np.array([a for a, b in self.BONES])
        self.bone_b = np.array([b for a, b in self.BONES])
        w = np.array([3.0 if bn in self.TIPS else (2.0 if bn[0] in (0, 5, 9, 13, 17) else 1.5)
                      for bn in self.BONES])
        self.bone_w = w / w.sum()

    @property
    def count(self) -> int:
        return len(self.life)

    def has_content(self) -> bool:
        return self.alpha > 0.01 or self.count > 0

    def update(self, dt: float, landmarks_list):
        dt = max(1e-4, min(dt, 0.1))
        self.time += dt
        lm = landmarks_list[0] if landmarks_list else None
        if lm is not None:
            self.lm = np.array(lm, dtype=np.float32)
            idx = [0, 5, 9, 13, 17]
            c = self.lm[idx].mean(axis=0)
            if self.center is not None:
                self.vel = 0.7 * self.vel + 0.3 * ((c - self.center) / dt)
            self.center = c
            self.size = max(40.0, float(np.hypot(*(self.lm[9] - self.lm[0]))))
            self.alpha = min(1.0, self.alpha + dt * 5.0)
            self._emit(dt)
        else:
            self.alpha = max(0.0, self.alpha - dt * 4.0)
            self.vel *= 0.8
        self._step(dt)

    def _emit(self, dt: float):
        room = self.MAX_PARTICLES - self.count
        n_float = self.config.fire_rate * self.alpha * dt
        n = min(room, int(n_float) + (1 if random.random() < n_float - int(n_float) else 0))
        if n <= 0:
            return
        s = float(np.clip(self.size / 150.0, 0.4, 2.5))
        bi = np.random.choice(len(self.BONES), size=n, p=self.bone_w)
        t = np.random.rand(n, 1).astype(np.float32)
        pos = self.lm[self.bone_a[bi]] * (1 - t) + self.lm[self.bone_b[bi]] * t
        # A third of the flames come from the palm itself
        palm = np.random.rand(n) < 0.3
        if palm.any():
            off = (np.random.randn(int(palm.sum()), 2) * self.size * 0.25).astype(np.float32)
            pos[palm] = self.center + off
        pos += np.random.randn(n, 2).astype(np.float32) * 4 * s
        vel = np.empty((n, 2), np.float32)
        vel[:, 0] = np.random.randn(n) * 35 * s
        vel[:, 1] = -np.random.uniform(140, 420, n) * s
        vel += (self.vel * 0.3).astype(np.float32)
        life = np.random.uniform(0.5, 1.25, n).astype(np.float32)
        rad = (np.random.uniform(3, 8, n) * s).astype(np.float32)
        self.p = np.concatenate([self.p, pos])
        self.v = np.concatenate([self.v, vel])
        self.life = np.concatenate([self.life, life])
        self.max_life = np.concatenate([self.max_life, life.copy()])
        self.rad = np.concatenate([self.rad, rad])

    def _step(self, dt: float):
        if self.count == 0:
            return
        s = float(np.clip(self.size / 150.0, 0.4, 2.5))
        self.life -= dt
        keep = self.life > 0
        if not keep.all():
            self.p, self.v = self.p[keep], self.v[keep]
            self.life, self.max_life, self.rad = self.life[keep], self.max_life[keep], self.rad[keep]
        if self.count == 0:
            return
        self.v *= math.exp(-0.8 * dt)
        self.v[:, 1] -= 70 * s * dt                              # buoyancy
        self.v[:, 0] += np.sin(self.time * 9 + self.p[:, 1] * 0.04 +
                               self.p[:, 0] * 0.03) * 150 * s * dt   # flicker/turbulence
        self.p += self.v * dt

    def _ramp(self, a: float):
        for (a0, c0), (a1, c1) in zip(self.RAMP[:-1], self.RAMP[1:]):
            if a <= a1:
                f = (a - a0) / (a1 - a0)
                return (c0[0] + (c1[0] - c0[0]) * f,
                        c0[1] + (c1[1] - c0[1]) * f,
                        c0[2] + (c1[2] - c0[2]) * f)
        return self.RAMP[-1][1]

    def render(self, core: np.ndarray):
        if not self.has_content():
            return
        s = float(np.clip(self.size / 150.0, 0.4, 2.5))
        line = cv2.LINE_AA

        # Warm light cast on the hand + glowing fingertips
        if self.center is not None and self.alpha > 0.01:
            flick = 1.0 + 0.12 * math.sin(self.time * 23.0) + 0.06 * math.sin(self.time * 37.0)
            cx, cy = int(self.center[0]), int(self.center[1])
            k = flick * self.alpha
            for i in range(16):
                frac = 1.5 - i * 0.07
                col = (0, int(100 * 0.014 * k), int(255 * 0.014 * k))
                cv2.circle(core, (cx, cy), int(self.size * frac), col, -1, line)
            if self.lm is not None:
                for tip in (4, 8, 12, 16, 20):
                    pt = (int(self.lm[tip][0]), int(self.lm[tip][1]))
                    cv2.circle(core, pt, max(2, int(6 * s)),
                               (int(120 * self.alpha), int(220 * self.alpha), int(255 * self.alpha)),
                               -1, line)

        n = self.count
        if n == 0:
            return
        age = 1.0 - self.life / self.max_life

        # Wireframe web: connect nearby flame particles
        sel = np.where(age < 0.75)[0][:260]
        if len(sel) > 1:
            P = self.p[sel]
            d2 = ((P[:, None, :] - P[None, :, :]) ** 2).sum(-1)
            ii, jj = np.where(np.triu(d2 < (75 * s) ** 2, k=1))
            if len(ii) > 240:
                pick = np.random.choice(len(ii), 240, replace=False)
                ii, jj = ii[pick], jj[pick]
            for a, b in zip(ii, jj):
                br = max(0.0, 1.0 - 0.5 * (age[sel[a]] + age[sel[b]]))
                cv2.line(core, (int(P[a, 0]), int(P[a, 1])), (int(P[b, 0]), int(P[b, 1])),
                         (int(10 * br), int(90 * br), int(255 * br)), 2 if br > 0.6 else 1, line)

        # Flame blobs (additive overlap builds up to white-yellow cores)
        for i in range(n):
            a = float(age[i])
            r = max(1, int(self.rad[i] * (1.0 - 0.6 * a)))
            b = (1.0 - a) ** 1.1 * 0.55
            c = self._ramp(a)
            col = (int(c[0] * b), int(c[1] * b), int(c[2] * b))
            x, y = float(self.p[i, 0]), float(self.p[i, 1])
            tail = (int(x - self.v[i, 0] * 0.06), int(y - self.v[i, 1] * 0.06))
            cv2.line(core, tail, (int(x), int(y)), col, max(1, int(r * 0.7)), line)
            cv2.circle(core, (int(x), int(y)), max(1, r // 2 + 1), col, -1, line)


class StrangeVFX:
    """
    Coordinates the whole Doctor Strange show:
      1 hand            -> fire + wireframe web
      2 hands, open     -> sling-ring mandala on each palm
      2 hands, fists    -> spinning energy vortex
    """

    def __init__(self, config: Config):
        self.config = config
        self.mandalas = SlingRingEffect(config)
        self.fire = FireEffect(config)
        self.count = 0          # debounced number of hands
        self._cand = 0
        self._cand_t = 0.0

    def update(self, dt: float, landmarks_list):
        lms = landmarks_list or []
        n = len(lms)
        # Debounce hand-count changes so one dropped detection doesn't flash modes
        if n == self.count:
            self._cand, self._cand_t = n, 0.0
        else:
            if n == self._cand:
                self._cand_t += dt
            else:
                self._cand, self._cand_t = n, 0.0
            if self._cand_t >= 0.12:
                self.count = n
        self.mandalas.update(dt, lms if self.count >= 2 else [])
        self.fire.update(dt, lms[:1] if (self.count == 1 and n >= 1) else [])

    def draw(self, frame: np.ndarray) -> np.ndarray:
        if not self.config.enable_strange:
            return frame
        m, f = self.mandalas, self.fire
        if not (m.has_content() or f.has_content()):
            return frame

        h, w = frame.shape[:2]
        dim = max(self.config.strange_dim * m.max_alpha(), 0.18 * f.alpha)
        if dim > 0.001:
            frame = cv2.convertScaleAbs(frame, alpha=1.0 - dim)

        core = np.zeros((h, w, 3), dtype=np.uint8)
        m.render(core)
        f.render(core)

        # Two-level glow computed on a downscaled copy (fast)
        small = cv2.resize(core, (max(1, w // 4), max(1, h // 4)),
                           interpolation=cv2.INTER_AREA)
        g1 = cv2.GaussianBlur(small, (0, 0), 2.5)
        g2 = cv2.GaussianBlur(small, (0, 0), 8.0)
        glow = cv2.addWeighted(g1, 0.9, g2, 1.3, 0)
        glow = cv2.resize(glow, (w, h), interpolation=cv2.INTER_LINEAR)

        cv2.add(frame, core, dst=frame)
        cv2.add(frame, glow, dst=frame)
        return frame


# ============================================================================
# MAIN APPLICATION
# ============================================================================

class HandVFXApp:
    """Main application class"""

    def __init__(self):
        self.config = Config()
        self.hand_tracker = HandTracker(self.config)
        self.neon_renderer = NeonRenderer(self.config)
        self.beam_effect = BeamEffect(self.config)
        self.shield_effect = MagicShieldEffect(self.config)
        self.strange_effect = StrangeVFX(self.config)
        self.last_time = time.time()
        self.frame_count = 0

        # Camera init with macOS fallback
        print("[VFX] Opening webcam...")
        self.cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
        if not self.cap.isOpened():
            print("[VFX] CAP_AVFOUNDATION failed, trying default backend...")
            self.cap = cv2.VideoCapture(0)

        if not self.cap.isOpened():
            print("[VFX] ERROR: Could not open webcam on index 0, trying index 1...")
            self.cap = cv2.VideoCapture(1)

        if not self.cap.isOpened():
            print("[VFX] ERROR: No webcam found. Exiting.")
            self.cap = None
            return

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        print("[VFX] Webcam opened successfully.")

        cv2.namedWindow("Hand VFX System", cv2.WINDOW_NORMAL)
        print("[VFX] Window created.")

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Process a single frame and return it with VFX applied"""
        current_time = time.time()
        dt = current_time - self.last_time
        self.last_time = current_time

        self.neon_renderer.update(dt)

        landmarks_list = self.hand_tracker.detect_hands(frame)

        if landmarks_list:
            hand_colors = [
                self.config.colors['primary'],
                self.config.colors['secondary'],
            ]
            for hand_idx, landmarks in enumerate(landmarks_list):
                color = hand_colors[hand_idx % len(hand_colors)]
                if self.config.enable_skeleton:
                    self.neon_renderer.draw_hand_skeleton(frame, landmarks, color)
                self.neon_renderer.draw_hand_aura(frame, landmarks, color)

        # Update and draw beam connections
        if self.config.enable_beam:
            self.beam_effect.update(dt, landmarks_list)
            frame = self.beam_effect.draw(frame)  # MUST use returned frame

        # Update and draw magic shield
        self.shield_effect.update(dt, landmarks_list)
        frame = self.shield_effect.draw(frame)

        # Cinematic tint overlay
        if self.config.cinematic_darkening > 0:
            tint = np.full_like(frame, (10, 5, 20), dtype=np.uint8)
            cv2.addWeighted(frame, 1.0 - self.config.cinematic_darkening,
                            tint, self.config.cinematic_darkening, 0, dst=frame)

        # Subtle bloom
        if self.config.bloom_intensity > 0:
            bloom = cv2.GaussianBlur(frame, (21, 21), 0)
            cv2.addWeighted(frame, 1.0, bloom, self.config.bloom_intensity, 0, dst=frame)

        # Dr Strange mandala goes on last so tint/bloom don't mute it
        self.strange_effect.update(dt, landmarks_list)
        frame = self.strange_effect.draw(frame)

        self.draw_info(frame)
        return frame

    def draw_info(self, frame: np.ndarray):
        """Draw HUD text"""
        lines = [
            "Hand VFX  |  q: quit  |  1 hand: fire   2 open palms: sling ring   2 fists: vortex",
            f"Strange: {'ON' if self.config.enable_strange else 'OFF'} (d)  "
            f"Skeleton: {'ON' if self.config.enable_skeleton else 'OFF'} (k)  "
            f"Aura: {'ON' if self.config.enable_aura else 'OFF'} (a)  "
            f"Beam: {'ON' if self.config.enable_beam else 'OFF'} (b)  "
            f"Shield: {'ON' if self.config.enable_shield else 'OFF'} (s)",
        ]
        y = 28
        for text in lines:
            cv2.putText(frame, text, (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
            y += 24

    def handle_key(self, key: int):
        """Handle keyboard input"""
        if key == ord('a'):
            self.config.enable_aura = not self.config.enable_aura
            print(f"[VFX] Aura: {'ON' if self.config.enable_aura else 'OFF'}")
        elif key == ord('b'):
            self.config.enable_beam = not self.config.enable_beam
            print(f"[VFX] Beam: {'ON' if self.config.enable_beam else 'OFF'}")
        elif key == ord('d'):
            self.config.enable_strange = not self.config.enable_strange
            print(f"[VFX] Strange: {'ON' if self.config.enable_strange else 'OFF'}")
        elif key == ord('k'):
            self.config.enable_skeleton = not self.config.enable_skeleton
            print(f"[VFX] Skeleton: {'ON' if self.config.enable_skeleton else 'OFF'}")
        elif key == ord('s'):
            self.config.enable_shield = not self.config.enable_shield
            print(f"[VFX] Shield: {'ON' if self.config.enable_shield else 'OFF'}")

    def run(self):
        """Main application loop"""
        if self.cap is None:
            print("[VFX] Cannot run — no camera available.")
            return

        print("[VFX] Starting. Controls: q=quit  d=strange  k=skeleton  a=aura  b=beam  s=shield")

        # Validate first frame
        ret, frame = self.cap.read()
        if not ret or frame is None:
            print("[VFX] ERROR: Could not read first frame.")
            self.cap.release()
            return
        print("[VFX] First frame received. Entering main loop.")

        try:
            while True:
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    print("[VFX] WARNING: Frame read failed, retrying...")
                    continue

                frame = cv2.flip(frame, 1)
                processed = self.process_frame(frame)

                cv2.imshow("Hand VFX System", processed)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("[VFX] Quit key pressed.")
                    break
                self.handle_key(key)

                self.frame_count += 1

        except KeyboardInterrupt:
            print("[VFX] Interrupted by user.")

        finally:
            self.cap.release()
            self.hand_tracker.close()
            cv2.destroyAllWindows()
            print("[VFX] Application closed.")


def main():
    app = HandVFXApp()
    app.run()


if __name__ == "__main__":
    main()