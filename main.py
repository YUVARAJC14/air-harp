"""Air Harp v2
1. Pinch thumb+index on one hand, then on the other hand -> a string stretches between your fingers.
2. Move your hands to choose the length (shorter = higher note). Release -> the string STAYS, silent.
3. Make as many strings as you like.
4. Swipe your fingers across the strings (like a guitar) -> each string you cross plays its note.

Keys:  q quit | c clear all strings | u undo last string | s change scale | l show/hide hand dots
"""
import math
import random
import threading
import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
import sounddevice as sd

# ===================== SETTINGS (safe to tweak) =====================
CAM_W, CAM_H = 640, 480
DETECT_W, DETECT_H = 320, 240   # tracking runs on a small copy of the frame (cheaper to convert)
PINCH_ON = 0.28         # pinch starts when thumb-index gap < 28% of hand size
PINCH_OFF = 0.42        # pinch ends when gap > 42% of hand size
SMOOTH = 0.45           # 0 = no smoothing (jittery) ... 0.9 = very smooth (laggy)
LOST_GRACE = 6          # frames a hand may vanish before it counts as gone
MIN_LEN, MAX_LEN = 0.06, 0.85   # string length as a fraction of frame width -> note range
MIN_COMMIT = 0.05       # strings shorter than this are thrown away
MAX_STRINGS = 24
PLAY_TIPS = [8, 12, 16, 20]     # fingertips that can pluck (index, middle, ring, pinky)
MIN_SWIPE = 5           # pixels a fingertip must move in one frame to count as a swipe
STRING_COOLDOWN = 0.15  # seconds before the same string can be plucked again
HAND_GUARD = 0.5        # seconds after a pinch ends before that hand can pluck
SR = 44100
SCALES = {
    "pentatonic": [0, 2, 4, 7, 9],
    "major": [0, 2, 4, 5, 7, 9, 11],
    "chromatic": list(range(12)),
}
SCALE_ORDER = ["pentatonic", "major", "chromatic"]
OCTAVES = 3
BASE_MIDI = 48          # C3
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


# ===================== NOTES AND SOUND =====================
def build_notes(scale_name):
    return [BASE_MIDI + 12 * o + off for o in range(OCTAVES) for off in SCALES[scale_name]]


def midi_name(m):
    return NOTE_NAMES[m % 12] + str(m // 12 - 1)


def midi_freq(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def length_to_midi(frac, notes):
    """String length (fraction of frame width) -> note. Shorter = higher."""
    t = min(1.0, max(0.0, (frac - MIN_LEN) / (MAX_LEN - MIN_LEN)))
    return notes[int(round((1.0 - t) * (len(notes) - 1)))]


def karplus_strong(freq, seconds=3.0):
    """Plucked-string sound: a burst of noise looping and slowly smoothing out."""
    n = int(SR * seconds)
    period = max(2, int(round(SR / freq - 0.5)))
    rnd = random.Random(7)
    buf = [rnd.uniform(-1, 1) for _ in range(period)]
    buf = [(buf[i] + buf[i - 1]) * 0.5 for i in range(period)]   # soften the attack
    mean = sum(buf) / period
    buf = [x - mean for x in buf]                                # remove DC offset
    decay = 0.5 ** (1.0 / (freq * 0.9))
    out = [0.0] * n
    for i in range(n):
        j = i % period
        k = j + 1 if j + 1 < period else 0
        out[i] = buf[j]
        buf[j] = decay * 0.5 * (buf[j] + buf[k])
    arr = np.array(out, dtype=np.float32)
    fade = int(SR * 0.3)
    arr[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    arr /= np.abs(arr).max() + 1e-9
    return arr * 0.9


ALL_MIDI = range(BASE_MIDI, BASE_MIDI + 12 * OCTAVES)


class Audio:
    """Plays many notes at once through a callback stream."""

    def __init__(self):
        print("Building harp sounds (takes a second)...")
        self.samples = {m: karplus_strong(midi_freq(m)) for m in ALL_MIDI}
        self.voices = []    # each voice: [samples, position, gain]
        self.lock = threading.Lock()
        self.stream = sd.OutputStream(samplerate=SR, channels=1, dtype="float32",
                                      blocksize=512, latency="low", callback=self._callback)
        self.stream.start()

    def play(self, midi, gain):
        with self.lock:
            self.voices.append([self.samples[midi], 0, gain])
            if len(self.voices) > 16:
                self.voices.pop(0)

    def _callback(self, outdata, frames, time_info, status):
        out = np.zeros(frames, dtype=np.float32)
        with self.lock:
            alive = []
            for v in self.voices:
                chunk = v[0][v[1]:v[1] + frames]
                out[:len(chunk)] += chunk * v[2]
                v[1] += frames
                if v[1] < len(v[0]):
                    alive.append(v)
            self.voices = alive
        outdata[:, 0] = np.clip(out * 0.5, -1.0, 1.0)

    def close(self):
        self.stream.stop()
        self.stream.close()


# ===================== DRAWING AND GEOMETRY HELPERS =====================
def hue_color(h):
    hsv = np.uint8([[[h, 255, 255]]])
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


MIDI_COLORS = {m: hue_color(int((m - BASE_MIDI) * 150 / (12 * OCTAVES - 1))) for m in ALL_MIDI}
HAND_CONNECTIONS = list(mp.solutions.hands.HAND_CONNECTIONS)


def dim(color, k):
    return tuple(int(c * k) for c in color)


def segment_cross(a, b, c, d):
    """If segment a-b crosses segment c-d return the crossing point, else None. Plain floats = fast."""
    rx, ry = b[0] - a[0], b[1] - a[1]
    sx, sy = d[0] - c[0], d[1] - c[1]
    den = rx * sy - ry * sx
    if abs(den) < 1e-9:
        return None
    qx, qy = c[0] - a[0], c[1] - a[1]
    t = (qx * sy - qy * sx) / den
    u = (qx * ry - qy * rx) / den
    if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
        return (a[0] + t * rx, a[1] + t * ry)
    return None


def string_points(p1, p2, amp, n=24):
    """Points along a string; amp bends it sideways like a vibrating string."""
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    length = math.hypot(dx, dy) + 1e-6
    nx, ny = -dy / length, dx / length
    pts = []
    for i in range(n + 1):
        t = i / n
        bend = amp * math.sin(math.pi * t)
        pts.append((int(p1[0] + dx * t + nx * bend), int(p1[1] + dy * t + ny * bend)))
    return np.array(pts, np.int32).reshape(-1, 1, 2)


# ===================== THE APP =====================
class AirHarp:
    def __init__(self, audio=None):
        self.audio = audio
        self.model = mp.solutions.hands.Hands(
            max_num_hands=2, model_complexity=0,
            min_detection_confidence=0.6, min_tracking_confidence=0.5)
        self.scale_i = 0
        self.notes = build_notes(SCALE_ORDER[0])
        # hand slots: each hand keeps its own slot (0 or 1)
        self.pinched = [False, False]
        self.lost = [99, 99]
        self.wrist = [None, None]
        self.pt = [None, None]            # smoothed pinch point
        self.ratio = [None, None]
        self.tips_prev = [None, None]     # last fingertip positions (for swipe detection)
        self.guard = [0.0, 0.0]           # hand may not pluck before this time
        self.draft = None                 # string being stretched right now: (p1, p2)
        self.strings = []                 # placed strings
        self.sparks = []
        self.last_note = "-"
        self.show_landmarks = True
        self.prev_time = None

    # ---------- tracking ----------
    def detect(self, frame):
        """Return hands as (21, 2) arrays of pixel positions on the FULL frame.
        MediaPipe sees a small copy, but positions are scaled back to the frame we draw on."""
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (DETECT_W, DETECT_H), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = self.model.process(rgb)
        hands = []
        if res.multi_hand_landmarks:
            for lm in res.multi_hand_landmarks:
                hands.append(np.array([(p.x * w, p.y * h) for p in lm.landmark], dtype=np.float32))
        hands.sort(key=lambda pts: pts[0][0])
        return hands

    def _assign_slots(self, hands, w):
        if len(hands) >= 2:
            return [hands[0], hands[-1]]
        slots = [None, None]
        if len(hands) == 1:
            wr = hands[0][0]
            cands = [s for s in (0, 1) if self.wrist[s] is not None and self.lost[s] <= LOST_GRACE]
            if cands:
                s = min(cands, key=lambda i: float(np.linalg.norm(self.wrist[i] - wr)))
            else:
                s = 0 if wr[0] < w / 2 else 1
            slots[s] = hands[0]
        return slots

    # ---------- main per-frame work ----------
    def update(self, frame, now=None):
        now = time.time() if now is None else now
        dt = 0.033 if self.prev_time is None else min(0.1, now - self.prev_time)
        self.prev_time = now
        h, w = frame.shape[:2]
        hands = self.detect(frame)
        slots = self._assign_slots(hands, w)

        for s in (0, 1):
            pts = slots[s]
            if pts is None:
                self.lost[s] += 1
                self.ratio[s] = None
                self.tips_prev[s] = None
                if self.lost[s] > LOST_GRACE:
                    self.pinched[s] = False
                    self.pt[s] = None
                    self.wrist[s] = None
                continue
            self.lost[s] = 0
            self.wrist[s] = pts[0].copy()
            hand_size = float(np.linalg.norm(pts[0] - pts[9])) + 1e-6      # wrist -> middle knuckle
            ratio = float(np.linalg.norm(pts[4] - pts[8])) / hand_size     # thumb tip -> index tip
            self.ratio[s] = ratio
            was = self.pinched[s]
            if was and ratio > PINCH_OFF:
                self.pinched[s] = False
            elif not was and ratio < PINCH_ON:
                self.pinched[s] = True
            if was and not self.pinched[s]:
                self.guard[s] = now + HAND_GUARD      # just let go: don't pluck by accident
            raw = (pts[4] + pts[8]) / 2
            self.pt[s] = raw if self.pt[s] is None else self.pt[s] * SMOOTH + raw * (1 - SMOOTH)

        # ---- string creation: both hands pinched -> draft follows the fingers ----
        both = (self.pinched[0] and self.pinched[1]
                and self.pt[0] is not None and self.pt[1] is not None)
        if both:
            self.draft = (self.pt[0].copy(), self.pt[1].copy())
        elif self.draft is not None:
            released = any(slots[s] is not None and not self.pinched[s] for s in (0, 1))
            p1, p2 = self.draft
            frac = float(np.linalg.norm(p2 - p1)) / w
            if released and frac >= MIN_COMMIT:        # a real release (not tracking loss) -> keep it
                self.strings.append({"p1": p1, "p2": p2, "frac": frac,
                                     "vib_t0": -10.0, "amp": 0.0, "next_ok": 0.0})
                if len(self.strings) > MAX_STRINGS:
                    self.strings.pop(0)
                for s in (0, 1):
                    self.guard[s] = max(self.guard[s], now + HAND_GUARD)
            self.draft = None

        # ---- swipe detection: fingertips crossing placed strings ----
        for s in (0, 1):
            pts = slots[s]
            if pts is None:
                continue
            tips = [(float(pts[i][0]), float(pts[i][1])) for i in PLAY_TIPS]
            prev = self.tips_prev[s]
            self.tips_prev[s] = tips
            if prev is None or self.pinched[s] or now < self.guard[s]:
                continue
            for a, b in zip(prev, tips):
                speed = math.hypot(b[0] - a[0], b[1] - a[1])
                if speed < MIN_SWIPE:
                    continue
                for st in self.strings:
                    if now < st["next_ok"]:
                        continue
                    hit = segment_cross(a, b, st["p1"], st["p2"])
                    if hit is not None:
                        self._pluck(st, hit, speed, now)

        return self._render(frame, hands, now, dt)

    def _pluck(self, st, hit, speed, now):
        midi = length_to_midi(st["frac"], self.notes)
        gain = min(1.0, 0.4 + speed / 40.0)         # faster swipe = louder
        if self.audio:
            self.audio.play(midi, gain)
        st["vib_t0"] = now
        st["amp"] = 6 + 14 * gain
        st["next_ok"] = now + STRING_COOLDOWN
        self.last_note = midi_name(midi)
        for _ in range(10):
            ang = random.uniform(0, 2 * math.pi)
            spd = random.uniform(60, 200)
            self.sparks.append([hit[0], hit[1], math.cos(ang) * spd, math.sin(ang) * spd,
                                random.uniform(0.3, 0.7), MIDI_COLORS[midi]])

    # ---------- drawing ----------
    def _render(self, frame, hands, now, dt):
        h, w = frame.shape[:2]
        frame = cv2.convertScaleAbs(frame, alpha=0.75)        # darken a bit so lines stand out
        halo = None                                           # small glow layer, made only when needed

        if self.show_landmarks:
            for pts in hands:
                p = pts.astype(np.int32)
                for a, b in HAND_CONNECTIONS:
                    cv2.line(frame, (int(p[a][0]), int(p[a][1])), (int(p[b][0]), int(p[b][1])),
                             (0, 110, 0), 1)
                for i in range(21):
                    cv2.circle(frame, (int(p[i][0]), int(p[i][1])), 2, (0, 0, 150), -1)
                for i in PLAY_TIPS:
                    cv2.circle(frame, (int(p[i][0]), int(p[i][1])), 2, (210, 210, 210), -1)

        # placed strings: thin lines, wobbling for a moment after a pluck
        for st in self.strings:
            midi = length_to_midi(st["frac"], self.notes)
            color = MIDI_COLORS[midi]
            age = now - st["vib_t0"]
            if age < 1.6:
                wobble = min(12.0, max(5.0, midi_freq(midi) / 40))     # slow-motion wobble speed
                amp = st["amp"] * math.exp(-2.8 * age) * math.sin(2 * math.pi * wobble * age)
                poly = string_points(st["p1"], st["p2"], amp)
                cv2.polylines(frame, [poly], False, color, 1, cv2.LINE_AA)
                if halo is None:
                    halo = np.zeros((h // 4, w // 4, 3), np.uint8)
                cv2.polylines(halo, [poly // 4], False, color, 1)
            else:
                cv2.line(frame, (int(st["p1"][0]), int(st["p1"][1])),
                         (int(st["p2"][0]), int(st["p2"][1])), dim(color, 0.85), 1, cv2.LINE_AA)
            top = st["p1"] if st["p1"][1] < st["p2"][1] else st["p2"]
            cv2.putText(frame, midi_name(midi), (int(top[0]) + 4, int(top[1]) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)

        # the string you are stretching right now
        if self.draft is not None:
            p1, p2 = self.draft
            frac = float(np.linalg.norm(p2 - p1)) / w
            midi = length_to_midi(frac, self.notes)
            cv2.line(frame, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])),
                     (255, 255, 255), 1, cv2.LINE_AA)
            mid = ((p1 + p2) / 2).astype(int)
            cv2.putText(frame, midi_name(midi), (int(mid[0]) - 14, int(mid[1]) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        # sparks
        live = []
        for sp in self.sparks:
            sp[4] -= dt
            if sp[4] <= 0:
                continue
            sp[0] += sp[2] * dt
            sp[1] += sp[3] * dt
            sp[2] *= 0.95
            sp[3] *= 0.95
            k = min(1.0, sp[4] / 0.4)
            cv2.circle(frame, (int(sp[0]), int(sp[1])), 1, dim(sp[5], k), -1)
            if halo is None:
                halo = np.zeros((h // 4, w // 4, 3), np.uint8)
            cv2.circle(halo, (int(sp[0] / 4), int(sp[1] / 4)), 1, dim(sp[5], k), -1)
            live.append(sp)
        self.sparks = live

        if halo is not None:      # soft glow, computed small = cheap
            halo = cv2.GaussianBlur(halo, (0, 0), 1.6)
            big = cv2.resize(halo, (w, h), interpolation=cv2.INTER_LINEAR)
            frame = cv2.add(frame, cv2.convertScaleAbs(big, alpha=2.0))

        # ---- HUD (small and quiet) ----
        cv2.putText(frame, f"Scale: {SCALE_ORDER[self.scale_i]}   Strings: {len(self.strings)}   Last: {self.last_note}",
                    (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
        r = ["-" if x is None else f"{x:.2f}" for x in self.ratio]
        cv2.putText(frame, f"pinch ratio L:{r[0]} R:{r[1]} (pinched below {PINCH_ON})",
                    (10, h - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1, cv2.LINE_AA)
        cv2.putText(frame, "pinch both hands = new string | swipe fingers across = play | c clear  u undo  s scale  l dots  q quit",
                    (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1, cv2.LINE_AA)
        return frame

    # ---------- keys ----------
    def next_scale(self):
        self.scale_i = (self.scale_i + 1) % len(SCALE_ORDER)
        self.notes = build_notes(SCALE_ORDER[self.scale_i])

    def undo(self):
        if self.strings:
            self.strings.pop()

    def clear(self):
        self.strings.clear()


# ===================== CAMERA (own thread, so waiting for the webcam never slows the app) =====================
class Camera:
    def __init__(self):
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(0)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError("Could not open the webcam. Close other apps that use it and try again.")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap = cap
        self.frame, self.count = None, 0
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while self.running:
            ok, f = self.cap.read()
            if ok:
                f = cv2.flip(f, 1)          # mirror ONCE, before tracking
                with self.lock:
                    self.frame, self.count = f, self.count + 1

    def read(self):
        with self.lock:
            return self.frame, self.count

    def close(self):
        self.running = False
        time.sleep(0.1)
        self.cap.release()


# ===================== MAIN LOOP =====================
def main():
    try:
        cam = Camera()
    except RuntimeError as e:
        print(e)
        return
    audio = Audio()
    app = AirHarp(audio)
    fps, prev, last_count = 0.0, time.time(), -1
    print("Ready. Press q in the window to quit.")
    try:
        while True:
            frame, count = cam.read()
            if frame is not None and count != last_count:
                last_count = count
                out = app.update(frame)
                now = time.time()
                fps = 0.9 * fps + 0.1 / max(now - prev, 1e-6)
                prev = now
                cv2.putText(out, f"FPS: {fps:.0f}", (10, 22), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow("Air Harp", out)
            else:
                time.sleep(0.002)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("l"):
                app.show_landmarks = not app.show_landmarks
            elif key == ord("c"):
                app.clear()
            elif key == ord("u"):
                app.undo()
            elif key == ord("s"):
                app.next_scale()
    finally:
        cam.close()
        cv2.destroyAllWindows()
        audio.close()


if __name__ == "__main__":
    main()
