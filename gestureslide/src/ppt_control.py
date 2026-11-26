"""Desktop application: control a PowerPoint / WPS presentation with gestures.

Run from the repository root:  python src/ppt_control.py
(needs `pip install pyautogui`; click the presentation window so that it is active; q = quit)
"""
import threading
import time

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pyautogui

pyautogui.FAILSAFE = True   # move the mouse to the top-left corner to stop
pyautogui.PAUSE = 0

model = joblib.load("models/gesture_model_aug.pkl")
MIN_CONF = 0.55
HOLD = 0.25
COOLDOWN = 0.6
REARM = 0.3
ACTIONS = {"next": "right", "previous": "left", "start": "f5"}

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def enhance(img):
    """Brighten dark frames (CLAHE + gamma) so that the hand is easier to find."""
    mean = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
    if mean >= 100:
        return img, mean
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = clahe.apply(l)
    gamma = max(0.4, mean / 100)
    table = ((np.arange(256) / 255.0) ** gamma * 255).astype("uint8")
    l = cv2.LUT(l, table)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR), mean


def features(hand):
    pts = np.array([[p.x, p.y] for p in hand.landmark])
    pts = pts - pts[0]
    m = np.abs(pts).max()
    if m == 0:
        return None
    return (pts / m).flatten()


class Camera:
    """Keeps only the newest frame so that delay does not build up."""

    def __init__(self):
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.frame, self.fid, self.running = None, 0, True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            ok, f = self.cap.read()
            if ok:
                self.frame, self.fid = f, self.fid + 1

    def read(self):
        return self.frame, self.fid

    def stop(self):
        self.running = False
        time.sleep(0.1)
        self.cap.release()


mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
cam = Camera()

cand, cand_since = None, 0.0
last_fired, away_since = None, None
last_time, last_action = 0.0, "none"
fps, prev_t, last_id = 0.0, time.time(), -1

try:
    with mp_hands.Hands(max_num_hands=1, model_complexity=0,
                        min_detection_confidence=0.4,
                        min_tracking_confidence=0.4) as hands:
        while True:
            frame, fid = cam.read()
            if frame is None or fid == last_id:
                time.sleep(0.002)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue
            last_id = fid
            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_t, 1e-3))
            prev_t = now

            frame = cv2.flip(frame, 1)
            small = cv2.resize(frame, (320, 240))
            small, bright = enhance(small)
            res = hands.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))

            raw, conf, seen = "no hand", 0.0, False
            if res.multi_hand_landmarks:
                seen = True
                hand = res.multi_hand_landmarks[0]
                mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                feat = features(hand)
                if feat is not None:
                    probs = model.predict_proba([feat])[0]
                    i = int(np.argmax(probs))
                    conf = float(probs[i])
                    raw = model.classes_[i] if conf >= MIN_CONF else "uncertain"

            if raw != cand:
                cand, cand_since = raw, now
            stable = cand if (now - cand_since) >= HOLD else None

            if stable in ACTIONS and stable != last_fired and now - last_time > COOLDOWN:
                pyautogui.press(ACTIONS[stable])
                last_fired, last_action, last_time = stable, stable, now
                away_since = None
            elif raw != last_fired and raw != "uncertain":
                if away_since is None:
                    away_since = now
                elif now - away_since > REARM:
                    last_fired = None
            else:
                away_since = None

            cv2.putText(frame, f"Gesture: {raw} ({conf:.2f})", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Last action: {last_action}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, f"Hand: {'YES' if seen else 'NO'}  Light: {bright:.0f}  FPS: {fps:.0f}",
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
            cv2.imshow("PPT Control", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
except (KeyboardInterrupt, pyautogui.FailSafeException):
    pass
finally:
    cam.stop()
    cv2.destroyAllWindows()
