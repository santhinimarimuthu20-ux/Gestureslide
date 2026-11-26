"""Record labelled hand-landmark samples from the webcam.

Run from the repository root:  python src/collect_data.py
Keys: 1 = next, 2 = previous, 3 = start, 4 = neutral, 0 = pause, q = quit.
New samples are appended to data/gestures.csv.
"""
import csv
import os

import cv2
import mediapipe as mp
import numpy as np

LABELS = {"1": "next", "2": "previous", "3": "start", "4": "neutral"}
FILE = "data/gestures.csv"
os.makedirs("data", exist_ok=True)

if not os.path.exists(FILE):
    with open(FILE, "w", newline="") as f:
        csv.writer(f).writerow(["label"] + [f"f{i}" for i in range(42)])

counts = {name: 0 for name in LABELS.values()}
with open(FILE) as f:
    for row in list(csv.reader(f))[1:]:
        if row and row[0] in counts:
            counts[row[0]] += 1


def features(hand):
    pts = np.array([[p.x, p.y] for p in hand.landmark])
    pts = pts - pts[0]          # wrist at the centre
    m = np.abs(pts).max()
    if m == 0:
        return None
    return (pts / m).flatten()  # same result for any size / distance


mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)
current = None
out = open(FILE, "a", newline="")
writer = csv.writer(out)

with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7) as hands:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        if res.multi_hand_landmarks:
            hand = res.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
            if current:
                feat = features(hand)
                if feat is not None:
                    writer.writerow([current] + list(feat))
                    counts[current] += 1

        status = f"Recording: {current}" if current else "Paused (press 1-4)"
        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        y = 65
        for name, c in counts.items():
            cv2.putText(frame, f"{name}: {c}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            y += 28
        cv2.imshow("Collect Data", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("0"):
            current = None
        elif chr(key) in LABELS:
            current = LABELS[chr(key)]

out.close()
cap.release()
cv2.destroyAllWindows()
