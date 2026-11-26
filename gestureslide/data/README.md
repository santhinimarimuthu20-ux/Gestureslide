# Dataset

## Source
The dataset was **collected by the project team** with the laptop webcam. No external dataset was used.
(The public HaGRID dataset, https://github.com/hukenovs/hagrid, is listed as future work.)

## Files
| File | Content |
|---|---|
| `gestures.csv` | 2,956 labelled samples (one row per webcam frame) |
| `other_place.csv` (optional) | samples recorded in another room, only for testing accuracy in a new place |

## Format
`label, f0, f1, ... f41`

* `label` is one of `next`, `previous`, `start`, `neutral`
* `f0 ... f41` are the x and y values of the 21 MediaPipe hand landmarks, shifted so that the wrist is the origin and divided by the largest absolute value. They do not depend on hand position or size.

| Class | Gesture | Samples |
|---|---|---|
| start | open palm | 772 |
| neutral | closed fist | 740 |
| previous | two fingers raised | 723 |
| next | one finger raised | 721 |

## How to obtain / recreate it
1. Install the requirements (`pip install -r requirements.txt pyautogui`).
2. Run `python src/collect_data.py` from the repository root.
3. Show a gesture and press `1` (next), `2` (previous), `3` (start) or `4` (neutral); press `0` to pause and `q` to quit.
4. Move the hand closer, farther and at different angles while recording. About 700 samples per class were used.

New samples are appended to `data/gestures.csv`.
