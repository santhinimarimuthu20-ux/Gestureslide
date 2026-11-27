# GestureSlide: Machine Learning based gesture controlled presentation

**Course mini project - U24AD303 Machine Learning Algorithms**
Periyar Maniammai Institute of Science & Technology (PMIST)

> All project files are in the [`gestureslide/`](gestureslide) folder.

**Team:** Santhini M, Kamali G, Preethika R, Bavana G

| | |
|---|---|
| **Live application** | https://gestureslide-santhini.streamlit.app |
| **GitHub repository** | https://github.com/santhinimarimuthu20-ux/Gestureslide |

## Problem statement
Presentations are normally controlled with a keyboard, a mouse or a hand-held clicker. This ties the presenter to the computer or needs extra hardware. Simple rule-based gesture detectors depend on hand-tuned thresholds and fail when the hand is tilted, closer or farther away, or when the light changes.

**GestureSlide** recognises four hand gestures from an ordinary webcam with a Machine Learning classifier trained on our own dataset, and uses them to move slides.

| Gesture | Action |
|---|---|
| One finger raised | Next slide |
| Two fingers raised | Previous slide |
| Open palm | Start (first slide) |
| Closed fist | Neutral (no action) |

## How it works
`Webcam -> MediaPipe Hands (pretrained, 21 landmarks) -> 42 normalised features -> MLP classifier (trained by us) -> decision logic -> slide action`

* **Pretrained component:** MediaPipe Hands (only finds the hand landmarks).
* **Trained by the team:** Random Forest, KNN and MLP classifiers on our own dataset; the MLP is used.
* **Decision logic:** a gesture must be confident (>= 0.55), held for 0.25 s, and a cooldown (0.6 s) and re-arm rule prevent repeated actions.

## Repository structure
```
app.py                    Streamlit web app (deployed version)
gesture_utils.py          features, augmentation, model loading, trigger logic
requirements.txt          Python libraries (web app + notebook)
packages.txt              system packages for Streamlit Community Cloud
notebooks/GestureSlide_Training.ipynb   training and evaluation notebook
src/collect_data.py       record the dataset with the webcam
src/train_model.py        compare Random Forest, KNN, MLP
src/train_model_aug.py    augmentation + final MLP
src/evaluate.py           5-fold cross-validation, prediction time
src/ppt_control.py        desktop program that controls PowerPoint / WPS
data/                     dataset (gestures.csv) and dataset instructions
models/                   trained model (gesture_model_aug.pkl)
assets/                   demo slides and gesture picture for the web app
docs/screenshots/         screenshots of the project
```

## Dataset
Collected by the team with the webcam: **2,956 samples**, 4 classes, 42 features per sample.
Source and instructions to obtain it: see [`data/README.md`](gestureslide/data/README.md).

## Run locally
```bash
git clone https://github.com/santhinimarimuthu20-ux/Gestureslide.git
cd Gestureslide/gestureslide
python -m venv venv
venv\Scripts\activate            # Windows   (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
```
Use **Python 3.11** (64-bit). On Windows install the Microsoft Visual C++ Redistributable if MediaPipe reports a DLL error.

**Web app**
```bash
streamlit run app.py
```

**Train again (needs data/gestures.csv)**
```bash
python src/train_model.py
python src/train_model_aug.py
python src/evaluate.py
```
or open `notebooks/GestureSlide_Training.ipynb` (`pip install notebook`, then `jupyter notebook`).

**Desktop program that controls a real presentation**
```bash
pip install pyautogui
python src/ppt_control.py
```

## Model training and evaluation results
| Model | Test accuracy | 5-fold CV mean (std) |
|---|---|---|
| Random Forest | 98.82% | 99.15% (0.0037) |
| KNN | 99.32% | 99.22% (0.0039) |
| **MLP** | **99.49%** | **99.46% (0.0013)** |

* Test set: 592 samples (20%, stratified). The MLP misclassified 3 of 592.
* Prediction time: 0.23 ms per frame; about 25 FPS in the desktop application on the development laptop.

**Data augmentation** (rotation +-25 deg, scaling 0.85-1.15, noise 0.02; training set 2,364 -> 11,820):

| MLP | Normal test set | Hard (perturbed) test set |
|---|---|---|
| Without augmentation | 99.49% | 92.91% |
| With augmentation | 99.49% | 99.66% |

The hard test set is the test data changed by the same rotation, scaling and noise. It simulates tilted and noisy hands; it is **not** a recording in another room.

**Limitations:** the dataset is mainly from one user and one environment; only static gestures and one hand are supported; accuracy in new rooms has not been measured yet; MediaPipe is a pretrained component.

## Screenshots
| | |
|---|---|
| ![Hand landmarks](gestureslide/docs/screenshots/01_hand_landmarks.jpg) | ![Training output](gestureslide/docs/screenshots/02_training_output.jpg) |
| MediaPipe landmarks on the live webcam | Dataset counts and model accuracy |
| ![Confusion matrix](gestureslide/docs/screenshots/03_confusion_matrix.jpg) | ![Live demo](gestureslide/docs/screenshots/04_live_demo.jpg) |
| Confusion matrix of the MLP | Controlling a presentation with a gesture |

**Deployed web application**

![Web app](gestureslide/docs/screenshots/05_web_app.png)

## Deployment (Streamlit Community Cloud)
1. Push the repository to GitHub (make sure `data/gestures.csv` and `models/gesture_model_aug.pkl` are included). Put `packages.txt` in the repository root.
2. Open https://share.streamlit.io, sign in with GitHub and choose **Create app**.
3. Select the repository `santhinimarimuthu20-ux/Gestureslide`, branch `main` and main file `gestureslide/app.py`.
4. In **Advanced settings** choose **Python 3.11**.
5. Click **Deploy**, wait for the build, and test **Photo mode**.
6. Copy the app URL into the table at the top of this README.

Deployed application: https://gestureslide-santhini.streamlit.app

The app can also be deployed on Hugging Face Spaces (Streamlit SDK) with the same files.

**Using the web app:** *Photo mode* works on every network (show a gesture, press the camera button). *Live mode* uses WebRTC and may not work on networks that block it. The *Previous / Next / Restart* buttons can always be used.

## References
1. F. Zhang et al., "MediaPipe Hands: On-device Real-time Hand Tracking," arXiv:2006.10214, 2020.
2. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," JMLR 12, 2011.
3. A. Kapitanov et al., "HaGRID - HAnd Gesture Recognition Image Dataset," arXiv:2206.08219.
