"""GestureSlide - web demo (Streamlit).

Show a hand gesture to the browser camera and the demo slide deck moves.
MediaPipe Hands (pretrained) finds the hand landmarks; the MLP classifier
trained by the team decides which gesture it is.
"""
import base64
import collections
import hashlib
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from gesture_utils import ACTION_TEXT, GestureTrigger, HandPredictor, load_model

ROOT = Path(__file__).parent
SLIDES = sorted((ROOT / "assets" / "slides").glob("slide_*.png"))
N_SLIDES = len(SLIDES)

st.set_page_config(page_title="GestureSlide", page_icon=":raised_hand:", layout="wide")

# ----------------------------------------------------------- optional WebRTC
try:
    import av
    from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, WebRtcMode, webrtc_streamer

    WEBRTC_OK = True
except Exception:                                   # app still works in photo mode
    WEBRTC_OK = False


# ------------------------------------------------------ images (data URIs)
# Images are embedded as base64 so that they never depend on Streamlit's
# temporary media files (these can show as broken images after a rerun).
def data_uri(data, mime="image/png"):
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


@st.cache_data(show_spinner=False)
def file_uri(path):
    return data_uri(Path(path).read_bytes())


# ------------------------------------------------------------------- caching
@st.cache_resource(show_spinner="Loading the gesture model...")
def get_model():
    return load_model(ROOT / "models" / "gesture_model_aug.pkl", ROOT / "data" / "gestures.csv")


@st.cache_resource(show_spinner="Starting MediaPipe...")
def get_photo_predictor():
    model, _ = get_model()
    return HandPredictor(model, static_image_mode=True, complexity=1)


# --------------------------------------------------------------- slide state
st.session_state.setdefault("slide", 0)
st.session_state.setdefault("last_action", "none")
st.session_state.setdefault("last_sig", None)


def apply_action(action):
    i = st.session_state.slide
    if action == "next":
        i = min(N_SLIDES - 1, i + 1)
    elif action == "previous":
        i = max(0, i - 1)
    elif action == "start":
        i = 0
    st.session_state.slide = i
    st.session_state.last_action = ACTION_TEXT.get(action, action)


def go(delta):
    st.session_state.slide = int(min(N_SLIDES - 1, max(0, st.session_state.slide + delta)))
    st.session_state.last_action = "Manual button"


def restart():
    st.session_state.slide = 0
    st.session_state.last_action = "Manual button"


# ------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("GestureSlide")
    st.write("Machine Learning based gesture control for presentations.")
    gestures_img = ROOT / "assets" / "gestures.png"
    if gestures_img.exists():
        st.markdown(f'<img src="{file_uri(str(gestures_img))}" style="width:100%">', unsafe_allow_html=True)
        st.caption("Gestures (schematic)")
    min_conf = st.slider("Minimum confidence", 0.30, 0.95, 0.55, 0.05)
    mirror_test = st.checkbox("Photo mode: test mirrored image too", value=True,
                              help="Picks the more confident of the normal and mirrored image.")
    st.caption("Pretrained: MediaPipe Hands. Trained by the team: MLP gesture classifier.")

# ------------------------------------------------------------------- header
st.title("GestureSlide: control slides with your hand")
st.caption("Course mini project U24AD303 - Machine Learning Algorithms")

if N_SLIDES == 0:
    st.error("No slides found in assets/slides.")
    st.stop()
try:
    model, model_source = get_model()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()
st.sidebar.success(model_source)

left, right = st.columns(2)

# ---------------------------------------------------------- right: the slides
with right:
    st.subheader("Presentation")
    slide_ph = st.empty()
    b1, b2, b3 = st.columns(3)
    b1.button("Previous", on_click=go, args=(-1,))
    b2.button("Next", on_click=go, args=(1,))
    b3.button("Restart", on_click=restart)
    info_ph = st.empty()


def render_right():
    i = st.session_state.slide
    slide_ph.markdown(
        f'<img src="{file_uri(str(SLIDES[i]))}" style="width:100%;border-radius:8px">'
        f'<p style="text-align:center;color:gray;font-size:0.85rem;margin-top:4px">'
        f'Slide {i + 1} of {N_SLIDES}</p>',
        unsafe_allow_html=True)
    info_ph.caption(f"Last action: {st.session_state.last_action}")


# ----------------------------------------------------------- left: the camera
with left:
    st.subheader("Show a gesture")
    tab_photo, tab_live = st.tabs(["Photo mode (works everywhere)", "Live mode (WebRTC)"])

    with tab_photo:
        st.caption("Show a gesture and press the camera button. Each new photo moves the slide once.")
        shot = st.camera_input("Camera", label_visibility="collapsed")
        if shot is not None:
            data = shot.getvalue()
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                st.error("Could not read the photo.")
            else:
                try:
                    label, conf, annotated = get_photo_predictor().predict(frame, both=mirror_test)
                except Exception as e:                       # show the reason instead of a blank page
                    st.error(f"Prediction error: {e}")
                    label, conf, annotated = "no hand", 0.0, None
                if annotated is not None:
                    ok_enc, buf = cv2.imencode(".jpg", annotated)
                    if ok_enc:
                        st.markdown(
                            f'<img src="{data_uri(buf.tobytes(), "image/jpeg")}" style="width:100%;border-radius:8px">',
                            unsafe_allow_html=True)
                st.caption(f"Prediction: {label} (confidence {conf:.2f})")
                sig = hashlib.md5(data).hexdigest()
                if sig != st.session_state.last_sig:          # act once per new photo
                    st.session_state.last_sig = sig
                    if label in ACTION_TEXT and conf >= min_conf:
                        apply_action(label)
                        st.success(f"Action: {ACTION_TEXT[label]}")
                    else:
                        st.info("No slide action (neutral, uncertain or no hand).")

    ctx = None
    with tab_live:
        if not WEBRTC_OK:
            st.warning("streamlit-webrtc is not installed. Use Photo mode.")
        else:
            st.caption("Live video. Hold a gesture for a moment; show a fist or lower the hand "
                       "before repeating the same action. May not work on networks that block WebRTC.")

            class LiveProcessor(VideoProcessorBase):
                def __init__(self):
                    self.predictor = HandPredictor(model, static_image_mode=False, complexity=0)
                    self.trigger = GestureTrigger(min_conf=0.55)
                    self.events = collections.deque()
                    self.status = ("no hand", 0.0)

                def recv(self, frame):
                    img = frame.to_ndarray(format="bgr24")
                    label, conf, annotated = self.predictor.predict(img, both=False)
                    raw, action = self.trigger.update(label, conf)
                    if action:
                        self.events.append(action)
                    self.status = (raw, conf)
                    cv2.putText(annotated, f"{raw} ({conf:.2f})", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    return av.VideoFrame.from_ndarray(annotated, format="bgr24")

            ctx = webrtc_streamer(
                key="gestureslide-live",
                mode=WebRtcMode.SENDRECV,
                rtc_configuration=RTCConfiguration(
                    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}),
                video_processor_factory=LiveProcessor,
                media_stream_constraints={"video": True, "audio": False},
                async_processing=True,
            )
            live_status = st.empty()

render_right()

# ------------------------------------------------- live loop (WebRTC events)
if ctx is not None and ctx.state.playing:
    while ctx.state.playing:
        vp = ctx.video_processor
        if vp is not None:
            vp.trigger.min_conf = min_conf
            changed = False
            while vp.events:
                apply_action(vp.events.popleft())
                changed = True
            label, conf = vp.status
            live_status.info(f"Gesture: {label} ({conf:.2f})")
            if changed:
                render_right()
        time.sleep(0.1)
