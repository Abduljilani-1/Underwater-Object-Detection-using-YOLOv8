import streamlit as st
import pandas as pd
import hashlib
from pathlib import Path
from PIL import Image
import tempfile
import cv2
from ultralytics import YOLO

USER_FILE = Path("users.xlsx")

# --- PASSWORD HASH FUNCTION ---
def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

# --- LOAD USERS ---
def load_users():
    if USER_FILE.exists():
        return pd.read_excel(USER_FILE)
    else:
        return pd.DataFrame(columns=["email", "password"])

# --- SAVE USERS ---
def save_users(df):
    df.to_excel(USER_FILE, index=False)

# --- SIGNUP ---
def signup(email, password):
    users = load_users()
    if email in users["email"].values:
        return False, "Email already registered!"
    new_user = pd.DataFrame({"email": [email], "password": [hash_password(password)]})
    users = pd.concat([users, new_user], ignore_index=True)
    save_users(users)
    return True, "Sign-up successful! Please log in."

# --- LOGIN ---
def login(email, password):
    users = load_users()
    hashed = hash_password(password)
    match = users[(users["email"] == email) & (users["password"] == hashed)]
    return not match.empty


# ======================
# PAGE CONFIG
# ======================
st.set_page_config(
    page_title="Underwater Object Detection",
    page_icon="🐟",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ======================
# SESSION INITIALIZATION
# ======================
if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False

# ======================
# AUTHENTICATION UI
# ======================
st.sidebar.title("🔑 User Authentication")
mode = st.sidebar.radio("Choose mode:", ["Login", "Sign Up"])

if mode == "Sign Up":
    email = st.sidebar.text_input("Email")
    password = st.sidebar.text_input("Password", type="password")
    if st.sidebar.button("Sign Up"):
        success, msg = signup(email, password)
        if success:
            st.sidebar.success(msg)
        else:
            st.sidebar.error(msg)

elif mode == "Login":
    email = st.sidebar.text_input("Email")
    password = st.sidebar.text_input("Password", type="password")
    if st.sidebar.button("Login"):
        if login(email, password):
            st.session_state["logged_in"] = True
            st.session_state["email"] = email
            st.sidebar.success("Login successful ✅")
        else:
            st.session_state["logged_in"] = False
            st.sidebar.error("Invalid email or password")

# ======================
# MAIN APP (Only if logged in)
# ======================
if st.session_state["logged_in"]:
    st.sidebar.write(f"👋 Welcome, {st.session_state['email']}!")

    st.title("🐟 Underwater Object Detection")
    st.markdown("Upload an image or video of underwater scenes and the model will detect fish or objects.")

    # ---- SELECT INPUT TYPE ---- #
    input_type = st.radio("Select input type:", ["Image", "Video"])

    # ---- LOAD DETECTION MODEL ---- #
    @st.cache_resource
    def load_detection_model():
        return YOLO("weights/best.pt")  # Use your trained model

    model = load_detection_model()
    st.sidebar.success("✅ Detection model loaded!")
    st.sidebar.subheader("Model Classes")
    st.sidebar.json(model.names)

    # ---- IMAGE DETECTION ---- #
    if input_type == "Image":
        uploaded_image = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
        if uploaded_image:
            img = Image.open(uploaded_image).convert("RGB")
            st.image(img, caption="Uploaded Image", use_container_width=True)

            if st.button("🔍 Detect in Image"):
                with st.spinner("Detecting..."):
                    results = model.predict(img, conf=0.3)
                    result = results[0]
                    st.image(result.plot(), caption="Detected Image", use_container_width=True)

                    if result.boxes is not None:
                        st.subheader("📊 Objects detected")
                        for box in result.boxes:
                            cls_id = int(box.cls[0])
                            cls_name = model.names[cls_id]
                            conf = float(box.conf[0])
                            st.write(f"- **{cls_name}** — {conf:.2%}")
                    else:
                        st.warning("No objects detected in the image.")

    # ---- VIDEO DETECTION ---- #
    elif input_type == "Video":
        uploaded_video = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])
        if uploaded_video:
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(uploaded_video.read())
            video_path = tfile.name
            st.video(video_path)

            if st.button("🎥 Detect in Video"):
                with st.spinner("Processing video..."):
                    cap = cv2.VideoCapture(video_path)
                    frames = []
                    class_counts = {}

                    while cap.isOpened():
                        ret, frame = cap.read()
                        if not ret:
                            break

                        results = model(frame, conf=0.3)
                        annotated = results[0].plot()

                        # Count detected objects
                        for box in results[0].boxes:
                            cls_id = int(box.cls[0])
                            cls_name = model.names[cls_id]
                            class_counts[cls_name] = class_counts.get(cls_name, 0) + 1

                        annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                        frames.append(annotated)

                    cap.release()

                    if frames:
                        out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
                        height, width, _ = frames[0].shape
                        out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), 10, (width, height))
                        for f in frames:
                            out.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
                        out.release()

                        st.success("✅ Detection complete. See video below 👇")
                        st.video(out_path)

                        if class_counts:
                            st.subheader("📊 Objects detected in video")
                            for cls_name, count in class_counts.items():
                                st.write(f"- **{cls_name}**: {count} detections")
                        else:
                            st.warning("No objects detected in the video.")
                    else:
                        st.warning("No frames processed.")

else:
    st.warning("Please log in to access the app.")
