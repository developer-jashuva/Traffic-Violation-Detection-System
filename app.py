import streamlit as st
from ultralytics import YOLO
import cv2
import tempfile

st.title("🚦 Traffic Violation Detection System")

# Load model
model = YOLO("yolov8n.pt")

uploaded_file = st.file_uploader("Upload Traffic Video", type=["mp4","avi","mov"])

if uploaded_file is not None:

    temp_file = tempfile.NamedTemporaryFile(delete=False)
    temp_file.write(uploaded_file.read())

    cap = cv2.VideoCapture(temp_file.name)

    stframe = st.empty()

    # ---- STOP LINE POSITION ----
    stop_line_y = 300   # You can adjust later

    while cap.isOpened():
        ret, frame = cap.read()

        if not ret:
            break

        # Draw stop line
        cv2.line(frame, (0, stop_line_y), (frame.shape[1], stop_line_y), (0, 0, 255), 3)

        # Run YOLO detection
        results = model(frame)

        boxes = results[0].boxes

        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Get vehicle bottom position
                vehicle_bottom = y2

                # Check crossing
                if vehicle_bottom > stop_line_y:
                    color = (0, 0, 255)   # RED → crossed line
                else:
                    color = (0, 255, 0)   # GREEN → safe

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        stframe.image(frame)

    cap.release()
