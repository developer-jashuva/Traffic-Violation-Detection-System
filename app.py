import streamlit as st
from ultralytics import YOLO
import cv2
import tempfile
import time
import os

st.title("🚦 Traffic Signal Violation Detection System")

model = YOLO("yolov8n.pt")

uploaded_file = st.file_uploader("Upload Traffic Video", type=["mp4","avi","mov"])

if uploaded_file is not None:

    if not os.path.exists("violations"):
        os.makedirs("violations")

    violation_count = 0

    temp_file = tempfile.NamedTemporaryFile(delete=False)
    temp_file.write(uploaded_file.read())

    cap = cv2.VideoCapture(temp_file.name)

    stframe = st.empty()
    counter_display = st.empty()

    stop_line_y = 300

    cycle_time = 20
    red_time = 10

    start_time = time.time()
    saved_ids = set()

    while cap.isOpened():
        ret, frame = cap.read()

        if not ret:
            break

        elapsed = int(time.time() - start_time) % cycle_time

        if elapsed < red_time:
            signal = "RED"
            signal_color = (0, 0, 255)
        else:
            signal = "GREEN"
            signal_color = (0, 255, 0)

        cv2.putText(frame, f"Signal: {signal}", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, signal_color, 3)

        cv2.line(frame, (0, stop_line_y), (frame.shape[1], stop_line_y), (0, 0, 255), 3)

        results = model(frame)
        boxes = results[0].boxes

        if boxes is not None:
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                vehicle_bottom = y2

                if signal == "RED" and vehicle_bottom > stop_line_y:
                    color = (0, 0, 255)

                    if i not in saved_ids:
                        violation_count += 1
                        saved_ids.add(i)

                        filename = f"violations/violation_{violation_count}.jpg"
                        cv2.imwrite(filename, frame)

                else:
                    color = (0, 255, 0)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        counter_display.write(f"### 🚨 Violations Detected: {violation_count}")

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        stframe.image(frame)

    cap.release()

    # ---- VIOLATION REPORT PANEL ----
    st.subheader("📂 Violation Report")

    files = os.listdir("violations")

    if files:
        for file in files:
            st.image(os.path.join("violations", file), caption=file)
    else:
        st.write("No violations recorded yet.")
