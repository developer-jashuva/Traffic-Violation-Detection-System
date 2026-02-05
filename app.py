from cProfile import label
import streamlit as st
from ultralytics import YOLO
import cv2
import tempfile
import time
import os


def check_helmet(head_region):
    # Convert to grayscale
    gray = cv2.cvtColor(head_region, cv2.COLOR_BGR2GRAY)

    # Calculate brightness variance
    variance = gray.var()

    # If variance low → likely helmet surface
    if variance < 500:
        return True   # Helmet detected
    else:
        return False  # No helmet


st.title("🚦 Traffic Signal Violation Detection System")

model = YOLO("yolov8n.pt")
helmet_model = YOLO("helmet.pt")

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
        helmet_results = helmet_model(frame)

        for hbox in helmet_results[0].boxes:
            hx1, hy1, hx2, hy2 = map(int, hbox.xyxy[0])
            cls = int(hbox.cls[0])
            label = helmet_model.names[cls]

            if label == "no-helmet":
                cv2.rectangle(frame, (hx1, hy1), (hx2, hy2), (0, 0, 255), 2)
                cv2.putText(frame, "NO HELMET", (hx1, hy1-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

                helmet_violation_count += 1

            elif label == "helmet":
                cv2.rectangle(frame, (hx1, hy1), (hx2, hy2), (0,255,0), 2)
                cv2.putText(frame, "HELMET", (hx1, hy1-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)


        
            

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
    # ---- Helmet Violation Detection ----
    helmet_violation_count = 0
    # ---- Helmet Violation Detection ----
    # for mx1, my1, mx2, my2 in motorcycles:
    #     for px1, py1, px2, py2 in persons:

        # Check overlap (rider detection)
            # if px2 > mx1 and px1 < mx2 and py2 > my1 and py1 < my2:

            #     cv2.putText(frame, "RIDER", (px1, py1 - 10),
            #                 cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

            # ---- Extract Head Region ----
                # head_y2 = py1 + int((py2 - py1) * 0.25)

                # head_region = frame[py1:head_y2, px1:px2]

                # if head_region.size > 0:

                #     helmet_present = check_helmet(head_region)

                #     if not helmet_present and signal == "RED":
                #         helmet_violation_count += 1

                    #     cv2.putText(frame, "NO HELMET",
                    #             (px1, py1 - 30),
                    #             cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    #             (0, 0, 255), 2)

                    # else:
                    #     cv2.putText(frame, "HELMET",
                    #             (px1, py1 - 30),
                    #             cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    #             (0, 255, 0), 2)

    st.write(f"🪖 Helmet Violations: {helmet_violation_count}")
    # ---- VIOLATION REPORT PANEL ----
    st.subheader("📂 Violation Report")

files = sorted(os.listdir("violations"), reverse=True)



if files:
    cols = st.columns(3)   # 3 images per row

    for index, file in enumerate(files):
        cols[index % 3].image(
            os.path.join("violations", file),
            caption=file
        )
else:
    st.write("No violations recorded yet.")
