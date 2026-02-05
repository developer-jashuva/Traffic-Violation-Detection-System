from ultralytics import YOLO
import cv2

# Load helmet detection model from Ultralytics Hub
helmet_model = YOLO("yolov11-helmet.pt")

# Open video
cap = cv2.VideoCapture("traffic.mp4")

while cap.isOpened():
    ret, frame = cap.read()

    if not ret:
        break

    # Run helmet detection
    results = helmet_model(frame)

    # Draw detection boxes
    annotated_frame = results[0].plot()

    cv2.imshow("Helmet Detection", annotated_frame)

    # Press ESC to exit
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
