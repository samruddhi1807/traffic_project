import cv2
from ultralytics import YOLO

# Model load karo
model = YOLO("yolov8n.pt")

# Video file open karo
cap = cv2.VideoCapture("vedios/traffic.mp4")

while True:
    ret, frame = cap.read()

    if not ret:
        # Agar video khatam ho gaya to phir se start karo
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        continue

    # Detection
    results = model(frame)
    annotated_frame = results[0].plot()

    # Show video
    cv2.imshow("Traffic Detection", annotated_frame)

    # 25ms delay (40 FPS approx), q dabane par band hoga
    if cv2.waitKey(25) & 0xFF == ord("q"):
        print("Q dabaya, video band kar diya.")
        break

cap.release()
cv2.destroyAllWindows()