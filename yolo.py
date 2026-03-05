from ultralytics import YOLO
import cv2

# โหลดโมเดลสำเร็จรูป
model = YOLO("yolov8n.pt")

# เปิดกล้อง
cap = cv2.VideoCapture(3)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ให้ AI วิเคราะห์ภาพ
    results = model(frame)

    # วาดกรอบบนภาพ
    annotated_frame = results[0].plot()

    # แสดงผล
    cv2.imshow("YOLO Detection", annotated_frame)

    # กด q เพื่อออก
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()