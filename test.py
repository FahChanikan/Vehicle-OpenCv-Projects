import cv2

cap = cv2.VideoCapture("Traffic on Highway in City.mp4")   # ← เปลี่ยนจาก 0 เป็นชื่อไฟล์

while True:
    ret, frame = cap.read()
    if not ret:
        print("Video ended.")
        break

    cv2.imshow("video test", frame)

    key = cv2.waitKey(20)  # เปลี่ยนให้ช้าลงนิดนึง
    if key == 27 or key == ord('q'):  # ESC or Q
        break

cap.release()
cv2.destroyAllWindows()
