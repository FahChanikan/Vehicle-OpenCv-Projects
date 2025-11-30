import cv2

cap = cv2.VideoCapture("Traffic on Highway in City.mp4")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Video ended or cannot read.")
        break

    cv2.imshow("Video Test", frame)

    # กด q หรือ ESC เพื่อปิด
    key = cv2.waitKey(20)
    if key == ord('q') or key == 27:
        break

cap.release()
cv2.destroyAllWindows()
