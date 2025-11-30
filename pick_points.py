import cv2

VIDEO_SOURCE = "NUAA road 1080p.mp4"

def mouse_event(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        print(f"({x}, {y})")

def main():
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    ok, frame = cap.read()
    if not ok:
        print("อ่านเฟรมไม่ได้")
        return

    print("frame.shape =", frame.shape)  # ดูว่ารูปเท่าไหร่ (h, w, c)

    cv2.namedWindow("frame")
    cv2.setMouseCallback("frame", mouse_event)

    while True:
        cv2.imshow("frame", frame)
        key = cv2.waitKey(20)
        if key == 27 or key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
