import cv2
import numpy as np
import onnxruntime as ort


class VehicleDetector:
    def __init__(
        self,
        model_path="yolov5s.onnx",
        conf_threshold=0.55,
        nms_threshold=0.45,
    ):
        # สร้าง ONNX Runtime session
        self.session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"]
        )

        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_shape = inp.shape  # [1, 3, 640, 640]
        self.input_type = inp.type    # tensor(float) หรือ tensor(float16)

        # เลือก dtype ให้ตรงกับโมเดล
        if "float16" in self.input_type:
            self.model_dtype = np.float16
        else:
            self.model_dtype = np.float32

        out = self.session.get_outputs()[0]
        self.output_name = out.name

        # class IDs ของรถใน COCO: car, motorcycle, bus, truck
        self.vehicle_classes = {2, 3, 5, 7}

        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold

        print("YOLO input:", self.input_shape, self.input_type)
        print("YOLO output:", out.shape if hasattr(out, "shape") else "unknown")

    # ---------- Preprocess ---------- #
    def _preprocess(self, frame):
        # ขนาดจริงของเฟรมที่เอาไปวาดกรอบ
        h0, w0 = frame.shape[:2]

        # ย่อภาพเข้า YOLO (640x640)
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (640, 640))
        h1, w1 = img.shape[:2]  # ปกติ = 640, 640

        img = img.astype(self.model_dtype) / 255.0
        img = np.transpose(img, (2, 0, 1))  # (3,640,640)
        img = np.expand_dims(img, 0)        # (1,3,640,640)

        # ส่งสเกลกลับไปใช้ตอนแปลงกรอบ
        return img, (w0, h0, w1, h1)

    # ---------- Public: detect ---------- #
    def detect(self, frame):
        # ได้ input + scale ทั้งของภาพจริงและภาพ 640x640
        inp, (w0, h0, w1, h1) = self._preprocess(frame)

        outputs = self.session.run(
            [self.output_name],
            {self.input_name: inp}
        )[0]  # เอา array ออกมาเลย

        # outputs shape: (1,25200,85) → (25200,85)
        pred = outputs
        if pred.ndim == 3:
            pred = np.squeeze(pred, 0)
        elif pred.ndim == 4:
            pred = pred.reshape(-1, pred.shape[-1])

        boxes = []
        confidences = []
        class_ids = []

        for row in pred:
            obj_conf = row[4]
            if obj_conf < self.conf_threshold:
                continue

            class_scores = row[5:]
            class_id = int(np.argmax(class_scores))
            class_conf = class_scores[class_id]
            conf = float(obj_conf * class_conf)

            if conf < self.conf_threshold:
                continue

            # filter เฉพาะ vehicle
            if class_id not in self.vehicle_classes:
                continue

            # ---- 1) ค่าออกจาก YOLO: cx, cy, w, h ----
            cx, cy, bw, bh = row[0:4]

            # ถ้าค่าดูเป็น normalized (0-1) ให้คูณ w1,h1 ก่อน
            if max(abs(cx), abs(cy), abs(bw), abs(bh)) <= 2:
                cx *= w1
                cy *= h1
                bw *= w1
                bh *= h1

            # ---- 2) scale กลับไปขนาดภาพจริง (w0,h0) ----
            scale_x = w0 / w1
            scale_y = h0 / h1
            cx *= scale_x
            bw *= scale_x
            cy *= scale_y
            bh *= scale_y

            # ---- 3) จาก cx,cy,w,h → x1,y1,x2,y2 (สูตรที่ถูก) ----
            x1 = int(cx - bw / 2)
            y1 = int(cy - bh / 2)   
            x2 = int(cx + bw / 2)
            y2 = int(cy + bh / 2)

            # ⭐ เพิ่ม filter ขนาดกล่องตรงนี้ ⭐
            box_w = x2 - x1
            box_h = y2 - y1
            MIN_W, MIN_H = 40, 40   # ปรับตามความเหมาะสมได้
            if box_w < MIN_W or box_h < MIN_H:
                continue

            boxes.append([x1, y1, x2 - x1, y2 - y1])
            confidences.append(conf)
            class_ids.append(class_id)

        # NMS
        detections = []
        if boxes:
            indices = cv2.dnn.NMSBoxes(
                boxes, confidences,
                self.conf_threshold,
                self.nms_threshold
            )
            if len(indices) > 0:
                for i in indices.flatten():
                    x, y, bw, bh = boxes[i]
                    detections.append((x, y, x + bw, y + bh, confidences[i]))

        return detections
