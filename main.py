import cv2
import pickle
import numpy as np
from ultralytics import YOLO
import plate_reader 

model = YOLO('yolov8n.pt')
videos = {"1": "1.mp4", "2": "2.mp4", "3": "3.mp4"}
choice = input("Kanal No: ")
video_path = videos.get(choice)

cap = cv2.VideoCapture(video_path)
with open(f"slots_{choice}.pkl", 'rb') as f:
    polygons = pickle.load(f)

slot_status = {i+1: {"durum": "BOS", "plaka": ""} for i in range(len(polygons))}

while True:
    success, frame = cap.read()
    if not success:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        continue

    if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) % 5 == 0:
        results = model.predict(frame, classes=[2, 7], conf=0.5, verbose=False)
        detections = results[0].boxes.xyxy.cpu().numpy()

        for i, poly in enumerate(polygons):
            slot_id = i + 1
            poly_np = np.array(poly, np.int32).reshape((-1, 1, 2))
            occupied = False

            for det in detections:
                x1, y1, x2, y2 = map(int, det[:4])
                cx, cy = (x1 + x2) // 2, y2
                
                if cv2.pointPolygonTest(poly_np, (cx, cy), False) >= 0:
                    occupied = True
                    if slot_status[slot_id]["durum"] == "BOS":
                        print(f"Slot {slot_id} doldu! Plaka okunuyor...")
                        car_crop = frame[y1:y2, x1:x2]
                        plate = plate_reader.process_and_read(car_crop, slot_id)
                        slot_status[slot_id] = {"durum": "DOLU", "plaka": plate}
                    break
            
            if not occupied:
                slot_status[slot_id] = {"durum": "BOS", "plaka": ""}

    for i, poly in enumerate(polygons):
        slot_id = i + 1
        color = (0,0,255) if slot_status[slot_id]["durum"] == "DOLU" else (0,255,0)
        cv2.polylines(frame, [np.array(poly, np.int32)], True, color, 2)
        label = f"ID:{slot_id} {slot_status[slot_id]['plaka']}"
        cv2.putText(frame, label, (poly[0][0], poly[0][1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    cv2.imshow("Moduler Otopark Sistemi", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()