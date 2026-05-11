import cv2
import pickle
import numpy as np
from ultralytics import YOLO
from flask import Flask, jsonify, Response
from flask_cors import CORS
import threading
import plate_reader
import time

app = Flask(__name__)
CORS(app)

parking_slots = [
    {"id": 1, "occupied": False, "plate": ""},
    {"id": 2, "occupied": False, "plate": ""},
    {"id": 3, "occupied": False, "plate": ""}
]
output_frame = None
lock = threading.Lock()

@app.route('/api/otopark')
def get_status():
    return jsonify(parking_slots)

def generate():
    global output_frame, lock
    while True:
        with lock:
            if output_frame is None:
                time.sleep(0.1) # Kare henüz hazır değilse bekle
                continue
            # Görüntüyü JPEG formatına dönüştür
            (flag, encodedImage) = cv2.imencode(".jpg", output_frame)
            if not flag:
                continue
        
        # MJPEG formatında stream et
        yield(b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + 
              bytearray(encodedImage) + b'\r\n')

@app.route('/api/video_feed')
def video_feed():
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

def start_detection():
    global parking_slots, output_frame, lock
    model = YOLO('yolov8n.pt')
    cap = cv2.VideoCapture("3.mp4")
    
    with open("slots_3.pkl", 'rb') as f:
        polygons = pickle.load(f)

    while True:
        success, frame = cap.read()
        if not success:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        # Görüntüyü analiz et
        results = model.predict(frame, classes=[2, 7], conf=0.4, verbose=False)
        detections = results[0].boxes.xyxy.cpu().numpy()

        for i, poly in enumerate(polygons[:3]):
            slot_id = i + 1
            poly_np = np.array(poly, np.int32).reshape((-1, 1, 2))
            occupied_now = False

            for det in detections:
                x1, y1, x2, y2 = map(int, det[:4])
                cx, cy = (x1 + x2) // 2, y2
                if cv2.pointPolygonTest(poly_np, (cx, cy), False) >= 0:
                    occupied_now = True
                    if not parking_slots[i]["occupied"]:
                        car_crop = frame[y1:y2, x1:x2]
                        parking_slots[i]["plate"] = plate_reader.process_and_read(car_crop, slot_id)
                        parking_slots[i]["occupied"] = True
                    break
            
            if not occupied_now:
                parking_slots[i]["occupied"] = False
                parking_slots[i]["plate"] = ""

            color = (0, 0, 255) if occupied_now else (0, 255, 0)
            cv2.polylines(frame, [poly_np], True, color, 3)
            cv2.putText(frame, f"Slot {slot_id}", (poly[0][0], poly[0][1]-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        with lock:
            output_frame = frame.copy()
        
        time.sleep(0.01)

if __name__ == '__main__':
    t = threading.Thread(target=lambda: app.run(host='0.0.0.0', port=5001, 
                         threaded=True, debug=False, use_reloader=False))
    t.daemon = True
    t.start()
    start_detection()