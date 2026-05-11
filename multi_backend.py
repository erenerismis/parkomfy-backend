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

# --- KONFİGÜRASYON ---
istasyonlar = {
    "istasyon1": {
        "video": "1.mp4", 
        "pkl": "slots_1.pkl", 
        "slots": [{"id": 1, "occupied": False, "plate": ""}, {"id": 2, "occupied": False, "plate": ""}, {"id": 3, "occupied": False, "plate": ""}, {"id": 4, "occupied": False, "plate": ""}, {"id": 5, "occupied": False, "plate": ""}],
        "frame": None,
        "lock": threading.Lock()
    },
    "istasyon2": {
        "video": "2.mp4", 
        "pkl": "slots_2.pkl", 
        "slots": [{"id": 1, "occupied": False, "plate": ""}, {"id": 2, "occupied": False, "plate": ""}, {"id": 3, "occupied": False, "plate": ""}, {"id": 4, "occupied": False, "plate": ""}],
        "frame": None,
        "lock": threading.Lock()
    },
    "istasyon3": {
        "video": "3.mp4", 
        "pkl": "slots_3.pkl", 
        "slots": [{"id": 1, "occupied": False, "plate": ""}, {"id": 2, "occupied": False, "plate": ""}, {"id": 3, "occupied": False, "plate": ""}],
        "frame": None,
        "lock": threading.Lock()
    }
}

# --- API ENDPOINTLERİ ---

@app.route('/api/<id>/otopark')
def get_status(id):
    if id in istasyonlar:
        return jsonify(istasyonlar[id]["slots"])
    return jsonify({"error": "Istasyon bulunamadi"}), 404

@app.route('/api/<id>/snapshot')
def get_snapshot(id):
    """MJPEG yerine tekil kare gönderir (Siyah ekran çözümü)"""
    target = istasyonlar.get(id)
    if not target or target["frame"] is None:
        return "Frame hazır değil", 404
    
    with target["lock"]:
        # Kaliteyi %40 yaparak iletimi hızlandırıyoruz
        _, buffer = cv2.imencode(".jpg", target["frame"], [int(cv2.IMWRITE_JPEG_QUALITY), 40])
    
    return Response(buffer.tobytes(), mimetype='image/jpeg')

# --- ANALİZ MOTORU ---

def start_detection(id):
    print(f"--- {id} Analiz Motoru Başlatılıyor ---")
    local_model = YOLO('yolov8n.pt') 
    target = istasyonlar[id]
    cap = cv2.VideoCapture(target["video"])
    
    with open(target["pkl"], 'rb') as f:
        polygons = pickle.load(f)

    max_slots = len(target["slots"])

    while True:
        success, frame = cap.read()
        if not success:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        results = local_model.predict(frame, classes=[2, 7], conf=0.4, verbose=False)
        detections = results[0].boxes.xyxy.cpu().numpy()

        for i, poly in enumerate(polygons[:max_slots]):
            slot_id = i + 1
            poly_np = np.array(poly, np.int32).reshape((-1, 1, 2))
            occupied_now = False

            for det in detections:
                x1, y1, x2, y2 = map(int, det[:4])
                cx, cy = (x1 + x2) // 2, y2
                if cv2.pointPolygonTest(poly_np, (cx, cy), False) >= 0:
                    occupied_now = True
                    if not target["slots"][i]["occupied"]:
                        car_crop = frame[y1:y2, x1:x2]
                        # plate_reader içindeki imshow'lar silinmiş olmalı!
                        target["slots"][i]["plate"] = plate_reader.process_and_read(car_crop, slot_id)
                        target["slots"][i]["occupied"] = True
                    break
            
            if not occupied_now:
                target["slots"][i]["occupied"] = False
                target["slots"][i]["plate"] = ""

            # Çizim
            color = (0, 0, 255) if occupied_now else (0, 255, 0)
            cv2.polylines(frame, [poly_np], True, color, 2)
            cv2.putText(frame, f"S{slot_id}", (poly[0][0], poly[0][1]-5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        with target["lock"]:
            target["frame"] = frame.copy()
        
        time.sleep(0.01)

if __name__ == '__main__':
    threading.Thread(target=lambda: app.run(host='0.0.0.0', port=5001, 
                         threaded=True, debug=False, use_reloader=False), daemon=True).start()
    
    for id_key in istasyonlar.keys():
        threading.Thread(target=start_detection, args=(id_key,), daemon=True).start()
    
    while True:
        time.sleep(1)