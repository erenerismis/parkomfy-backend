import cv2
import pickle
import numpy as np
import os

# Video listesi - İsimleri kontrol et, klasördekilerle birebir aynı olsun
videos = {
    "1": "1.mp4",
    "2": "2.mp4",
    "3": "3.mp4"
}

print("Isaretlemek istediginiz videoyu secin:")
for k, v in videos.items(): 
    print(f"{k}: {v}")
choice = input("Seciminiz (1/2/3): ")

video_path = videos.get(choice)

if not video_path:
    print("Gecersiz secim!")
    exit()

# HATA ALAN KISIM DUZELTILDI: 
# Dosya adını güvenli bir şekilde oluşturur (uzantıyı atıp sonuna .pkl ekler)
data_path = f"slots_{os.path.splitext(video_path)[0]}.pkl"

cap = cv2.VideoCapture(video_path)
success, img = cap.read()
if not success:
    print(f"HATA: {video_path} acilamadi! Dosya yolunu kontrol edin.")
    exit()

try:
    with open(data_path, 'rb') as f:
        polygons = pickle.load(f)
except:
    polygons = []

current_points = []

def mouse_click(events, x, y, flags, params):
    global current_points
    if events == cv2.EVENT_LBUTTONDOWN:
        current_points.append((x, y))
        if len(current_points) == 4:
            polygons.append(current_points)
            current_points = []
    
    if events == cv2.EVENT_RBUTTONDOWN:
        if polygons:
            polygons.pop()
        elif current_points:
            current_points.pop()
    
    with open(data_path, 'wb') as f:
        pickle.dump(polygons, f)

cv2.namedWindow("Slot_Secici")
cv2.setMouseCallback("Slot_Secici", mouse_click)

print(f"Su an calisilan video: {video_path}")
print("4 noktaya tiklayarak slot olustur. Sag tik siler, 'q' cikar.")

while True:
    img_display = img.copy()
    for poly in polygons:
        pts = np.array(poly, np.int32).reshape((-1, 1, 2))
        cv2.polylines(img_display, [pts], True, (0, 255, 0), 2)
    
    for pt in current_points:
        cv2.circle(img_display, pt, 5, (0, 0, 255), -1)

    cv2.imshow("Slot_Secici", img_display)
    if cv2.waitKey(1) & 0xFF == ord('q'): 
        break

cap.release()
cv2.destroyAllWindows()