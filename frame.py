import cv2

# Video dosyasının adı (Dosya ile kodun aynı klasörde olduğundan emin ol)
video_yolu = '3.mp4'

# Videoyu yükle
cap = cv2.VideoCapture(video_yolu)

# İlk kareyi oku
success, frame = cap.read()

if success:
    # Kareyi resim olarak kaydet
    cv2.imwrite('otopark_kare3.jpg', frame)
    print("Kare başarıyla 'otopark_kare3.jpg' olarak kaydedildi.")
else:
    print("Video okunamadı, dosya yolunu kontrol edin.")

cap.release()