import cv2
import easyocr
import difflib
import numpy as np

# reader nesnesini burada bir kez oluşturuyoruz
# Not: GPU kullanımı M2 işlemcilerde bazen sorun yaratabilir, hata alırsan gpu=False yapabilirsin.
reader = easyocr.Reader(['en'], gpu=True) 

AUTHORIZED_DB = ["34PGZ545", "67ACP810"]

def process_and_read(frame, slot_id):
    """
    Sunucu (Backend) uyumlu, görselleştirme içermeyen plaka okuma modülü.
    """
    print(f"\n--- [OCR] Slot {slot_id} Analizi Basladi ---")
    
    h, w, _ = frame.shape
    
    # ROI: Plakanın bulunabileceği alt orta alanı kırpıyoruz
    roi = frame[int(h*0.5):int(h*0.95), int(w*0.1):int(w*0.9)]
    
    if roi.size == 0:
        print(f"[OCR] HATA: Slot {slot_id} ROI alanı boş!")
        return "TESPIT EDILEMEDI"
    
    # Görüntü İşleme Adımları
    zoom = cv2.resize(roi, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(zoom, cv2.COLOR_BGR2GRAY)
    distorted = cv2.bilateralFilter(gray, 11, 17, 17)
    thresh = cv2.adaptiveThreshold(distorted, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY, 11, 2)

    # ÖNEMLİ: cv2.imshow ve cv2.waitKey satırları kaldırıldı. 
    # Threading yapısında bu komutlar çökmeye neden olur.

    print(f"[OCR] Slot {slot_id} için OCR çalıştırılıyor...")
    results = reader.readtext(thresh, detail=1)
    
    best_match = "YABANCI"

    if not results:
        print(f"[OCR] SONUÇ: Slot {slot_id} metin okuyamadı.")
    
    for (bbox, text, prob) in results:
        # Metni temizle (Boşlukları at, büyük harf yap)
        clean_ocr = text.upper().replace(" ", "").strip()
        print(f"[OCR] Okunan: '{clean_ocr}' | Güven: %{int(prob*100)}")
        
        # Veritabanı ile karşılaştır
        matches = difflib.get_close_matches(clean_ocr, AUTHORIZED_DB, n=1, cutoff=0.3)
        
        if matches:
            print(f"[OCR] EŞLEŞME BAŞARILI: {clean_ocr} -> {matches[0]}")
            best_match = matches[0]
            break
        else:
            print(f"[OCR] EŞLEŞME YOK: '{clean_ocr}' veritabanında bulunamadı.")

    print(f"--- [OCR] Slot {slot_id} Analiz Tamamlandı: {best_match} ---\n")
    return best_match