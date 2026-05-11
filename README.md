# Parkomfy Backend

Bu proje, otopark yönetimi ve plaka tanıma işlemleri için Python tabanlı bir backend sunucusudur.

## Proje Yapısı

- `main.py`: Ana uygulama dosyası
- `backend_server.py`: Backend sunucu kodları
- `multi_backend.py`: Çoklu backend yönetimi
- `frame.py`, `pick_slots.py`, `plate_reader.py`: Yardımcı modüller
- `otopark_kayitlari.csv`: Otopark kayıtları
- `best.pt`, `yolov8n.pt`: YOLO model ağırlıkları
- `runs/`: Model çıktı ve tahmin klasörleri
- `slots_1.pkl`, `slots_2.pkl`, `slots_3.pkl`, `park_slots.pkl`: Park yeri verileri

## Kurulum

1. Python 3.8+ kurulu olmalıdır.
2. Sanal ortam oluşturun ve etkinleştirin:

```bash
python -m venv venv
source venv/bin/activate
```

3. Gerekli paketleri yükleyin:

```bash
pip install -r requirements.txt
```

> Not: Eğer `requirements.txt` yoksa, aşağıdaki temel paketleri yükleyebilirsiniz:
>
> ```bash
> pip install numpy opencv-python torch ultralytics flask
> ```

## Kullanım

Ana backend sunucusunu başlatmak için:

```bash
python multi_backend.py
```


