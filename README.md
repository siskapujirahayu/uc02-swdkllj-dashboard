# UC-02 Dashboard — DATA DUMMY
1. Ekstrak ZIP. Buka terminal pada folder dashboard.
2. Gunakan Python 3.14 dan virtual environment yang sama dengan training.
3. Jalankan `pip install -r requirements.txt`.
4. Jalankan `streamlit run app.py` dan buka URL lokal yang ditampilkan.
Dashboard memuat model.joblib yang sudah dilatih; tidak melakukan training. Seluruh data numerik sintetis. Jangan menghapus file CSV pendukung. Hanya muat artefak joblib tepercaya.
Filter wilayah, pilih interval 80/95%, baca kartu KPI dan tabel prioritas, lalu panel evaluasi dan faktor pendorong. Interval agregat 95% bersifat eksploratif karena sampel calibration hanya 11 bulan. Tidak ada klaim kinerja nyata.
