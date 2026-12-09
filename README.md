# YEDITEPE UNIVERSITY ACM465 – Spotify Tracks Regression Analysis Project

**Author:** Arda Kalkan  

## 🇬🇧 English

### WARNING!
Since this is my first project in this field, please keep in mind that there might be a few errors.

### Project Overview
This project explores Spotify audio features using regression models in Python. It consists of two main parts:
1. **Part A – Popularity Prediction:** Tested whether a song's popularity can be predicted solely from its audio features. The results showed a weak relationship (Random Forest $R^2 = 0.114$), proving that external factors (marketing, artist fame, trends) matter much more than audio metrics alone.
2. **Part B – Energy Prediction (Cafe Playlist Control):** Shifted the target to `energy` to build an automated filter for daytime cafe playlists. The goal is to keep songs within a balanced `0.30 – 0.85` energy range so the atmosphere is neither too sleepy nor too disruptive.

### Dataset
* **Source:** [Spotify Tracks Dataset on Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) (by Maharshi Pandya)
* **Size:** 114,000 tracks (rows) and 21 columns across 125 genres (`.csv`)
* **Validation:** Random 75/25 train-test split and 5-fold cross-validation (`KFold`).

### Key Results (Part B)
* **Best Model:** Random Forest achieved the lowest 5-fold CV RMSE (**0.104**) and highest test **$R^2$ (0.835)**, outperforming Linear Regression (0.130), Decision Tree (0.147), and Baseline (0.257).
* **Top Predictors:** `loudness` and `acousticness` are the most dominant features driving song energy.
* **Business Threshold:** Tightening the warning band to `0.40 – 0.75` increases recall to **0.90**, minimizing the risk of unsuitable songs slipping into the playlist.

### How to Download & Run
1. **Clone the repository** (or click `Code` → `Download ZIP` and extract it):
   ```bash
   git clone [https://github.com/Ardaka19/acm465-spotify-regression.git](https://github.com/Ardaka19/acm465-spotify-regression.git)
   cd acm465-spotify-regression
   ```
2. **Install required Python libraries** (Python 3.8+ recommended):
   ```bash
   pip install pandas numpy scikit-learn matplotlib
   ```
3. **Run the script:**
   ```bash
   python Spotify.py
   ```
   *(Make sure `dataset.csv` is in the same folder as `Spotify.py`.)*

   ### Environment & Versions
* **Python:** `3.14.6` (Anaconda)
* **Libraries:** `pandas==3.0.6`, `numpy==2.4.6`, `scikit-learn==1.9.1`, `matplotlib==3.11.0`

### Visual Results
**Part B – Energy Prediction (Random Forest):**
![Energy Prediction Results](images/energy_results.png)

**Part A – Popularity Prediction (Random Forest):**
![Popularity Prediction Results](images/popularity_results.png)
---

## 🇹🇷 Türkçe

### DİKKAT!
Bu proje benim bu alanda yaptığım ilk projedir bu nedenle hatalar bulunabileceğini dikkate alın.

### Proje Özeti
Bu proje, Python kullanarak Spotify ses özellikleri üzerinde regresyon modelleri geliştirmeyi amaçlar ve iki ana bölümden oluşur:
1. **Bölüm A – Popülerlik Tahmini:** Bir şarkının popülerliğinin yalnızca ses özelliklerinden tahmin edilip edilemeyeceği test edildi. Zayıf bir ilişki çıkması (Random Forest $R^2 = 0.114$), popülerliğin ses verilerinden çok dış etkenlere (pazarlama, sanatçı bilinirliği, trendler) bağlı olduğunu gösterdi.
2. **Bölüm B – Enerji Tahmini (Kafe Çalma Listesi Kontrolü):** Hedef değişken `energy` olarak güncellenerek gündüz kafeleri için otomatik bir çalma listesi filtresi kuruldu. Amaç, şarkıları `0.30 – 0.85` enerji aralığında tutarak ortamın ne fazla sıkıcı ne de rahatsız edici olmasını sağlamaktır.

### Veri Seti
* **Kaynak:** [Kaggle – Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) (Maharshi Pandya)
* **Boyut:** 125 farklı müzik türünden 114.000 şarkı (satır) ve 21 sütun (`.csv`)
* **Doğrulama:** Rastgele %75/%25 eğitim-test bölmesi ve 5-katlı çapraz doğrulama (`KFold`).

### Temel Sonuçlar (Bölüm B)
* **En İyi Model:** Random Forest, 5-katlı çapraz doğrulamada en düşük ortalama RMSE (**0.104**) ve en yüksek test **$R^2$ (0.835)** değerine ulaşarak Doğrusal Regresyon (0.130), Karar Ağacı (0.147) ve Baseline (0.257) modellerini geride bıraktı.
* **En Etkili Özellikler:** Enerji tahmininde en belirleyici iki değişken `loudness` (ses yüksekliği) ve `acousticness` (akustiklik) oldu.
* **İş Kararı:** Uyarı bandını `0.40 – 0.75` aralığına daraltmak yakalama oranını (recall) **0.90**'a çıkararak uygunsuz şarkıların çalma listesine sızma riskini en aza indirir.

### Nasıl İndirilir ve Çalıştırılır?
1. **Projeyi indirin** (veya sağ üstteki `Code` → `Download ZIP` ile indirip klasöre çıkarın):
   ```bash
   git clone [https://github.com/Ardaka19/acm465-spotify-regression.git](https://github.com/Ardaka19/acm465-spotify-regression.git)
   cd acm465-spotify-regression
   ```
2. **Gerekli Python kütüphanelerini kurun** (Python 3.8+ önerilir):
   ```bash
   pip install pandas numpy scikit-learn matplotlib
   ```
3. **Kodu çalıştırın:**
   ```bash
   python Spotify.py
   ```
   *(Not: `dataset.csv` dosyasının `Spotify.py` ile aynı klasörde olduğundan emin olun.)*

   ### Ortam ve Sürümler
* **Python:** `3.14.6` (Anaconda)
* **Kütüphaneler:** `pandas==3.0.6`, `numpy==2.4.6`, `scikit-learn==1.9.1`, `matplotlib==3.11.0`

### Görsel Sonuçlar
**Bölüm B – Enerji Tahmini (Random Forest):**
![Enerji Tahmini Sonuçları](images/energy_results.png)

**Bölüm A – Popülerlik Tahmini (Random Forest):**
![Popülerlik Tahmini Sonuçları](images/popularity_results.png)
