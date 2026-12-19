# Spotify Tracks Regression Analysis Project

**Author:** Arda Kalkan

## 🇬🇧 English

### Project Overview
This project explores Spotify audio features using the 8-section regression workflow (`ACM 465 · Assignment 2`) in Python. It consists of two parts:
1. **Part A – Popularity Prediction:** Tested whether a song's popularity can be predicted solely from its 13 numeric audio features. The weak result (Random Forest **R² = 0.114**, RMSE `19.333`, with `10.7%` of tracks at `popularity == 0`) confirms that external factors (marketing, artist fame, trends) dominate over audio metrics alone.
2. **Part B – Energy Prediction (Cafe Playlist Control):** Shifted the target to `energy` using only the 12 physical audio features (excluding `popularity` so new/unreleased songs can also be evaluated) to build an automated daytime cafe playlist filter. The goal is to keep tracks within a balanced `0.30 – 0.85` energy range so the atmosphere is neither too sleepy nor too disruptive.

### Dataset
* **Source:** [Spotify Tracks Dataset on Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) (by Maharshi Pandya)
* **Size & Sampling:** `114,000` raw rows across `114` genres → deduplicated by `track_id` to `89,741` unique tracks → `10,000` random sample (`random_state=17`) used for training and cross-validation.
* **Validation:** Random 75/25 train-test split (`7,500` train / `2,500` test, `random_state=17`) and leakage-free 5-fold cross-validation (`KFold(n_splits=5, shuffle=True, random_state=17)` with `SimpleImputer` inside `Pipeline`).

### Key Results (Part B – Energy Prediction)
* **Best Model:** Random Forest achieved the lowest 5-fold CV mean RMSE (**0.105**, folds `0.102 – 0.108`) and highest test **R² = 0.834** (test RMSE `0.105`, MAE `0.079`), outperforming Multiple Linear Regression (CV RMSE `0.130`, test R² `0.748`), Decision Tree depth 3 (CV RMSE `0.147`, test R² `0.680`), and Baseline (CV RMSE `0.257`).
* **Top Predictors & Multicollinearity (Training Set, `n = 7,500`):** The training-set correlation matrix shows the strongest target links are `loudness ↔ energy (+0.76)` and `acousticness ↔ energy (-0.74)`. The strongest input-feature pair is `loudness ↔ acousticness (-0.58)` — well below the `|r| > 0.90` threshold, so `0` features were dropped and all `12` were kept. Both Linear Regression and Random Forest strongly agree on `loudness` and `acousticness` as the top two drivers of song energy.
* **Errors & Business Threshold:** Mean residual is `+0.0003`, with `161 / 2,500` tracks missed by more than `0.20`. Out of `970` out-of-spec test tracks (energy outside `0.30 – 0.85`), tightening the warning band to `0.40 – 0.75` raises out-of-spec recall from `0.65` to **0.90** (`precision = 0.63`, reducing false negatives from `343` to `99`).

### Repository Contents
* `Spotify.py` — End-to-end 8-section regression analysis script (Part A & Part B).
* `dataset.csv` — Spotify Tracks Dataset (`114,000` rows across `114` genres).
* `ACM465_Assignment2_Arda_Kalkan.pdf` — Academic report covering methodology, rubric answers, visual results, and console output.
* `requirements.txt` — Required Python dependencies.
* `images/` — Generated charts in Turkish (`correlation_matrix.png`, `energy_results.png`, `popularity_results.png`) and English (`*_en.png` variants used below).

### How to Download & Run
1. **Clone the repository** (or click `Code` → `Download ZIP` and extract it):
   ```bash
   git clone https://github.com/Ardaka19/acm465-spotify-regression.git
   cd acm465-spotify-regression
   ```
2. **Install required Python libraries** (Python 3.9+ recommended):
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the script:**
   ```bash
   python Spotify.py --no-show
   ```
   *(Running with `--no-show` automatically regenerates all 3 charts in `images/` — `correlation_matrix.png`, `energy_results.png`, and `popularity_results.png` — without opening interactive plot windows. Omit `--no-show` to also display the figures on screen. Make sure `dataset.csv` is in the same folder as `Spotify.py`.)*

### Tested Environment
* **Python:** `3.14.6` (Anaconda)
* **Libraries:** `pandas 3.0.6`, `numpy 2.4.6`, `scikit-learn 1.9.1`, `matplotlib 3.11.0`

### Visual Results
**Part B – Energy Prediction (Random Forest):**
![Energy Prediction Results](images/energy_results_en.png)

**Part B – Training-Set Correlation Matrix (Energy + 12 Physical Features):**
![Correlation Matrix](images/correlation_matrix_en.png)

**Part A – Popularity Prediction (Random Forest):**
![Popularity Prediction Results](images/popularity_results_en.png)

---

## 🇹🇷 Türkçe

### Proje Özeti
Bu proje, `ACM 465 · Assignment 2` kapsamındaki 8 bölümlük regresyon iş akışını Python kullanarak Spotify ses özellikleri üzerinde uygular ve iki ana bölümden oluşur:
1. **Bölüm A – Popülerlik Tahmini:** Bir şarkının popülerliğinin yalnızca 13 sayısal ses özelliğinden tahmin edilip edilemeyeceği test edildi. Zayıf ilişki çıkması (Random Forest **R² = 0.114**, RMSE `19.333`, örneklemin `%10.7`'sinde `popularity == 0`), popülerliğin ses verilerinden çok dış etkenlere (pazarlama, sanatçı bilinirliği, trendler) bağlı olduğunu gösterdi.
2. **Bölüm B – Enerji Tahmini (Kafe Çalma Listesi Kontrolü):** Hedef değişken `energy` olarak güncellenip yeni şarkılar için bilinmeyecek olan `popularity` çıkarılarak yalnızca 12 fiziksel ses özelliğiyle gündüz kafeleri için otomatik çalma listesi filtresi kuruldu. Amaç, şarkıları `0.30 – 0.85` enerji aralığında tutarak ortamın ne fazla sıkıcı ne de rahatsız edici olmasını sağlamaktır.

### Veri Seti
* **Kaynak:** [Kaggle – Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) (Maharshi Pandya)
* **Boyut ve Örnekleme:** `114` farklı müzik türünden `114.000` ham satır → `track_id` bazında tekilleştirme sonrası `89.741` benzersiz şarkı → eğitim ve çapraz doğrulama için `10.000` rastgele örneklem (`random_state=17`).
* **Doğrulama:** Rastgele %75/%25 eğitim-test bölmesi (`7.500` eğitim / `2.500` test, `random_state=17`) ve `Pipeline` içinde `SimpleImputer` ile veri sızıntısız 5-katlı çapraz doğrulama (`KFold(n_splits=5, shuffle=True, random_state=17)`).

### Temel Sonuçlar (Bölüm B – Enerji Tahmini)
* **En İyi Model:** Random Forest, 5-katlı çapraz doğrulamada en düşük ortalama RMSE (**0.105**, katmanlar `0.102 – 0.108`) ve en yüksek test **R² = 0.834** (test RMSE `0.105`, MAE `0.079`) değerine ulaşarak Çoklu Doğrusal Regresyon (CV RMSE `0.130`, test R² `0.748`), Karar Ağacı derinlik 3 (CV RMSE `0.147`, test R² `0.680`) ve Baseline (CV RMSE `0.257`) modellerini geride bıraktı.
* **En Etkili Özellikler ve Çoklu Doğrusal Bağlantı (Eğitim Seti, `n = 7.500`):** Eğitim seti korelasyon matrisinde hedef değişkenle en güçlü ilişkiler `loudness ↔ energy (+0.76)` ve `acousticness ↔ energy (-0.74)` olarak ölçüldü. Girdi değişkenleri arasındaki en yüksek korelasyon `loudness ↔ acousticness (-0.58)` olup `|r| > 0.90` eşiğinin oldukça altındadır (`0` çıkarıldı, `12` korundu). Hem Doğrusal Regresyon hem de Random Forest, enerjiyi belirleyen en baskın iki özellik olarak `loudness` ve `acousticness` üzerinde uzlaştı.
* **Hatalar ve İş Kararı:** Ortalama hata `+0.0003` olup `161 / 2.500` şarkıda `0.20`'nin üzerinde sapma görüldü. Test setindeki `970` uygunsuz şarkı (`0.30 – 0.85` dışı) için uyarı bandını `0.40 – 0.75` aralığına daraltmak yakalama oranını (recall) `0.65`'ten **0.90**'a çıkarır (`precision = 0.63`, kaçak/FN sayısı `343`'ten `99`'a iner).

### Proje Dosyaları
* `Spotify.py` — 8 bölümlük regresyon analizini yürüten ana Python betiği (Bölüm A ve Bölüm B).
* `dataset.csv` — Spotify Tracks Dataset (`114` türden `114.000` satır).
* `ACM465_Assignment2_Arda_Kalkan.pdf` — Yöntem, ödev soruları yanıtları, grafikler ve konsol çıktılarını içeren akademik rapor.
* `requirements.txt` — Gerekli Python kütüphane bağımlılıkları.
* `images/` — Üretilen grafikler (`correlation_matrix.png`, `energy_results.png`, `popularity_results.png`).

### Nasıl İndirilir ve Çalıştırılır?
1. **Projeyi indirin** (veya sağ üstteki `Code` → `Download ZIP` ile indirip klasöre çıkarın):
   ```bash
   git clone https://github.com/Ardaka19/acm465-spotify-regression.git
   cd acm465-spotify-regression
   ```
2. **Gerekli Python kütüphanelerini kurun** (Python 3.9+ önerilir):
   ```bash
   pip install -r requirements.txt
   ```
3. **Kodu çalıştırın:**
   ```bash
   python Spotify.py --no-show
   ```
   *(`--no-show` parametresi grafik penceresi açmadan `images/` klasöründeki 3 grafiğin tamamını (`correlation_matrix.png`, `energy_results.png`, `popularity_results.png`) otomatik olarak yeniden üretir. Grafikleri ekranda da görmek için `--no-show` olmadan çalıştırabilirsiniz. `dataset.csv` dosyasının `Spotify.py` ile aynı klasörde olduğundan emin olun.)*

### Test Edilen Ortam
* **Python:** `3.14.6` (Anaconda)
* **Kütüphaneler:** `pandas 3.0.6`, `numpy 2.4.6`, `scikit-learn 1.9.1`, `matplotlib 3.11.0`

### Görsel Sonuçlar
**Bölüm B – Enerji Tahmini (Random Forest):**
![Enerji Tahmini Sonuçları](images/energy_results.png)

**Bölüm B – Eğitim Seti Korelasyon Matrisi (Enerji + 12 Fiziksel Özellik):**
![Korelasyon Matrisi](images/correlation_matrix.png)

**Bölüm A – Popülerlik Tahmini (Random Forest):**
![Popülerlik Tahmini Sonuçları](images/popularity_results.png)
