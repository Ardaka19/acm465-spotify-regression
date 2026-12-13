# Spotify Tracks Regression Analysis Project

**Author:** Arda Kalkan

## 🇬🇧 English

### Project Overview
This project explores Spotify audio features using leakage-free regression pipelines (`scikit-learn`) in Python. It consists of two main parts:
1. **Part A – Popularity Prediction:** Tested whether a song's popularity can be predicted from its audio features and genre (`track_genre`, `explicit`, one-hot encoded `key` & `time_signature`). Even with genre included, test performance peaks at **$R^2 = 0.332$** (`HistGradientBoosting`, RMSE `16.789`) — and **$R^2 = 0.401$** when excluding zero-inflated tracks (`popularity == 0`, 10.7% of the sample) — showing that external factors (artist fame, marketing, viral trends) remain dominant.
2. **Part B – Energy Prediction (Cafe Playlist Control):** Shifted the target to `energy` (using only audio/track metadata — excluding `popularity` so new/unreleased tracks can be scored) to build an automated filter for daytime cafe playlists. The goal is to keep songs within a balanced `0.30 – 0.85` energy range so the atmosphere is neither too sleepy nor too disruptive.

### Dataset
* **Source:** [Spotify Tracks Dataset on Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) (by Maharshi Pandya)
* **Size & Sampling:** `114,000` raw rows across `114` genres → deduplicated by `track_id` to `89,741` unique tracks → `10,000` random sample (`random_state=17`) used for fast, reproducible training and 5-fold CV.
* **Validation:** Random 75/25 train-test split (`7,500` train / `2,500` test) and leakage-free 5-fold cross-validation (`KFold` with `Pipeline` preprocessing).

### Key Results (Part B – Energy Prediction)
* **Best Model:** `HistGradientBoostingRegressor` achieved the lowest 5-fold CV RMSE (**0.099**) and highest test **$R^2$ (0.859)** (test RMSE `0.097`), outperforming Random Forest (CV RMSE `0.104`, test $R^2$ `0.836`), Ridge Regression (CV RMSE `0.115`, test $R^2$ `0.806`), Decision Tree depth 3 (CV RMSE `0.147`), and Baseline (CV RMSE `0.257`).
* **Top Predictors:** `loudness` and `acousticness` are the most dominant audio features driving song energy, while adding `track_genre` and proper categorical encoding reduces large errors (`|residual| > 0.20`) to **118 / 2,500** tracks.
* **Business Threshold:** Tightening the regression warning band to `0.40 – 0.75` raises out-of-spec recall to **0.93** (`precision = 0.62`, only 69 false negatives out of 970 out-of-spec songs), achieving higher precision at the same 0.93 recall than a direct `RandomForestClassifier` (`precision = 0.58`).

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
   python Spotify.py
   ```
   *(Pass `--no-show` to save updated charts to `images/` without opening interactive plot windows. Make sure `dataset.csv` is in the same folder as `Spotify.py`.)*

### Tested Environment
* **Python:** `3.14.6` (Anaconda)
* **Libraries:** `pandas 3.0.6`, `numpy 2.4.6`, `scikit-learn 1.9.1`, `matplotlib 3.11.0`

### Visual Results
**Part B – Energy Prediction (HistGradientBoosting):**
![Energy Prediction Results](images/energy_results.png)

**Part A – Popularity Prediction (HistGradientBoosting):**
![Popularity Prediction Results](images/popularity_results.png)

---

## 🇹🇷 Türkçe

### Proje Özeti
Bu proje, Python ve `scikit-learn` `Pipeline` yapısı kullanarak Spotify ses özellikleri üzerinde veri sızıntısız regresyon modelleri geliştirmeyi amaçlar ve iki ana bölümden oluşur:
1. **Bölüm A – Popülerlik Tahmini:** Bir şarkının popülerliğinin ses özellikleri ve müzik türü (`track_genre`, `explicit`, one-hot kodlu `key` ve `time_signature`) ile ne ölçüde tahmin edilebileceği test edildi. Tür bilgisi eklendikten sonra dahi test performansı **$R^2 = 0.332$** (`HistGradientBoosting`, RMSE `16.789`) — sıfır popülerlik yığılması (`popularity == 0`, örneklemin %10.7'si) hariç tutulduğunda ise **$R^2 = 0.401$** — seviyesinde kaldı; bu da popülerlikte dış etkenlerin (sanatçı bilinirliği, pazarlama, trendler) baskın olduğunu gösterdi.
2. **Bölüm B – Enerji Tahmini (Kafe Çalma Listesi Kontrolü):** Hedef değişken `energy` olarak güncellenerek gündüz kafeleri için otomatik bir çalma listesi filtresi kuruldu. Yeni/bilinmeyen şarkıların da değerlendirilebilmesi için `popularity` girdi olarak kullanılmadı. Amaç, şarkıları `0.30 – 0.85` enerji aralığında tutarak ortamın ne fazla sıkıcı ne de rahatsız edici olmasını sağlamaktır.

### Veri Seti
* **Kaynak:** [Kaggle – Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) (Maharshi Pandya)
* **Boyut ve Örnekleme:** `114` farklı müzik türünden `114.000` ham satır → `track_id` bazında tekilleştirme sonrası `89.741` benzersiz şarkı → hızlı ve tekrarlanabilir eğitim/çapraz doğrulama için `10.000` rastgele örneklem (`random_state=17`).
* **Doğrulama:** Rastgele %75/%25 eğitim-test bölmesi (`7.500` eğitim / `2.500` test) ve `Pipeline` içinde veri sızıntısız 5-katlı çapraz doğrulama (`KFold`).

### Temel Sonuçlar (Bölüm B – Enerji Tahmini)
* **En İyi Model:** `HistGradientBoostingRegressor`, 5-katlı çapraz doğrulamada en düşük ortalama RMSE (**0.099**) ve en yüksek test **$R^2$ (0.859)** (test RMSE `0.097`) değerine ulaşarak Random Forest (CV RMSE `0.104`, test $R^2$ `0.836`), Ridge Regresyon (CV RMSE `0.115`, test $R^2$ `0.806`), Karar Ağacı derinlik 3 (CV RMSE `0.147`) ve Baseline (CV RMSE `0.257`) modellerini geride bıraktı.
* **En Etkili Özellikler:** Enerji tahmininde en belirleyici ses değişkenleri `loudness` (ses yüksekliği) ve `acousticness` (akustiklik) oldu; `track_genre` ve doğru kategorik kodlama ile büyük hatalar (`|hata| > 0.20`) **118 / 2.500** şarkıya düştü.
* **İş Kararı:** Uyarı bandını `0.40 – 0.75` aralığına daraltmak yakalama oranını (recall) **0.93**'e çıkarır (`precision = 0.62`, 970 uygunsuz şarkıdan yalnızca 69 kaçak) ve aynı 0.93 recall düzeyinde doğrudan ikili sınıflandırıcıdan (`RandomForestClassifier`, `precision = 0.58`) daha yüksek kesinlik sağlar.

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
   python Spotify.py
   ```
   *(Grafik penceresi açmadan yalnızca `images/` klasörüne kaydetmek için `python Spotify.py --no-show` kullanabilirsiniz. `dataset.csv` dosyasının `Spotify.py` ile aynı klasörde olduğundan emin olun.)*

### Test Edilen Ortam
* **Python:** `3.14.6` (Anaconda)
* **Kütüphaneler:** `pandas 3.0.6`, `numpy 2.4.6`, `scikit-learn 1.9.1`, `matplotlib 3.11.0`

### Görsel Sonuçlar
**Bölüm B – Enerji Tahmini (HistGradientBoosting):**
![Enerji Tahmini Sonuçları](images/energy_results.png)

**Bölüm A – Popülerlik Tahmini (HistGradientBoosting):**
![Popülerlik Tahmini Sonuçları](images/popularity_results.png)
