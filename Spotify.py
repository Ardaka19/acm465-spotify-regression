# =====================================================================
# ACM 465 · Assignment 2
# İki Aşamalı Spotify Regresyon Analizi:
#   Bölüm A: Popülerlik Tahmini (Müziğin tek bir matematiği var mı?)
#   Bölüm B: Enerji Tahmini (Kafe/Mağaza Otomatik Çalma Listesi Kontrolü)
# Veri seti: dataset.csv (Spotify Tracks Dataset)
# =====================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, confusion_matrix

# Ortak Veri Yükleme ve Temizleme
df = pd.read_csv('dataset.csv', index_col=0)
df = df.drop_duplicates(subset='track_id').reset_index(drop=True)
df = df.sample(n=10000, random_state=17).reset_index(drop=True)

def report(name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f'    {name:34s} RMSE {rmse:6.3f} | MAE {mean_absolute_error(y_true, y_pred):6.3f} | R2 {r2_score(y_true, y_pred):6.3f}')


# =====================================================================
# BÖLÜM A · PROJE 1: POPÜLERLİK TAHMİNİ VE SES PROFİLİ ANALİZİ
# Amaç: Ses özelliklerinden popülerlik tahmin etmenin sınırlarını ve
# popüler şarkıların ortalama tempo/gürültü profilini göstermek.
# =====================================================================
print('=' * 140)
print('A: POPÜLERLİK TAHMİNİ (MÜZİĞİN TEK BİR MATEMATİĞİ VAR MI?) / POPULARITY PREDICTION (IS THERE A SINGLE FORMULA FOR MUSIC?)')
print('=' * 140)

pop_features = [
    'energy', 'duration_ms', 'danceability', 'key', 'loudness',
    'mode', 'speechiness', 'acousticness', 'instrumentalness',
    'liveness', 'valence', 'tempo', 'time_signature'
]
X_p, y_p = df[pop_features], df['popularity']

Xp_train, Xp_test, yp_train, yp_test = train_test_split(
    X_p, y_p, test_size=0.25, random_state=17
)
Xp_train, Xp_test = Xp_train.copy(), Xp_test.copy()
p_medians = Xp_train.median()
Xp_train, Xp_test = Xp_train.fillna(p_medians), Xp_test.fillna(p_medians)

print('\nA1  Popülerlik veri bölmesi / Popularity Data Split:', len(yp_train), 'eğitim |', len(yp_test), 'test')
report('Baseline (training mean)', yp_test, np.full(len(yp_test), yp_train.mean()))

lin_p = LinearRegression().fit(Xp_train, yp_train)
report('Linear regression (popularity)', yp_test, lin_p.predict(Xp_test))

rf_p = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=17, n_jobs=-1).fit(Xp_train, yp_train)
pred_p = rf_p.predict(Xp_test)
report('Random forest (popularity)', yp_test, pred_p)

# Popüler (popularity >= 60) vs. Düşük Popülerlikli (< 30) şarkıların ortalama ses profili
profile_cols = ['tempo', 'loudness', 'energy', 'danceability', 'valence', 'acousticness']
high_pop = df[df['popularity'] >= 60][profile_cols].mean()
low_pop = df[df['popularity'] < 30][profile_cols].mean()
profile_table = pd.DataFrame({
    'Popüler (>=60)': high_pop,
    'Düşük (<30)': low_pop,
    'Fark': high_pop - low_pop
}).round(3)

print('\nA2  Popüler vs. Düşük Popülerlikli Şarkıların Ortalama Ses Profili / Average Audio Profile of Popular vs. Low-Popularity Songs:')
print(profile_table)

# Yeni çıkacak örnek bir şarkı için popülerlik tahmini
yeni_sarki = pd.DataFrame([{
    'energy': 0.78, 'duration_ms': 205000, 'danceability': 0.68, 'key': 5,
    'loudness': -5.2, 'mode': 1, 'speechiness': 0.05, 'acousticness': 0.12,
    'instrumentalness': 0.00, 'liveness': 0.14, 'valence': 0.62,
    'tempo': 124.0, 'time_signature': 4
}])
print(f'\nA3  Örnek yeni şarkı tahmini popülerliği / Predicted Popularity for a Sample New Song: {rf_p.predict(yeni_sarki)[0]:.1f} / 100')

# Grafik 1 (Ayrı Pencere): Popülerlik Tahmini Saçılım ve Hata Grafiği
res_p = yp_test.to_numpy() - pred_p
fig1, ax1 = plt.subplots(1, 2, figsize=(11, 4))
fig1.suptitle('Bölüm A: Popülerlik Tahmini (Zayıf İlişki / Yüksek Sapma)', fontsize=12)
ax1[0].scatter(yp_test, pred_p, s=8, alpha=0.4, color='#64748b')
ax1[0].plot([0, 100], [0, 100], 'k--', lw=1)
ax1[0].set_xlabel('Actual popularity')
ax1[0].set_ylabel('Predicted popularity')
ax1[0].set_title('Random forest: actual vs predicted')

ax1[1].hist(res_p, bins=30, color='#64748b', edgecolor='white')
ax1[1].set_title('Residuals (actual - predicted)')
plt.tight_layout()


# =====================================================================
# BÖLÜM B · PROJE 2: ENERJİ TAHMİNİ VE KAFE ÇALMA LİSTESİ KONTROLÜ
# Not: Bu bölüm projemin ana bölümüdür. Üstteki A bölümü ilk düşündüğüm fikirdi ama sonuçları tabloda olmayan bağımsız
# # değişkenler tatmin etmeyince projeyi buna dönüştürme kararı aldım böylece proje daha tahmin edilebilir ve
# # günlük hayata uyarlanabilir oldu.
# (week09_regression_TR.py ile birebir 8 bölümlük ödev yapısı)
# =====================================================================
print('\n' + '=' * 140)
print('B: ENERJİ TAHMİNİ — KAFE/MAĞAZA OTOMATİK ÇALMA LİSTESİ KONTROLÜ / B: ENERGY PREDICTION — AUTOMATED CAFE/STORE PLAYLIST CONTROL')
print('=' * 140)

# 1 · Veri, özellikler, hedef, rastgele bölme
features = [
    'popularity', 'duration_ms', 'danceability', 'key', 'loudness',
    'mode', 'speechiness', 'acousticness', 'instrumentalness',
    'liveness', 'valence', 'tempo', 'time_signature'
]
X, y = df[features], df['energy']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=17
)
X_train, X_test = X_train.copy(), X_test.copy()
medians = X_train.median()
X_train, X_test = X_train.fillna(medians), X_test.fillna(medians)

print('\n1   train', len(y_train), '| test', len(y_test),
      '| mean train', round(y_train.mean(), 3),
      '| mean test', round(y_test.mean(), 3))

# 2 · Temel model (baseline)
print('\n2   TEST results')
report('Baseline (training mean)', y_test, np.full(len(y_test), y_train.mean()))

# 3 · Çoklu doğrusal regresyon
lin_all = LinearRegression().fit(X_train, y_train)
report(f'Linear regression, {len(features)} features', y_test, lin_all.predict(X_test))
report('  same model on TRAIN', y_train, lin_all.predict(X_train))

# 4 · Çoklu doğrusal bağlantı (Multicollinearity)
corr = X_train.corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
drop = [c for c in upper.columns if (upper[c] > 0.90).any()]
keep = [f for f in features if f not in drop]

print('\n4   features dropped (|r| > 0.90 with an earlier one):', len(drop), '| kept:', len(keep))
lin = LinearRegression().fit(X_train[keep], y_train)
report(f'Linear regression, {len(keep)} features', y_test, lin.predict(X_test[keep]))

sc = StandardScaler().fit(X_train[keep])
coef = pd.Series(LinearRegression().fit(sc.transform(X_train[keep]), y_train).coef_, index=keep)
print('    largest standardized coefficients:', coef.sort_values(key=abs, ascending=False).head(5).round(3).to_dict())

# 5 · Ağaçlar ve ormanlar
tree3 = DecisionTreeRegressor(max_depth=3, random_state=17).fit(X_train, y_train)
report('Decision tree, depth 3', y_test, tree3.predict(X_test))

tree = DecisionTreeRegressor(random_state=17).fit(X_train, y_train)
report('Decision tree, no limit', y_test, tree.predict(X_test))
report('  same tree on TRAIN', y_train, tree.predict(X_train))

forest = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=17, n_jobs=-1).fit(X_train, y_train)
pred = forest.predict(X_test)
report(f'Random forest, {len(features)} features', y_test, pred)

imp = pd.Series(forest.feature_importances_, index=features).sort_values(ascending=False)
print('    most important features:', imp.head(5).round(3).to_dict())

# 6 · 5-fold çapraz doğrulama (KFold)
X_all = X.fillna(X.median())
kf = KFold(n_splits=5, shuffle=True, random_state=17)

print('\n6   5-fold cross-validation (KFold), RMSE per fold')
base = [np.sqrt(((y.iloc[te] - y.iloc[tr].mean()) ** 2).mean()) for tr, te in kf.split(X_all)]
print(f'    {"Baseline":22s}', np.round(base, 3), '| mean', round(np.mean(base), 3))

for name, model, cols in [(f'Linear, {len(keep)} features', LinearRegression(), keep),
                          ('Tree, depth 3', DecisionTreeRegressor(max_depth=3, random_state=17), features),
                          ('Random forest', RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                                                                  random_state=17, n_jobs=-1), features)]:
    s = -cross_val_score(model, X_all[cols], y, cv=kf, scoring='neg_root_mean_squared_error')
    print(f'    {name:22s}', np.round(s, 3), '| mean', round(s.mean(), 3))

# 7 · Hata yorum
res = y_test.to_numpy() - pred
print('\n7   mean residual', round(res.mean(), 4), '| songs missed by more than 0.20:', int((np.abs(res) > 0.20).sum()))

# Grafik 2 (Ayrı Pencere): Enerji Tahmini Saçılım ve Hata Grafiği
fig2, ax2 = plt.subplots(1, 2, figsize=(11, 4))
fig2.suptitle('Bölüm B: Enerji Tahmini — Kafe Çalma Listesi Kalite Kontrolü', fontsize=12)
ax2[0].scatter(y_test, pred, s=8, alpha=0.4, color='#15803d')
ax2[0].plot([0, 1], [0, 1], 'k--', lw=1)
ax2[0].set_xlabel('Actual energy')
ax2[0].set_ylabel('Predicted energy')
ax2[0].set_title('Random forest: actual vs predicted')

ax2[1].hist(res, bins=30, color='#15803d', edgecolor='white')
ax2[1].set_title('Residuals (actual - predicted)')
plt.tight_layout()

# 8 · İş sorusu: Kafe çalma listesi kabul edilebilir enerji aralığı (0.30-0.85)
actual_out = ((y_test < 0.30) | (y_test > 0.85)).astype(int)
print('\n8   out-of-spec songs in test set (energy outside 0.30-0.85):', actual_out.sum())

for low, high in [(0.30, 0.85), (0.35, 0.80), (0.40, 0.75)]:
    warn = ((pred < low) | (pred > high)).astype(int)
    tn, fp, fn, tp = confusion_matrix(actual_out, warn, labels=[0, 1]).ravel()
    print(f'    warn if prediction outside {low:.2f}-{high:.2f}: TP {tp:4d} FP {fp:4d} FN {fn:4d}'
          f' | recall {tp / max(tp + fn, 1):.2f} | precision {tp / max(tp + fp, 1):.2f}')

print('    range of predictions:', round(pred.min(), 3), '-', round(pred.max(), 3))

# İki ayrı pencereyi birlikte göster
plt.show()

# İlk 20 satır (tablo hakkında fikir sahibi olunsun diye koydum)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

df = pd.read_csv("dataset.csv", index_col=0)
print('\n')
print('=' * 400)
print('TABLE (FIRST 20 ROWS)')
print('=' * 400)
print('\n', df.head(21))
i=0
while i < 3:
    print('.')
    i = i + 1
print('=' * 400)