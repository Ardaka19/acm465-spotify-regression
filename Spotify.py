# =====================================================================
# ACM 465 · Assignment 2
# İki Aşamalı Spotify Regresyon Analizi:
#   Bölüm A: Popülerlik Tahmini (Müziğin tek bir matematiği var mı?)
#   Bölüm B: Enerji Tahmini (Kafe/Mağaza Otomatik Çalma Listesi Kontrolü)
# Veri seti: dataset.csv (Spotify Tracks Dataset)
# =====================================================================

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import confusion_matrix, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

RANDOM_STATE = 17
SAMPLE_SIZE = 10_000
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset.csv"
IMAGES_DIR = BASE_DIR / "images"


def report(name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"    {name:36s} RMSE {rmse:6.3f} | MAE {mae:6.3f} | R2 {r2:6.3f}")


def load_data():
    raw_df = pd.read_csv(DATA_PATH, index_col=0)
    unique_df = raw_df.drop_duplicates(subset="track_id").reset_index(drop=True)
    df = unique_df.sample(n=SAMPLE_SIZE, random_state=RANDOM_STATE).reset_index(drop=True)

    print("=" * 100)
    print(
        f"VERİ ÖZETİ / DATASET SUMMARY: {len(raw_df):,} ham satır -> "
        f"{len(unique_df):,} benzersiz şarkı ({raw_df['track_genre'].nunique()} tür) -> "
        f"{len(df):,} örneklem kullanıldı"
    )
    print("=" * 100)
    return df


def run_part_a_popularity(df):
    # =====================================================================
    # BÖLÜM A · PROJE 1: POPÜLERLİK TAHMİNİ VE SES PROFİLİ ANALİZİ
    # Amaç: Ses özelliklerinden popülerlik tahmin etmenin sınırlarını ve
    # popüler şarkıların ortalama tempo/gürültü profilini göstermek.
    # =====================================================================
    print("\n" + "=" * 100)
    print(
        "A: POPÜLERLİK TAHMİNİ (MÜZİĞİN TEK BİR MATEMATİĞİ VAR MI?) / "
        "POPULARITY PREDICTION"
    )
    print("=" * 100)

    pop_features = [
        "energy", "duration_ms", "danceability", "key", "loudness",
        "mode", "speechiness", "acousticness", "instrumentalness",
        "liveness", "valence", "tempo", "time_signature",
    ]
    X_p, y_p = df[pop_features], df["popularity"]

    Xp_train, Xp_test, yp_train, yp_test = train_test_split(
        X_p, y_p, test_size=0.25, random_state=RANDOM_STATE
    )
    p_medians = Xp_train.median()
    Xp_train = Xp_train.fillna(p_medians)
    Xp_test = Xp_test.fillna(p_medians)

    zero_count = int((y_p == 0).sum())
    print(
        f"\nA1  Popülerlik veri bölmesi / Popularity Data Split: "
        f"{len(yp_train)} eğitim | {len(yp_test)} test "
        f"(popularity == 0: {zero_count} / {len(y_p)}, %{100 * zero_count / len(y_p):.1f})"
    )
    report("Baseline (training mean)", yp_test, np.full(len(yp_test), yp_train.mean()))

    lin_p = LinearRegression().fit(Xp_train, yp_train)
    report("Linear regression (popularity)", yp_test, lin_p.predict(Xp_test))

    rf_p = RandomForestRegressor(
        n_estimators=200, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=-1
    ).fit(Xp_train, yp_train)
    pred_p = rf_p.predict(Xp_test)
    report("Random forest (popularity)", yp_test, pred_p)

    # Popüler (popularity >= 60) vs. Düşük Popülerlikli (< 30) şarkıların ortalama ses profili
    profile_cols = ["tempo", "loudness", "energy", "danceability", "valence", "acousticness"]
    high_pop = df[df["popularity"] >= 60][profile_cols].mean()
    low_pop = df[df["popularity"] < 30][profile_cols].mean()
    profile_table = pd.DataFrame({
        "Popüler (>=60)": high_pop,
        "Düşük (<30)": low_pop,
        "Fark": high_pop - low_pop,
    }).round(3)

    print("\nA2  Popüler vs. Düşük Popülerlikli Şarkıların Ortalama Ses Profili:")
    print(profile_table)

    # Yeni çıkacak örnek bir şarkı için popülerlik tahmini
    yeni_sarki = pd.DataFrame([{
        "energy": 0.78, "duration_ms": 205000, "danceability": 0.68, "key": 5,
        "loudness": -5.2, "mode": 1, "speechiness": 0.05, "acousticness": 0.12,
        "instrumentalness": 0.00, "liveness": 0.14, "valence": 0.62,
        "tempo": 124.0, "time_signature": 4,
    }])
    print(
        f"\nA3  Örnek yeni şarkı tahmini popülerliği / "
        f"Predicted Popularity: {rf_p.predict(yeni_sarki)[0]:.1f} / 100"
    )

    # Grafik 1: Popülerlik Tahmini Saçılım ve Hata Grafiği
    res_p = yp_test.to_numpy() - pred_p
    fig1, ax1 = plt.subplots(1, 2, figsize=(11, 4))
    fig1.suptitle("Bölüm A: Popülerlik Tahmini (Zayıf İlişki / Yüksek Sapma)", fontsize=12)
    ax1[0].scatter(yp_test, pred_p, s=8, alpha=0.4, color="#64748b")
    ax1[0].plot([0, 100], [0, 100], "k--", lw=1)
    ax1[0].set_xlabel("Actual popularity")
    ax1[0].set_ylabel("Predicted popularity")
    ax1[0].set_title("Random forest: actual vs predicted")

    ax1[1].hist(res_p, bins=30, color="#64748b", edgecolor="white")
    ax1[1].set_xlabel("Residual (actual - predicted)")
    ax1[1].set_title("Residuals (actual - predicted)")
    plt.tight_layout()

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    fig1.savefig(IMAGES_DIR / "popularity_results.png", dpi=150, bbox_inches="tight")


def run_part_b_energy(df):
    # =====================================================================
    # BÖLÜM B · PROJE 2: ENERJİ TAHMİNİ VE KAFE ÇALMA LİSTESİ KONTROLÜ
    # (week09_regression_TR.py ile birebir 8 bölümlük ödev yapısı)
    # =====================================================================
    print("\n" + "=" * 100)
    print(
        "B: ENERJİ TAHMİNİ — KAFE/MAĞAZA OTOMATİK ÇALMA LİSTESİ KONTROLÜ / "
        "ENERGY PREDICTION — CAFE PLAYLIST CONTROL"
    )
    print("=" * 100)

    # 1 · Veri, özellikler, hedef, rastgele bölme
    # Not: Yeni şarkılarda bilinmeyeceği ve fiziksel ses özelliği olmadığı için
    # 'popularity' girdi listesinden çıkarıldı; yalnızca 12 sayısal ses özelliği kullanıldı.
    features = [
        "duration_ms", "danceability", "key", "loudness",
        "mode", "speechiness", "acousticness", "instrumentalness",
        "liveness", "valence", "tempo", "time_signature",
    ]
    X, y = df[features], df["energy"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE
    )
    medians = X_train.median()
    X_train = X_train.fillna(medians)
    X_test = X_test.fillna(medians)

    print(
        f"\n1   train {len(y_train)} | test {len(y_test)} "
        f"| mean train {y_train.mean():.3f} | mean test {y_test.mean():.3f}"
    )

    # 2 · Temel model (baseline)
    print("\n2   TEST results")
    report("Baseline (training mean)", y_test, np.full(len(y_test), y_train.mean()))

    # 3 · Çoklu doğrusal regresyon
    lin_all = LinearRegression().fit(X_train, y_train)
    report(f"Linear regression, {len(features)} features", y_test, lin_all.predict(X_test))
    report("  same model on TRAIN", y_train, lin_all.predict(X_train))

    # 4 · Çoklu doğrusal bağlantı (Multicollinearity, |r| > 0.90)
    corr = X_train.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    drop = [c for c in upper.columns if (upper[c] > 0.90).any()]
    keep = [f for f in features if f not in drop]

    print(
        f"\n4   features dropped (|r| > 0.90 with an earlier one): "
        f"{len(drop)} | kept: {len(keep)}"
    )
    lin = LinearRegression().fit(X_train[keep], y_train)
    report(f"Linear regression, {len(keep)} features", y_test, lin.predict(X_test[keep]))

    sc = StandardScaler().fit(X_train[keep])
    coef = pd.Series(
        LinearRegression().fit(sc.transform(X_train[keep]), y_train).coef_,
        index=keep,
    )
    print(
        "    largest standardized coefficients:",
        coef.sort_values(key=abs, ascending=False).head(5).round(3).to_dict(),
    )

    # Grafik: Eğitim Seti Korelasyon Matrisi (Enerji + 12 Fiziksel Özellik, n = 7,500)
    corr_order = [
        "energy", "loudness", "acousticness", "valence", "danceability",
        "instrumentalness", "speechiness", "liveness", "tempo",
        "duration_ms", "key", "mode", "time_signature",
    ]
    corr_labels = [
        "energy (target)", "loudness", "acousticness", "valence", "danceability",
        "instrumental", "speechiness", "liveness", "tempo",
        "duration_ms", "key", "mode", "time_sig",
    ]
    full_corr = pd.concat([y_train.rename("energy"), X_train], axis=1).corr()
    full_corr = full_corr.loc[corr_order, corr_order]

    fig_corr, ax_corr = plt.subplots(figsize=(9.5, 7.8))
    im = ax_corr.imshow(full_corr.to_numpy(), cmap="RdYlGn", vmin=-1.0, vmax=1.0)

    n_cols = len(corr_order)
    ax_corr.set_xticks(np.arange(n_cols))
    ax_corr.set_yticks(np.arange(n_cols))
    ax_corr.set_xticklabels(corr_labels, rotation=42, ha="right", fontsize=9.5)
    ax_corr.set_yticklabels(corr_labels, fontsize=9.5)
    ax_corr.get_xticklabels()[0].set_color("#15803d")
    ax_corr.get_xticklabels()[0].set_fontweight("bold")
    ax_corr.get_yticklabels()[0].set_color("#15803d")
    ax_corr.get_yticklabels()[0].set_fontweight("bold")

    ax_corr.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax_corr.set_yticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax_corr.grid(which="minor", color="white", linestyle="-", linewidth=1.4)
    ax_corr.tick_params(which="minor", bottom=False, left=False)

    ax_corr.axhline(0.5, color="#15803d", linewidth=2.2)
    ax_corr.axvline(0.5, color="#15803d", linewidth=2.2)

    vals = full_corr.to_numpy()
    for i in range(n_cols):
        for j in range(n_cols):
            val = vals[i, j]
            text_color = "white" if abs(val) >= 0.55 else "#0f172a"
            weight = "bold" if (i == 0 or j == 0) and (abs(val) >= 0.24 or i == j) else "normal"
            ax_corr.text(
                j, i, f"{val:.2f}",
                ha="center", va="center",
                color=text_color, fontsize=8.5, fontweight=weight,
            )

    cbar = fig_corr.colorbar(im, ax=ax_corr, fraction=0.046, pad=0.03)
    cbar.set_label("Pearson Correlation (r)", fontsize=10, color="#1e293b")

    ax_corr.set_title(
        f"Bölüm B: Eğitim Seti Korelasyon Matrisi (n = {len(y_train):,} · Enerji + {len(features)} Fiziksel Özellik)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
        color="#0f172a",
    )
    plt.tight_layout()

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    fig_corr.savefig(IMAGES_DIR / "correlation_matrix.png", dpi=150, bbox_inches="tight")

    # 5 · Ağaçlar ve ormanlar
    print("\n5   Trees and random forest")
    tree3 = DecisionTreeRegressor(max_depth=3, random_state=RANDOM_STATE).fit(X_train, y_train)
    report("Decision tree, depth 3", y_test, tree3.predict(X_test))

    tree = DecisionTreeRegressor(random_state=RANDOM_STATE).fit(X_train, y_train)
    report("Decision tree, no limit", y_test, tree.predict(X_test))
    report("  same tree on TRAIN", y_train, tree.predict(X_train))

    forest = RandomForestRegressor(
        n_estimators=200, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=-1
    ).fit(X_train, y_train)
    pred = forest.predict(X_test)
    report(f"Random forest, {len(features)} features", y_test, pred)
    report("  same forest on TRAIN", y_train, forest.predict(X_train))

    imp = pd.Series(forest.feature_importances_, index=features).sort_values(ascending=False)
    print("    most important features:", imp.head(5).round(3).to_dict())

    # 6 · 5-fold çapraz doğrulama (KFold, Pipeline ile veri sızıntısız)
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    print("\n6   5-fold cross-validation (KFold), RMSE per fold")

    base = [
        np.sqrt(((y.iloc[te] - y.iloc[tr].mean()) ** 2).mean())
        for tr, te in kf.split(X)
    ]
    print(f"    {'Baseline':24s}", np.round(base, 3), "| mean", round(float(np.mean(base)), 3))

    cv_specs = [
        (f"Linear, {len(keep)} features", LinearRegression(), keep),
        ("Tree, depth 3", DecisionTreeRegressor(max_depth=3, random_state=RANDOM_STATE), features),
        (
            "Random forest",
            RandomForestRegressor(
                n_estimators=200, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=-1
            ),
            features,
        ),
    ]
    for name, model, cols in cv_specs:
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", model),
        ])
        s = -cross_val_score(pipe, X[cols], y, cv=kf, scoring="neg_root_mean_squared_error")
        print(f"    {name:24s}", np.round(s, 3), "| mean", round(float(s.mean()), 3))

    # 7 · Hata yorumu (En iyi model: Random Forest)
    res = y_test.to_numpy() - pred
    print(
        f"\n7   mean residual {res.mean():.4f} | "
        f"songs missed by more than 0.20: {int((np.abs(res) > 0.20).sum())}"
    )

    # Grafik 2: Enerji Tahmini Saçılım ve Hata Grafiği
    fig2, ax2 = plt.subplots(1, 2, figsize=(11, 4))
    fig2.suptitle("Bölüm B: Enerji Tahmini — Kafe Çalma Listesi Kalite Kontrolü", fontsize=12)
    ax2[0].scatter(y_test, pred, s=8, alpha=0.4, color="#15803d")
    ax2[0].plot([0, 1], [0, 1], "k--", lw=1)
    ax2[0].set_xlabel("Actual energy")
    ax2[0].set_ylabel("Predicted energy")
    ax2[0].set_title("Random forest: actual vs predicted")

    ax2[1].hist(res, bins=30, color="#15803d", edgecolor="white")
    ax2[1].set_xlabel("Residual (actual - predicted)")
    ax2[1].set_title("Residuals (actual - predicted)")
    plt.tight_layout()

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    fig2.savefig(IMAGES_DIR / "energy_results.png", dpi=150, bbox_inches="tight")

    # 8 · İş sorusu: Kafe çalma listesi kabul edilebilir enerji aralığı (0.30-0.85)
    # Gerekçe: 0.30 altı fazla sakin/uyutucu, 0.85 üstü gündüz kafe ortamı için fazla serttir.
    actual_out = ((y_test < 0.30) | (y_test > 0.85)).astype(int)
    print("\n8   out-of-spec songs in test set (energy outside 0.30-0.85):", int(actual_out.sum()))

    for low, high in [(0.30, 0.85), (0.35, 0.80), (0.40, 0.75)]:
        warn = ((pred < low) | (pred > high)).astype(int)
        tn, fp, fn, tp = confusion_matrix(actual_out, warn, labels=[0, 1]).ravel()
        recall = tp / max(tp + fn, 1)
        precision = tp / max(tp + fp, 1)
        print(
            f"    warn if prediction outside {low:.2f}-{high:.2f}: "
            f"TP {tp:4d} FP {fp:4d} FN {fn:4d} | recall {recall:.2f} | precision {precision:.2f}"
        )

    print(f"    range of predictions: {pred.min():.3f} - {pred.max():.3f}")


def main():
    parser = argparse.ArgumentParser(description="ACM 465 Assignment 2 - Spotify Regression")
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Grafikleri yalnızca images/ klasörüne kaydet, pencere açma.",
    )
    args = parser.parse_args()

    df = load_data()
    run_part_a_popularity(df)
    run_part_b_energy(df)

    if not args.no_show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
