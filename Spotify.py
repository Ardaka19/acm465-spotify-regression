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
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import confusion_matrix, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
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
    print(f"    {name:40s} RMSE {rmse:6.3f} | MAE {mae:6.3f} | R2 {r2:6.3f}")
    return rmse, mae, r2


def load_data(data_path=DATA_PATH, sample_size=SAMPLE_SIZE, random_state=RANDOM_STATE):
    raw_df = pd.read_csv(data_path, index_col=0)
    raw_count = len(raw_df)
    n_genres = raw_df["track_genre"].nunique()

    unique_df = raw_df.drop_duplicates(subset="track_id").reset_index(drop=True)
    unique_count = len(unique_df)

    # Boolean 'explicit' sütununu sayısal 0/1 formatına çevir
    unique_df["explicit"] = unique_df["explicit"].astype(int)

    if sample_size is not None and sample_size < unique_count:
        df = unique_df.sample(n=sample_size, random_state=random_state).reset_index(drop=True)
    else:
        df = unique_df

    print("=" * 100)
    print(
        f"VERİ ÖZETİ / DATASET SUMMARY: {raw_count:,} ham satır -> "
        f"{unique_count:,} benzersiz şarkı ({n_genres} tür) -> "
        f"{len(df):,} örneklem kullanıldı"
    )
    print("=" * 100)
    return df, raw_df


def build_preprocessor(num_cols, cat_cols, scale_numeric=False):
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            ("cat", Pipeline(cat_steps), cat_cols),
        ]
    )


def aggregate_feature_importances(pipeline, num_cols, cat_cols):
    """One-hot kodlanmış özelliklerin önem değerlerini orijinal sütun bazında toplar."""
    prep = pipeline.named_steps["prep"]
    model = pipeline.named_steps["model"]
    importances = model.feature_importances_

    grouped = {}
    idx = 0
    for col in num_cols:
        grouped[col] = float(importances[idx])
        idx += 1

    ohe = prep.named_transformers_["cat"].named_steps["onehot"]
    for col, categories in zip(cat_cols, ohe.categories_):
        width = len(categories)
        grouped[col] = float(importances[idx : idx + width].sum())
        idx += width

    return pd.Series(grouped).sort_values(ascending=False)


def run_part_a_popularity(df, save_dir=IMAGES_DIR):
    print("\n" + "=" * 100)
    print(
        "A: POPÜLERLİK TAHMİNİ (MÜZİĞİN TEK BİR MATEMATİĞİ VAR MI?) / "
        "POPULARITY PREDICTION"
    )
    print("=" * 100)

    num_features = [
        "energy", "duration_ms", "danceability", "loudness", "mode",
        "explicit", "speechiness", "acousticness", "instrumentalness",
        "liveness", "valence", "tempo",
    ]
    cat_features = ["key", "time_signature", "track_genre"]
    pop_features = num_features + cat_features

    X_p, y_p = df[pop_features], df["popularity"]
    Xp_train, Xp_test, yp_train, yp_test = train_test_split(
        X_p, y_p, test_size=0.25, random_state=RANDOM_STATE
    )

    zero_count = int((y_p == 0).sum())
    print(
        f"\nA1  Popülerlik veri bölmesi / Data Split: {len(yp_train)} eğitim | "
        f"{len(yp_test)} test (popularity == 0: {zero_count} / {len(y_p)}, %{100 * zero_count / len(y_p):.1f})"
    )
    report("Baseline (training mean)", yp_test, np.full(len(yp_test), yp_train.mean()))

    lin_pipe = Pipeline([
        ("prep", build_preprocessor(num_features, cat_features, scale_numeric=True)),
        ("model", Ridge(alpha=1.0)),
    ]).fit(Xp_train, yp_train)
    report("Ridge regression (audio + genre)", yp_test, lin_pipe.predict(Xp_test))

    rf_pipe = Pipeline([
        ("prep", build_preprocessor(num_features, cat_features)),
        ("model", RandomForestRegressor(
            n_estimators=200, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=-1
        )),
    ]).fit(Xp_train, yp_train)
    pred_rf_p = rf_pipe.predict(Xp_test)
    report("Random forest (audio + genre)", yp_test, pred_rf_p)
    report("  same model on TRAIN", yp_train, rf_pipe.predict(Xp_train))

    hgb_pipe = Pipeline([
        ("prep", build_preprocessor(num_features, cat_features)),
        ("model", HistGradientBoostingRegressor(random_state=RANDOM_STATE)),
    ]).fit(Xp_train, yp_train)
    pred_hgb_p = np.clip(hgb_pipe.predict(Xp_test), 0.0, 100.0)
    report("HistGradientBoosting (audio + genre)", yp_test, pred_hgb_p)

    # Sıfır popülerlik yığılması (zero-inflation) duyarlılık testi
    nonzero_df = df[df["popularity"] > 0]
    X_nz, y_nz = nonzero_df[pop_features], nonzero_df["popularity"]
    Xnz_tr, Xnz_te, ynz_tr, ynz_te = train_test_split(
        X_nz, y_nz, test_size=0.25, random_state=RANDOM_STATE
    )
    rf_nz = Pipeline([
        ("prep", build_preprocessor(num_features, cat_features)),
        ("model", RandomForestRegressor(
            n_estimators=200, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=-1
        )),
    ]).fit(Xnz_tr, ynz_tr)
    report("Random forest (popularity > 0 only)", ynz_te, rf_nz.predict(Xnz_te))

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
        "energy": 0.78, "duration_ms": 205000, "danceability": 0.68,
        "loudness": -5.2, "mode": 1, "explicit": 0, "speechiness": 0.05,
        "acousticness": 0.12, "instrumentalness": 0.00, "liveness": 0.14,
        "valence": 0.62, "tempo": 124.0, "key": 5, "time_signature": 4,
        "track_genre": "pop",
    }])
    print(
        f"\nA3  Örnek yeni şarkı tahmini popülerliği (RF): "
        f"{rf_pipe.predict(yeni_sarki)[0]:.1f} / 100 | "
        f"(HGB): {hgb_pipe.predict(yeni_sarki)[0]:.1f} / 100"
    )

    # Grafik 1: Popülerlik Tahmini Saçılım ve Hata Grafiği (en iyi model: HGB/RF)
    best_pred_p = pred_hgb_p if r2_score(yp_test, pred_hgb_p) > r2_score(yp_test, pred_rf_p) else pred_rf_p
    best_label_p = "HistGradientBoosting" if best_pred_p is pred_hgb_p else "Random Forest"
    res_p = yp_test.to_numpy() - best_pred_p

    fig1, ax1 = plt.subplots(1, 2, figsize=(11, 4))
    fig1.suptitle("Bölüm A: Popülerlik Tahmini (Ses Özellikleri + Tür)", fontsize=12)
    ax1[0].scatter(yp_test, best_pred_p, s=8, alpha=0.4, color="#64748b")
    ax1[0].plot([0, 100], [0, 100], "k--", lw=1)
    ax1[0].set_xlabel("Actual popularity")
    ax1[0].set_ylabel("Predicted popularity")
    ax1[0].set_title(f"{best_label_p}: actual vs predicted")

    ax1[1].hist(res_p, bins=30, color="#64748b", edgecolor="white")
    ax1[1].set_xlabel("Residual (actual - predicted)")
    ax1[1].set_title("Residuals (actual - predicted)")
    plt.tight_layout()

    save_dir.mkdir(parents=True, exist_ok=True)
    fig1.savefig(save_dir / "popularity_results.png", dpi=150, bbox_inches="tight")
    return fig1


def run_part_b_energy(df, save_dir=IMAGES_DIR):
    print("\n" + "=" * 100)
    print(
        "B: ENERJİ TAHMİNİ — KAFE/MAĞAZA OTOMATİK ÇALMA LİSTESİ KONTROLÜ / "
        "ENERGY PREDICTION — CAFE PLAYLIST CONTROL"
    )
    print("=" * 100)

    # 1 · Veri, özellikler, hedef, rastgele bölme
    # Not: 'popularity' yeni şarkılar için bilinmeyeceğinden ve fiziksel ses özelliği
    # olmadığından girdi listesinden çıkarıldı; 'explicit' ve 'track_genre' eklendi.
    num_features = [
        "duration_ms", "danceability", "loudness", "mode", "explicit",
        "speechiness", "acousticness", "instrumentalness",
        "liveness", "valence", "tempo",
    ]
    cat_features = ["key", "time_signature", "track_genre"]
    features = num_features + cat_features

    X, y = df[features], df["energy"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE
    )

    print(
        f"\n1   train {len(y_train)} | test {len(y_test)} "
        f"| mean train {y_train.mean():.3f} | mean test {y_test.mean():.3f}"
    )

    # 2 · Temel model (baseline)
    print("\n2   TEST results")
    report("Baseline (training mean)", y_test, np.full(len(y_test), y_train.mean()))

    # 3 · Çoklu doğrusal regresyon (Ridge: one-hot kodlamada sayısal kararlılık için)
    lin_all = Pipeline([
        ("prep", build_preprocessor(num_features, cat_features, scale_numeric=True)),
        ("model", Ridge(alpha=1.0)),
    ]).fit(X_train, y_train)
    report(f"Ridge regression ({len(features)} features)", y_test, lin_all.predict(X_test))
    report("  same model on TRAIN", y_train, lin_all.predict(X_train))

    # 4 · Çoklu doğrusal bağlantı (Multicollinearity — sayısal ses özellikleri üzerinde)
    num_train = X_train[num_features].fillna(X_train[num_features].median())
    num_test = X_test[num_features].fillna(X_train[num_features].median())

    corr = num_train.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    max_pair_r = upper.max().max()
    drop = [c for c in upper.columns if (upper[c] > 0.80).any()]
    keep_num = [f for f in num_features if f not in drop]

    print(
        f"\n4   numeric features dropped (|r| > 0.80): {len(drop)} "
        f"| kept: {len(keep_num)} | max pairwise |r|: {max_pair_r:.3f}"
    )
    lin_num = LinearRegression().fit(num_train[keep_num], y_train)
    report(f"Linear regression ({len(keep_num)} numeric)", y_test, lin_num.predict(num_test[keep_num]))

    sc = StandardScaler().fit(num_train[keep_num])
    coef = pd.Series(
        LinearRegression().fit(sc.transform(num_train[keep_num]), y_train).coef_,
        index=keep_num,
    )
    print(
        "    largest standardized coefficients (numeric):",
        coef.sort_values(key=abs, ascending=False).head(5).round(3).to_dict(),
    )

    # 5 · Ağaçlar, Random Forest ve HistGradientBoosting
    print("\n5   Tree & Ensemble models")
    tree3 = Pipeline([
        ("prep", build_preprocessor(num_features, cat_features)),
        ("model", DecisionTreeRegressor(max_depth=3, random_state=RANDOM_STATE)),
    ]).fit(X_train, y_train)
    report("Decision tree, depth 3", y_test, tree3.predict(X_test))

    tree_full = Pipeline([
        ("prep", build_preprocessor(num_features, cat_features)),
        ("model", DecisionTreeRegressor(random_state=RANDOM_STATE)),
    ]).fit(X_train, y_train)
    report("Decision tree, no limit", y_test, tree_full.predict(X_test))
    report("  same tree on TRAIN", y_train, tree_full.predict(X_train))

    forest = Pipeline([
        ("prep", build_preprocessor(num_features, cat_features)),
        ("model", RandomForestRegressor(
            n_estimators=200, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=-1
        )),
    ]).fit(X_train, y_train)
    pred_rf = forest.predict(X_test)
    report("Random forest (200 trees)", y_test, pred_rf)
    report("  same forest on TRAIN", y_train, forest.predict(X_train))

    imp = aggregate_feature_importances(forest, num_features, cat_features)
    print("    most important features (RF):", imp.head(5).round(3).to_dict())

    hgb = Pipeline([
        ("prep", build_preprocessor(num_features, cat_features)),
        ("model", HistGradientBoostingRegressor(random_state=RANDOM_STATE)),
    ]).fit(X_train, y_train)
    pred_hgb = np.clip(hgb.predict(X_test), 0.0, 1.0)
    report("HistGradientBoosting", y_test, pred_hgb)
    report("  same HGB on TRAIN", y_train, np.clip(hgb.predict(X_train), 0.0, 1.0))

    # 6 · Sızıntısız 5-fold çapraz doğrulama (KFold + Pipeline)
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    print("\n6   5-fold cross-validation (leakage-free Pipeline), RMSE per fold")

    base_scores = [
        np.sqrt(((y.iloc[te] - y.iloc[tr].mean()) ** 2).mean())
        for tr, te in kf.split(X)
    ]
    print(f"    {'Baseline':28s}", np.round(base_scores, 3), "| mean", round(float(np.mean(base_scores)), 3))

    cv_models = [
        (
            "Ridge (audio + genre)",
            Pipeline([
                ("prep", build_preprocessor(num_features, cat_features, scale_numeric=True)),
                ("model", Ridge(alpha=1.0)),
            ]),
        ),
        (
            "Tree, depth 3",
            Pipeline([
                ("prep", build_preprocessor(num_features, cat_features)),
                ("model", DecisionTreeRegressor(max_depth=3, random_state=RANDOM_STATE)),
            ]),
        ),
        (
            "Random forest (200 trees)",
            Pipeline([
                ("prep", build_preprocessor(num_features, cat_features)),
                ("model", RandomForestRegressor(
                    n_estimators=200, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=-1
                )),
            ]),
        ),
        (
            "HistGradientBoosting",
            Pipeline([
                ("prep", build_preprocessor(num_features, cat_features)),
                ("model", HistGradientBoostingRegressor(random_state=RANDOM_STATE)),
            ]),
        ),
    ]

    cv_means = {}
    for name, pipe in cv_models:
        scores = -cross_val_score(pipe, X, y, cv=kf, scoring="neg_root_mean_squared_error")
        cv_means[name] = float(scores.mean())
        print(f"    {name:28s}", np.round(scores, 3), "| mean", round(float(scores.mean()), 3))

    # En iyi modeli CV ortalama RMSE'sine göre seç (RF vs HGB)
    if cv_means["HistGradientBoosting"] < cv_means["Random forest (200 trees)"]:
        best_name, pred = "HistGradientBoosting", pred_hgb
    else:
        best_name, pred = "Random forest", pred_rf

    # 7 · Hata yorumu ve tür bazlı hata analizi
    res = y_test.to_numpy() - pred
    large_miss_mask = np.abs(res) > 0.20
    print(
        f"\n7   Error analysis ({best_name}): mean residual {res.mean():.4f} "
        f"| songs missed by > 0.20: {int(large_miss_mask.sum())} / {len(y_test)}"
    )
    missed_genres = X_test.loc[large_miss_mask, "track_genre"].value_counts().head(5)
    print("    top genres among large misses (>0.20):", missed_genres.to_dict())

    # Grafik 2: Enerji Tahmini Saçılım ve Hata Grafiği
    fig2, ax2 = plt.subplots(1, 2, figsize=(11, 4))
    fig2.suptitle("Bölüm B: Enerji Tahmini — Kafe Çalma Listesi Kalite Kontrolü", fontsize=12)
    ax2[0].scatter(y_test, pred, s=8, alpha=0.4, color="#15803d")
    ax2[0].plot([0, 1], [0, 1], "k--", lw=1)
    ax2[0].set_xlabel("Actual energy")
    ax2[0].set_ylabel("Predicted energy")
    ax2[0].set_title(f"{best_name}: actual vs predicted")

    ax2[1].hist(res, bins=30, color="#15803d", edgecolor="white")
    ax2[1].set_xlabel("Residual (actual - predicted)")
    ax2[1].set_title("Residuals (actual - predicted)")
    plt.tight_layout()

    save_dir.mkdir(parents=True, exist_ok=True)
    fig2.savefig(save_dir / "energy_results.png", dpi=150, bbox_inches="tight")

    # 8 · İş sorusu: Kafe çalma listesi kabul edilebilir enerji aralığı (0.30-0.85)
    actual_out = ((y_test < 0.30) | (y_test > 0.85)).astype(int)
    print(f"\n8   out-of-spec songs in test set (energy outside 0.30-0.85): {int(actual_out.sum())}")

    for low, high in [(0.30, 0.85), (0.35, 0.80), (0.40, 0.75)]:
        warn = ((pred < low) | (pred > high)).astype(int)
        tn, fp, fn, tp = confusion_matrix(actual_out, warn, labels=[0, 1]).ravel()
        recall = tp / max(tp + fn, 1)
        precision = tp / max(tp + fp, 1)
        print(
            f"    [Regression] warn outside {low:.2f}-{high:.2f}: "
            f"TP {tp:4d} FP {fp:4d} FN {fn:4d} | recall {recall:.2f} | precision {precision:.2f}"
        )

    # Karşılaştırma: Doğrudan ikili sınıflandırma (RandomForestClassifier)
    y_train_out = ((y_train < 0.30) | (y_train > 0.85)).astype(int)
    clf = Pipeline([
        ("prep", build_preprocessor(num_features, cat_features)),
        ("model", RandomForestClassifier(
            n_estimators=200, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=-1
        )),
    ]).fit(X_train, y_train_out)
    out_probs = clf.predict_proba(X_test)[:, 1]
    for thresh in [0.50, 0.35, 0.25]:
        warn_clf = (out_probs >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(actual_out, warn_clf, labels=[0, 1]).ravel()
        recall = tp / max(tp + fn, 1)
        precision = tp / max(tp + fp, 1)
        print(
            f"    [Classifier] warn if P(out) >= {thresh:.2f}: "
            f"TP {tp:4d} FP {fp:4d} FN {fn:4d} | recall {recall:.2f} | precision {precision:.2f}"
        )

    print(f"    range of regression predictions: {pred.min():.3f} - {pred.max():.3f}")
    return fig2


def main():
    parser = argparse.ArgumentParser(description="ACM 465 Spotify Regression Analysis")
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Grafikleri yalnızca images/ klasörüne kaydet, pencere açma.",
    )
    args = parser.parse_args()

    df, raw_df = load_data()

    pd.set_option("display.max_columns", 10)
    pd.set_option("display.width", 120)
    print("\nVERİ SETİNDEN İLK 5 SATIR / DATASET PREVIEW (FIRST 5 ROWS):")
    print(raw_df.head(5))

    run_part_a_popularity(df)
    run_part_b_energy(df)

    if not args.no_show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
