# stage_a_core.py
# -*- coding: utf-8 -*-
"""
Stage-A: Stability Selection + Knockoff + Co-expression Graph
- preprocess.py içindeki preprocess_microarray fonksiyonunu kullanır
- Ön-işleme -> Stage-A -> Stage-B için dosyalar çıktı

Gereken paketler:
    pip install numpy pandas lightgbm shap scikit-learn knockpy networkx python-louvain tqdm

Not:
- preprocess.py içinde LabelEncoder entegrasyonu olduğundan y zaten sayısal dönecektir.
- y yine de string ise LabelEncoder ile encode edilir (ek güvenlik).
"""

import os
import json
import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Optional
from tqdm import tqdm

import lightgbm as lgb
import shap

from sklearn.utils import resample
from sklearn.covariance import GraphicalLassoCV
from sklearn.preprocessing import LabelEncoder

import networkx as nx
import community as community_louvain  # python-louvain

# Knockoff
from knockpy.knockoffs import GaussianKnockoff
from knockpy import knockoff_stats

# -------------------------
# 1) Stability Selection
# -------------------------

def stability_selection_treeshap(
    X: pd.DataFrame,
    y: pd.Series,
    B: int = 200,
    top_frac_each_boot: float = 0.1,
    max_samples_per_boot: Optional[int] = None,
    random_state: int = 42,
    lgb_params: Optional[Dict] = None,
    shap_sample_rows: int = 512
) -> Tuple[pd.Series, pd.Series]:
    """
    Bootstrap + LightGBM + TreeSHAP ile Stability Selection.
    Her bootstrap turunda en önemli top_frac_each_boot özellik 'seçilmiş' sayılır.
    Döndürür:
      - pi_hat: her gen için seçilme olasılığı (0..1)
      - mean_importance: SHAP mutlak değer ortalamalarına dayalı ortalama önem
    """
    rng = np.random.RandomState(random_state)
    features = X.columns.to_list()
    p = X.shape[1]
    select_counts = pd.Series(0, index=features, dtype=float)
    imp_accum = pd.Series(0.0, index=features, dtype=float)

    if lgb_params is None:
        lgb_params = dict(
            n_estimators=200,
            max_depth=-1,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=random_state,
            n_jobs=-1
        )

    for b in tqdm(range(B), desc="StabilitySelection-Bootstrap"):
        # Bootstrap örnekleme
        if max_samples_per_boot is None:
            Xb, yb = resample(X, y, replace=True, random_state=rng.randint(0, 10**6))
        else:
            Xb, yb = resample(
                X, y, replace=True, n_samples=min(max_samples_per_boot, len(X)),
                random_state=rng.randint(0, 10**6)
            )

        # LightGBM eğit
        clf = lgb.LGBMClassifier(**lgb_params)
        clf.fit(Xb, yb)

        # TreeSHAP (hafıza için sınırlı örnekle)
        if len(Xb) > shap_sample_rows:
            X_shap = Xb.sample(shap_sample_rows, random_state=rng)
        else:
            X_shap = Xb

        explainer = shap.TreeExplainer(clf, feature_perturbation="tree_path_dependent")
        sv = explainer.shap_values(X_shap, check_additivity=False)
        if isinstance(sv, list):  # multiclass
            abs_means = np.mean([np.abs(s).mean(axis=0) for s in sv], axis=0)
        else:
            abs_means = np.abs(sv).mean(axis=0)

        imp_series = pd.Series(abs_means, index=features)
        imp_accum += imp_series

        # Bu turda en önemli ilk %top_frac seçildi
        k_b = max(1, int(np.ceil(top_frac_each_boot * p)))
        top_idx = imp_series.sort_values(ascending=False).index[:k_b]
        select_counts[top_idx] += 1

    pi_hat = select_counts / B
    mean_importance = imp_accum / B
    return pi_hat.sort_values(ascending=False), mean_importance.sort_values(ascending=False)

# -------------------------
# 2) Model-X Knockoff (FDR)
# -------------------------

def make_gaussian_knockoffs(X: pd.DataFrame, method: str = "equi", shrink: float = 0.0) -> Tuple[np.ndarray, GaussianKnockoff]:
    """
    Gaussian (second-order) knockoff üretimi.
    X: (n x p) z-score'lanmış olmalı.
    method: 'equi' genelde iyi başlangıç.
    """
    X_np = X.values
    kko = GaussianKnockoff(X_np, method=method, shrinkage=shrink)
    X_tilde = kko.generate(X_np)  # (n x p)
    return X_tilde, kko

def compute_importances_lightgbm(X_train: np.ndarray, y: np.ndarray) -> np.ndarray:
    """LightGBM ile feature importance (gain) döndürür."""
    clf = lgb.LGBMClassifier(
        n_estimators=400, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9,
        random_state=123, n_jobs=-1
    )
    clf.fit(X_train, y)
    imps = clf.booster_.feature_importance(importance_type='gain')
    return imps.astype(float)

def knockoff_feature_selection(
    X: pd.DataFrame,
    y: pd.Series,
    Scand: List[str],
    fdr_q: float = 0.10,
    importance_mode: str = "gain"  # 'gain' (hızlı) veya 'shap' (daha ağır)
) -> Tuple[List[str], pd.Series, pd.Series]:
    """
    Scand üzerinde knockoff ile FDR kontrollü çekirdek set seçimi.
    W_j = imp(X_j) - imp(X_tilde_j)
    Döndürür:
      - S0: seçilen çekirdek gen listesi
      - W: knockoff istatistik vektörü (pd.Series)
      - imp_series: orijinal+knockoff önem skorları (pd.Series)
    """
    Xc = X.loc[:, Scand].copy()
    # Knockoffları üret
    X_tilde, _ = make_gaussian_knockoffs(Xc, method="equi", shrink=0.0)

    # Orijinal + knockoff matrisini birleştir
    X_all = np.concatenate([Xc.values, X_tilde], axis=1)
    colnames_all = [f for f in Scand] + [f"{f}~" for f in Scand]

    # Önem skorları
    if importance_mode == "gain":
        imps_all = compute_importances_lightgbm(X_all, y.values)
        imp_series = pd.Series(imps_all, index=colnames_all)
    elif importance_mode == "shap":
        clf = lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9,
            random_state=123, n_jobs=-1
        )
        clf.fit(X_all, y.values)
        expl = shap.TreeExplainer(clf, feature_perturbation="tree_path_dependent")
        idx = np.random.RandomState(123).choice(len(X), size=min(1024, len(X)), replace=False)
        sv = expl.shap_values(X_all[idx, :], check_additivity=False)
        if isinstance(sv, list):
            abs_means = np.mean([np.abs(s).mean(axis=0) for s in sv], axis=0)
        else:
            abs_means = np.abs(sv).mean(axis=0)
        imp_series = pd.Series(abs_means, index=colnames_all)
    else:
        raise ValueError("importance_mode 'gain' veya 'shap' olmalı.")

    # W istatistiği: orijinal - knockoff
    W = []
    for f in Scand:
        wj = imp_series[f] - imp_series[f"{f}~"]
        W.append(wj)
    W = pd.Series(W, index=Scand)

    # FDR kontrollü eşik (knockoff+)
    thresh = knockoff_stats.data_dependent_threshold(W.values, fdr=fdr_q, offset=1)
    S0 = W.index[W.values >= thresh].tolist()

    return S0, W.sort_values(ascending=False), imp_series

# -------------------------
# 3) Eş-ifade Grafı + Community
# -------------------------

def build_coexpression_graph(
    X: pd.DataFrame,
    genes: List[str],
    alphas: Optional[List[float]] = None
) -> Tuple[nx.Graph, Dict[str, int], np.ndarray]:
    """
    Graphical Lasso (CV) ile kısmi korelasyon grafı ve Louvain community.
    Döndürür:
      - G: networkx Graph (kenar: non-zero precision)
      - partition: {gen: community_id}
      - precision_: tahmin edilen precision matrisi
    """
    if alphas is None:
        model = GraphicalLassoCV(alphas=5, cv=3)
    else:
        model = GraphicalLassoCV(alphas=alphas, cv=3)

    Xg = X.loc[:, genes].values  # (n x |genes|)
    if Xg.shape[1] < 2:
        G = nx.Graph()
        G.add_nodes_from(genes)
        return G, {g: 0 for g in genes}, np.zeros((len(genes), len(genes)))

    model.fit(Xg)
    precision = model.precision_.copy()  # (|genes| x |genes|)

    # precision'da sıfır olmayan girişleri kenar say
    G = nx.Graph()
    G.add_nodes_from(genes)
    p = len(genes)
    for i in range(p):
        for j in range(i+1, p):
            if np.abs(precision[i, j]) > 1e-8:
                G.add_edge(genes[i], genes[j], weight=float(np.abs(precision[i, j])))

    # Louvain community
    if G.number_of_edges() > 0:
        partition = community_louvain.best_partition(G, weight='weight', random_state=42)
    else:
        partition = {g: 0 for g in genes}
    return G, partition, precision

# -------------------------
# 4) Stage-A yüksek seviye sürücü
# -------------------------

def stage_a_pipeline(
    X_proc: pd.DataFrame,
    y: pd.Series,
    B: int = 200,
    topK_global: Optional[int] = None,    # None -> K=min(1500, 0.1p)
    top_frac_each_boot: float = 0.1,
    fdr_q: float = 0.10,
    importance_mode: str = "gain",
    random_state: int = 42
) -> Dict:
    """
    Stage-A'yı uçtan uca çalıştırır.
    """
    # Güvenlik: y sayısal değilse encode et
    if not np.issubdtype(np.array(y).dtype, np.number):
        le = LabelEncoder()
        y = pd.Series(le.fit_transform(y), index=y.index, name=y.name)

    # 1) Stability selection
    pi_hat, mean_imp = stability_selection_treeshap(
        X_proc, y, B=B, top_frac_each_boot=top_frac_each_boot, random_state=random_state
    )
    p = X_proc.shape[1]
    K_default = min(1500, int(np.ceil(0.10 * p)))
    K = K_default if topK_global is None else topK_global
    Scand = pi_hat.index[:K].tolist()

    # 2) Knockoff + FDR
    S0, W, imp_concat = knockoff_feature_selection(
        X_proc, y, Scand=Scand, fdr_q=fdr_q, importance_mode=importance_mode
    )

    # 3) Graph + communities
    if len(S0) >= 2:
        G, communities, precision = build_coexpression_graph(X_proc, S0)
    else:
        G, communities, precision = nx.Graph(), {g:0 for g in S0}, np.zeros((len(S0), len(S0)))

    out = dict(
        pi_hat=pi_hat,
        mean_importance=mean_imp,
        Scand=Scand,
        S0=S0,
        W=W,
        imp_concat=imp_concat,
        graph=G,
        communities=communities,
        precision=precision
    )
    return out

# -------------------------
# 5) MAIN: preprocess + Stage-A + Stage-B için dosyaları yaz
# -------------------------

def save_stage_a_outputs(res: Dict, X_proc: pd.DataFrame, y: pd.Series, out_dir: str):
    """Stage-B girişleri dahil tüm Stage-A çıktıları diske yazar."""
    os.makedirs(out_dir, exist_ok=True)

    # Temel listeler / seriler
    res['pi_hat'].to_csv(os.path.join(out_dir, "pi_hat.csv"))
    res['mean_importance'].to_csv(os.path.join(out_dir, "mean_importance.csv"))
    pd.Series(res['Scand']).to_csv(os.path.join(out_dir, "Scand.txt"), index=False, header=False)
    pd.Series(res['S0']).to_csv(os.path.join(out_dir, "S0.txt"), index=False, header=False)
    res['W'].to_csv(os.path.join(out_dir, "W.csv"))
    res['imp_concat'].to_csv(os.path.join(out_dir, "imp_concat.csv"))

    # Communities
    communities_df = pd.DataFrame(
        {"gene": list(res['communities'].keys()),
         "community_id": list(res['communities'].values())}
    )
    communities_df.to_csv(os.path.join(out_dir, "communities.csv"), index=False)

    # Precision matrisi (numpy)
    np.save(os.path.join(out_dir, "precision.npy"), res['precision'])

    # Graph (NetworkX)
    try:
        nx.write_gpickle(res['graph'], os.path.join(out_dir, "graph.gpickle"))
    except Exception:
        pass

    # Stage-B için girdiler: X_S0 ve y
    S0 = res['S0']
    X_S0 = X_proc.loc[:, S0] if len(S0) > 0 else X_proc.iloc[:, :0]
    X_S0.to_csv(os.path.join(out_dir, "X_S0.csv"), index=False)

    # y mutlaka numeric olmalı
    if not np.issubdtype(np.array(y).dtype, np.number):
        le = LabelEncoder()
        y = pd.Series(le.fit_transform(y), index=y.index, name="label")
    pd.Series(y).to_csv(os.path.join(out_dir, "y_labels.csv"), index=False)

    # Küçük bir özet JSON
    summary = {
        "n_samples": int(X_proc.shape[0]),
        "p_genes": int(X_proc.shape[1]),
        "n_Scand": int(len(res['Scand'])),
        "n_S0": int(len(S0)),
        "n_communities": int(len(set(communities_df["community_id"]))) if len(communities_df) else 0
    }
    with open(os.path.join(out_dir, "stageA_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[BİLGİ] Stage-A çıktı dosyaları yazıldı -> {out_dir}")
    print(f"[BİLGİ] Stage-B girişleri: {os.path.join(out_dir, 'X_S0.csv')} ve {os.path.join(out_dir, 'y_labels.csv')}")


def _load_preprocessed(pre_dir: str) -> Tuple[pd.DataFrame, pd.Series]:
    """Önceden kaydedilmiş X_preprocessed.csv ve y_labels.csv dosyalarını yükler."""
    Xp = pd.read_csv(os.path.join(pre_dir, "X_preprocessed.csv"))
    ypath_1 = os.path.join(pre_dir, "y_labels.csv")
    ypath_2 = os.path.join(pre_dir, "y.csv")
    if os.path.exists(ypath_1):
        y = pd.read_csv(ypath_1, header=None).iloc[:, 0]
    elif os.path.exists(ypath_2):
        y = pd.read_csv(ypath_2, header=None).iloc[:, 0]
    else:
        raise FileNotFoundError("Ön-işleme etiket dosyası bulunamadı (y_labels.csv veya y.csv).")
    return Xp, y


def main():
    """
    İki çalışma modu:
    1) CSV'den BAŞTAN çalış: --csv <dosya> (preprocess.py çağrılır)
    2) Hazır önişlem çıktılarından çalış: --pre_dir <klasör>
    """
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default=None,
                        help="Ham veri CSV yolu. Verilirse preprocess_microarray çalışır.")
    parser.add_argument("--pre_dir", type=str, default=None,
                        help="Ön-işlem çıktılarının olduğu klasör (X_preprocessed.csv, y_labels.csv).")
    parser.add_argument("--out_dir", type=str, required=True,
                        help="Stage-A çıktı klasörü.")
    parser.add_argument("--B", type=int, default=200, help="Bootstrap tur sayısı (stability).")
    parser.add_argument("--topK", type=int, default=None, help="Scand için K (None -> min(1500,0.1p)).")
    parser.add_argument("--top_frac_each_boot", type=float, default=0.10, help="Her bootstrapta alınan en üst oran.")
    parser.add_argument("--fdr_q", type=float, default=0.10, help="Knockoff FDR hedefi.")
    parser.add_argument("--importance_mode", type=str, default="gain", choices=["gain", "shap"],
                        help="Knockoff önem türü: hızlı 'gain' veya 'shap'.")
    parser.add_argument("--random_state", type=int, default=42)

    # preprocess.py seçenekleri (csv ile kullanılacaksa)
    parser.add_argument("--quantile_norm", action="store_true", help="Quantile normalization uygula.")
    parser.add_argument("--variance_method", type=str, default="IQR", choices=["IQR", "MAD"])
    parser.add_argument("--keep_top_frac", type=float, default=0.30)
    parser.add_argument("--apply_combat", action="store_true", help="ComBat uygula (batch varsa).")
    parser.add_argument("--de_filter", action="store_true", help="Zayıf DE filtresi uygula (iki sınıf).")
    parser.add_argument("--de_fdr_alpha", type=float, default=0.10)
    parser.add_argument("--no_zscore", action="store_true", help="Z-score kapat.")

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # 1) X_proc, y elde et
    if args.csv is not None:
        # preprocess.py'den içe aktar
        try:
            from preprocess import preprocess_microarray
        except Exception as e:
            raise ImportError("preprocess.py dosyanızdan preprocess_microarray import edilemedi. "
                              "Dosya aynı klasörde mi? Hata: %s" % str(e))

        X_proc, y, _batch = preprocess_microarray(
            csv_path=args.csv,
            id_col_as_index=None,
            use_quantile_norm=args.quantile_norm,
            variance_method=args.variance_method,
            keep_top_frac=args.keep_top_frac,
            apply_combat=args.apply_combat,
            external_batch=None,
            de_filter=args.de_filter,
            de_fdr_alpha=args.de_fdr_alpha,
            scale_zscore=not args.no_zscore,
            random_state=args.random_state
        )

    elif args.pre_dir is not None:
        X_proc, y = _load_preprocessed(args.pre_dir)
    else:
        raise ValueError("Lütfen ya --csv <dosya> ya da --pre_dir <klasör> argümanını verin.")

    # Güvenlik: y numeric değilse encode et
    if not np.issubdtype(np.array(y).dtype, np.number):
        le = LabelEncoder()
        y = pd.Series(le.fit_transform(y), index=range(len(y)), name="label")

    # 2) Stage-A
    res = stage_a_pipeline(
        X_proc=X_proc,
        y=y,
        B=args.B,
        topK_global=args.topK,
        top_frac_each_boot=args.top_frac_each_boot,
        fdr_q=args.fdr_q,
        importance_mode=args.importance_mode,
        random_state=args.random_state
    )

    # 3) Stage-B için dosyaları yaz
    save_stage_a_outputs(res, X_proc, y, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
