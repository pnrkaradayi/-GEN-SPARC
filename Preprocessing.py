# -*- coding: utf-8 -*-
"""
CuMiDa / Mikroarray Önişleme Boru Hattı
Adımlar:
1) Kalite kontrol & filtreler
   - Eksik değer imputasyonu (median)
   - Düşük varyanslı genlerin atılması (IQR veya MAD'e göre üst yüzde seçimi)
2) Batch etkisi düzeltme (ComBat)
3) Zayıf DE filtresi (opsiyonel, BH-FDR<0.1; iki sınıf için Welch t-testi ile)
4) Ölçekleme: z-score veya quantile normalization

Kullanım örneği:
    python preprocess_microarray.py

Not:
- Veri dosyasında (varsa) 'batch' sütunu batch etiketleri,
  (varsa) 'class' veya 'label' sınıf etiketleri olarak algılanır.
- Gen sütunları sayısal olmalı.
"""

import os
import numpy as np
import pandas as pd
from typing import Optional, Tuple, List
from sklearn.preprocessing import LabelEncoder

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests
from scipy.stats import ttest_ind

# ComBat (neuroHarmonize)
try:
    from neuroHarmonize import harmonizationLearn, harmonizationApply
    _HAVE_NEURO = True
except Exception:
    _HAVE_NEURO = False
    # Gerekirse alternatif paket: "neurocombat-sklearn" da kullanılabilir.
    # from neurocombat_sklearn import CombatModel


# --------------------------
# Yardımcı fonksiyonlar
# --------------------------

def _detect_label_column(df: pd.DataFrame) -> Optional[str]:
    for c in ['class', 'label', 'y', 'phenotype','type']:
        if c in df.columns:
            return c
    return None

def _detect_batch_column(df: pd.DataFrame) -> Optional[str]:
    for c in ['batch', 'Batch', 'cohort', 'site', 'center']:
        if c in df.columns:
            return c
    return None

def mad(x: np.ndarray) -> float:
    """Median Absolute Deviation."""
    med = np.median(x)
    return np.median(np.abs(x - med)) + 1e-12

def quantile_normalize(df: pd.DataFrame) -> pd.DataFrame:
    """
    Mikroarray için yaygın quantile normalization.
    Sütunlar genlerse, örnek yönünde normalize etmek için transpose edip uygularız.
    Burada: df: (n_samples x n_genes)
    """
    # (n x p) matris (örnek x gen)
    rank_mean = df.stack().groupby(df.rank(method='first').stack().astype(int)).mean()
    df_qn = df.rank(method='min').stack().astype(int).map(rank_mean).unstack()
    return df_qn

def low_variance_filter(
    X: pd.DataFrame,
    method: str = "IQR",
    keep_top_frac: float = 0.3
) -> pd.DataFrame:
    """
    Düşük varyanslı genleri atar.
    method: "IQR" veya "MAD"
    keep_top_frac: üst yüzde (örn. 0.3 => üst %30)
    """
    if method.upper() == "IQR":
        q75 = X.quantile(0.75, axis=0)
        q25 = X.quantile(0.25, axis=0)
        score = (q75 - q25).values
    elif method.upper() == "MAD":
        score = X.apply(lambda col: mad(col.values), axis=0).values
    else:
        raise ValueError("method 'IQR' veya 'MAD' olmalı.")
    k = max(1, int(np.ceil(keep_top_frac * X.shape[1])))
    idx = np.argsort(score)[::-1][:k]  # büyükten küçüğe
    kept_genes = X.columns[idx]
    return X.loc[:, kept_genes]

def weak_de_filter(
    X: pd.DataFrame,
    y: pd.Series,
    fdr_alpha: float = 0.10,
    equal_var: bool = False
) -> pd.DataFrame:
    """
    Zayıf DE filtresi (opsiyonel): Basit Welch t-testi + BH-FDR<0.1.
    Not: İki sınıf varsayımı. Çok sınıflı ise bu adımı atlayın veya One-vs-Rest uygulayın.
    """
    classes = y.unique()
    if len(classes) != 2:
        # Çok sınıfsa bu adımı es geçiyoruz (isteğe göre One-vs-Rest yapılabilir).
        return X

    cls0, cls1 = classes[0], classes[1]
    g0 = X[y == cls0]
    g1 = X[y == cls1]

    pvals = []
    for gene in X.columns:
        # Welch t-test (equal_var=False) default
        stat, p = ttest_ind(g0[gene].values, g1[gene].values, equal_var=equal_var, nan_policy='omit')
        pvals.append(p)

    pvals = np.array(pvals)
    rej, qvals, _, _ = multipletests(pvals, alpha=fdr_alpha, method='fdr_bh')
    kept = X.columns[rej]
    # Çok gevşek bir filtre olarak düşünün: Bazı veri setlerinde çok az gen geçebilir; parametreyi büyütüp/küçültün.
    if len(kept) == 0:
        # Hiç gen geçmezse, filtreyi devre dışı bırakıyoruz (opsiyonel tercih).
        return X
    return X.loc[:, kept]

def run_combat(
    X: pd.DataFrame,
    batch: pd.Series,
    covars: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    """
    ComBat batch-effect düzeltmesi (neuroHarmonize / neuroCombat).
    X: (n_samples x n_genes)
    batch: (n_samples,) - kategorik/etiket seri
    covars: (n_samples x k) - (opsiyonel) ek kovaryatlar (örn. yaş, cinsiyet)
    """
    if not _HAVE_NEURO:
        raise ImportError(
            "neuroHarmonize bulunamadı. Lütfen `pip install neuroHarmonize` kurun "
            "veya alternatif olarak `neurocombat-sklearn` kullanın."
        )
    # neuroHarmonize: beklenen girişler numpy array ve pandas covariates
    # covars dataframe'inde en azından 'batch' kolonuna karşılık gelen kategori olmalı.
    # Biz batch'i ayrı veriyoruz, design covariate olarak 'batch' i kullanıyoruz.
    # Paket dokümantasyonunda batch ayrı parametre olarak geçmez; onu kovaryatlara ekleyip
    # "batch" sütunu olarak işaretlemek gerekir.
    df_covars = pd.DataFrame(index=X.index)
    df_covars['batch'] = pd.Categorical(batch).codes  # sayısal koda dönüştür

    if covars is not None:
        for c in covars.columns:
            df_covars[c] = covars[c].values

    # Öğren ve uygula
    model = harmonizationLearn(X.values.T, df_covars, 'batch')  # gen x örnek bekler
    X_adj = harmonizationApply(X.values.T, df_covars, model)    # (p x n)
    X_adj = pd.DataFrame(X_adj.T, index=X.index, columns=X.columns)
    return X_adj


# --------------------------
# Ana önişleme fonksiyonu
# --------------------------

def preprocess_microarray(
    csv_path: str,
    id_col_as_index: Optional[str] = None,
    use_quantile_norm: bool = False,
    variance_method: str = "IQR",
    keep_top_frac: float = 0.30,
    apply_combat: bool = True,
    external_batch: Optional[pd.Series] = None,
    de_filter: bool = False,
    de_fdr_alpha: float = 0.10,
    scale_zscore: bool = True,
    random_state: int = 42
) -> Tuple[pd.DataFrame, Optional[pd.Series], Optional[pd.Series]]:
    """
    Uçtan uca önişleme.

    Döndürür:
        X_proc : (n_samples x n_genes) önişlenmiş ifade matrisi
        y      : (n_samples,) sınıf etiketleri (varsa)
        batch  : (n_samples,) batch etiketleri (varsa)
    """
    np.random.seed(random_state)

    # 1) Yükleme
    df = pd.read_csv(csv_path)
    if id_col_as_index and id_col_as_index in df.columns:
        df = df.set_index(id_col_as_index)

    # Sınıf & batch kolonlarını yakala (opsiyonel olabilir)
    label_col = _detect_label_column(df)
    batch_col = _detect_batch_column(df)

    y = df[label_col].astype(str) if label_col else None
    batch = df[batch_col].astype(str) if batch_col else None
    if external_batch is not None:
        # Dışarıdan batch verilmişse onu kullan
        if len(external_batch) != len(df):
            raise ValueError("external_batch uzunluğu veri ile uyumlu değil.")
        batch = external_batch.astype(str)

    # Sayısal gen sütunlarını ayıkla
    non_gene_cols = []
    if label_col: non_gene_cols.append(label_col)
    if batch_col: non_gene_cols.append(batch_col)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # Sayısal olmayan gen sütunları varsa (örneğin gen adları), onları at.
    gene_cols = [c for c in df.columns if c not in non_gene_cols and c in numeric_cols]
    X = df[gene_cols].copy()

    # 2) Eksik değer imputasyonu (median)
    imp = SimpleImputer(strategy='median')
    X[:] = imp.fit_transform(X.values)

    # 3) Düşük varyanslı genleri at (IQR/MAD; üst %20–30 gibi)
    X = low_variance_filter(X, method=variance_method, keep_top_frac=keep_top_frac)

    # 4) Batch etkisi düzeltme (ComBat)
    if apply_combat:
        if batch is None:
            print("[UYARI] 'batch' kolonu bulunamadı; ComBat adımı atlanıyor.")
        else:
            print("[BİLGİ] ComBat uygulanıyor...")
            X = run_combat(X, batch=batch)

    # 5) Opsiyonel zayıf DE filtresi (iki sınıf varsa; BH-FDR<0.1)
    if de_filter:
        if y is None:
            print("[UYARI] Sınıf etiketi bulunamadı; DE filtresi atlanıyor.")
        else:
            print("[BİLGİ] Zayıf DE filtresi uygulanıyor (BH-FDR < %.2f)..." % de_fdr_alpha)
            X = weak_de_filter(X, y, fdr_alpha=de_fdr_alpha, equal_var=False)

    # 6) Ölçekleme / Normalizasyon
    if use_quantile_norm:
        print("[BİLGİ] Quantile normalization uygulanıyor...")
        # (n x p) bekler
        X = quantile_normalize(X)
    if scale_zscore:
        print("[BİLGİ] Z-score standardizasyon uygulanıyor (örnekler bazında).")
        scaler = StandardScaler(with_mean=True, with_std=True)
        X[:] = scaler.fit_transform(X.values)

    print(f"[BİLGİ] Önişleme bitti. Boyut: {X.shape[0]} örnek x {X.shape[1]} gen")
    return X, y, batch


# --------------------------
# Örnek kullanım
# --------------------------
if __name__ == "__main__":
    # Örnek: Bu dosya senin yüklediğin örnek dosya adıyla eşleşiyorsa çalıştırabilirsin.
    csv_file = "data/Breast_GSE45827.csv"  # kendi yolunuzu verin

    X_proc, y, batch = preprocess_microarray(
        csv_path=csv_file,
        id_col_as_index=None,        # bir ID sütununuz varsa adını yazın
        use_quantile_norm=False,     # mikroarray için True da tercih edilebilir
        variance_method="IQR",       # "IQR" veya "MAD"
        keep_top_frac=0.30,          # üst %30 gen kalsın (0.20–0.30 tipik)
        apply_combat=True,           # batch varsa ComBat uygula
        external_batch=None,         # batch iç sütunda yoksa dışarıdan pd.Series verin
        de_filter=False,             # isterseniz True yapın (iki sınıf varsa)
        de_fdr_alpha=0.10,           # gevşek eşik
        scale_zscore=True,           # z-score
        random_state=42
    )

    # Çıktıları kaydet (opsiyonel)
    out_dir = "data/preprocessed"
    os.makedirs(out_dir, exist_ok=True)
    X_proc.to_csv(os.path.join(out_dir, "X_preprocessed.csv"), index=False)
    if  y is not None:
        le = LabelEncoder()
        y_encoded = le.fit_transform(y.values)
        # NumPy array'i DataFrame'e çevir
        y = pd.DataFrame(y_encoded, columns=['encoded_label'])
        y.to_csv(os.path.join(out_dir, "y_labels.csv"), index=False)
    if batch is not None:
        batch.to_csv(os.path.join(out_dir, "batch_labels.csv"), index=False)
    print(f"[BİLGİ] Kaydedildi: {out_dir}")
