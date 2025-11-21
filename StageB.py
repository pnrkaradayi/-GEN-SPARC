# stage_b_core.py
# -*- coding: utf-8 -*-
"""
Stage-B: Community-aware (Group-Lasso) sınıflandırma
Girdiler (Stage-A çıktıları):
  - X_S0.csv         : Çekirdek genlerden oluşan ifade matrisi (n x |S0|)
  - y_labels.csv     : Etiket vektörü (n,)
  - communities.csv  : {gene, community_id} tablosu (S0 genleriyle uyumlu)

Çıktılar:
  - metrics.json           : AUROC, AUPRC, Accuracy, F1 (CV ortalama + std)
  - coef_matrix.csv        : (classes x genes) katsayı matrisi
  - group_importance.csv   : Topluluk (community) bazında L2 norm katkıları
  - preds_oof.csv          : CV out-of-fold olasılık ve etiketler
  - confusion_matrix.csv   : OOF karışıklık matrisi
  - top_groups.png         : En önemli 20 community’nin çubuğu (opsiyonel)

Kullanım:
  python stage_b_core.py --in_dir /mnt/data/stageA_out --out_dir /mnt/data/stageB_out \
      --outer_folds 5 --inner_folds 3 --grid "0.001,0.003,0.01,0.03,0.1" --l1 "0.0,0.001,0.01"
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# group-lasso (lojistik kayıp destekler)
from group_lasso import GroupLasso
import matplotlib.pyplot as plt


def load_stage_a_inputs(in_dir: str) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    X = pd.read_csv(os.path.join(in_dir, "X_S0.csv"))
    y = pd.read_csv(os.path.join(in_dir, "y_labels.csv"), header=None).iloc[:, 0]
    comm_path = os.path.join(in_dir, "communities.csv")
    if os.path.exists(comm_path):
        comm = pd.read_csv(comm_path)
    else:
        # Community yoksa her gen kendi grubudur
        comm = pd.DataFrame({"gene": X.columns.tolist(), "community_id": list(range(X.shape[1]))})
    return X, y, comm


def build_groups_vector(genes: List[str], communities_df: pd.DataFrame) -> np.ndarray:
    """
    group-lasso için her özelliğe karşılık grup id (int) vektörü döndür.
    communities.csv içindeki 'gene' isimleri X_S0 sütun adlarıyla eşleşmelidir.
    Eşleşmeyen genler kendi başına bir grup alır.
    """
    name_to_group = dict(zip(communities_df["gene"].astype(str), communities_df["community_id"].astype(int)))
    groups = []
    next_free_group = (max(name_to_group.values()) + 1) if len(name_to_group) else 0
    for g in genes:
        if g in name_to_group:
            groups.append(name_to_group[g])
        else:
            groups.append(next_free_group)
            next_free_group += 1
    return np.array(groups, dtype=int)


def make_model(groups: np.ndarray, group_reg: float, l1_reg: float, max_iter: int = 1000) -> Pipeline:
    """
    StandardScaler + GroupLasso (logistic) pipeline.
    """
    gl = GroupLasso(
        groups=groups,
        group_reg=group_reg,      # grup cezası (λ_group)
        l1_reg=l1_reg,            # bireysel ceza (λ_l1) -> sparse-group lasso etkisi
        frobenius_lipschitz=True,
        subsampling_scheme=None,
        n_iter=max_iter,
        tol=1e-4,
        scale_reg="none",
        supress_warning=True,
        fit_intercept=True,
        random_state=42
    )
    pipe = Pipeline([
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("clf", gl)
    ])
    return pipe


def nested_cv_train(
    X: pd.DataFrame,
    y: pd.Series,
    groups: np.ndarray,
    outer_folds: int = 5,
    inner_folds: int = 3,
    grid_group: List[float] = [0.01, 0.03, 0.1],
    grid_l1: List[float] = [0.0, 0.001, 0.01],
    max_iter: int = 2000,
    n_classes_cap: int = 10
):
    """
    Nested CV:
      - Outer: performans değerlendirme (OOF preds)
      - Inner: grup_reg ve l1_reg grid araması
    Döndürür:
      oof_proba, oof_pred, metrics_dict, best_params_list, fitted_models
    """
    X_np = X.values
    y_np = y.values

    # İkiden fazla sınıf varsa one-vs-rest olmaksızın GroupLasso çoklu sınıfı destekler,
    # ancak metriklerde ROC/AUPRC çoklu sınıf ortalamaları raporlanır.
    is_binary = (len(np.unique(y_np)) == 2)

    skf_outer = StratifiedKFold(n_splits=outer_folds, shuffle=True, random_state=42)
    oof_proba = np.zeros((len(X_np), len(np.unique(y_np)))) if not is_binary else np.zeros(len(X_np))
    oof_pred = np.zeros(len(X_np), dtype=int)

    best_params_list = []
    fitted_models = []
    fold_idx = 0

    for tr_idx, te_idx in skf_outer.split(X_np, y_np):
        X_tr, X_te = X_np[tr_idx], X_np[te_idx]
        y_tr, y_te = y_np[tr_idx], y_np[te_idx]

        # Inner CV parametre seçimi
        skf_inner = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=fold_idx + 2024)
        best_score = -np.inf
        best_params = (grid_group[0], grid_l1[0])

        for g_reg in grid_group:
            for l1 in grid_l1:
                inner_scores = []
                for itr_idx, ival_idx in skf_inner.split(X_tr, y_tr):
                    X_itr, X_ival = X_tr[itr_idx], X_tr[ival_idx]
                    y_itr, y_ival = y_tr[itr_idx], y_tr[ival_idx]

                    pipe = make_model(groups, g_reg, l1, max_iter=max_iter)
                    pipe.fit(X_itr, y_itr)

                    if is_binary:
                        proba = pipe.predict_proba(X_ival)[:, 1]
                        score = average_precision_score(y_ival, proba)  # PR-AUC (dengesiz sınıflarda daha anlamlı)
                    else:
                        proba = pipe.predict_proba(X_ival)
                        # makro PR-AUC kaba bir ortalama ile:
                        aps = []
                        for cls in np.unique(y_np)[:n_classes_cap]:
                            aps.append(average_precision_score((y_ival == cls).astype(int), proba[:, cls]))
                        score = float(np.mean(aps))
                    inner_scores.append(score)

                mean_score = float(np.mean(inner_scores))
                if mean_score > best_score:
                    best_score = mean_score
                    best_params = (g_reg, l1)

        # Outer fold'u en iyi parametrelerle eğit
        g_best, l1_best = best_params
        best_params_list.append({"group_reg": g_best, "l1_reg": l1_best})
        model = make_model(groups, g_best, l1_best, max_iter=max_iter)
        model.fit(X_tr, y_tr)
        fitted_models.append(model)

        # OOF tahminler
        if is_binary:
            proba = model.predict_proba(X_te)[:, 1]
            preds = (proba >= 0.5).astype(int)
            oof_proba[te_idx] = proba
            oof_pred[te_idx] = preds
        else:
            proba = model.predict_proba(X_te)
            preds = np.argmax(proba, axis=1)
            oof_proba[te_idx, :] = proba
            oof_pred[te_idx] = preds

        fold_idx += 1

    # Metrikler (OOF)
    if is_binary:
        auroc = roc_auc_score(y_np, oof_proba)
        auprc = average_precision_score(y_np, oof_proba)
    else:
        # makro AUROC/AUPRC
        aurocs, auprcs = [], []
        for cls in np.unique(y_np)[:n_classes_cap]:
            y_true_bin = (y_np == cls).astype(int)
            aurocs.append(roc_auc_score(y_true_bin, oof_proba[:, cls]))
            auprcs.append(average_precision_score(y_true_bin, oof_proba[:, cls]))
        auroc = float(np.mean(aurocs))
        auprc = float(np.mean(auprcs))

    acc = accuracy_score(y_np, oof_pred)
    f1  = f1_score(y_np, oof_pred, average='macro')

    metrics = {
        "AUROC": float(auroc),
        "AUPRC": float(auprc),
        "Accuracy": float(acc),
        "F1_macro": float(f1)
    }

    return oof_proba, oof_pred, metrics, best_params_list, fitted_models


def extract_coefficients(model: Pipeline, gene_names: List[str]) -> pd.DataFrame:
    """
    GroupLasso scikit-learn pipeline'ındaki katsayıları çek ve DataFrame döndür.
    Çok sınıflıysa (C x p), ikiliyse (1 x p) gibi düşünülür.
    """
    gl: GroupLasso = model.named_steps["clf"]
    coefs = gl.coef_  # shape: (n_classes, p) veya (p,)
    if coefs.ndim == 1:
        coefs = coefs[np.newaxis, :]
    df = pd.DataFrame(coefs, columns=gene_names)
    return df


def group_importance_from_coefs(coef_df: pd.DataFrame, genes: List[str], groups: np.ndarray) -> pd.DataFrame:
    """
    Grup (community) katkısını, katsayıların L2 normunun grup bazında toplanması olarak hesapla.
    Çok sınıflıysa sınıf ortalaması alınır.
    """
    coef_abs = coef_df.abs()
    if coef_abs.shape[0] > 1:
        coef_abs = coef_abs.mean(axis=0).to_frame(name="mean_abs_coef").T
    else:
        coef_abs = coef_abs

    contrib = []
    for gid in np.unique(groups):
        idx = np.where(groups == gid)[0]
        genes_in = [genes[i] for i in idx]
        l2 = float(np.linalg.norm(coef_abs.values[:, idx], ord=2))
        contrib.append({"community_id": int(gid), "n_genes": len(genes_in), "l2_norm": l2})

    contrib_df = pd.DataFrame(contrib).sort_values("l2_norm", ascending=False)
    return contrib_df


def save_outputs(
    out_dir: str,
    X: pd.DataFrame,
    y: pd.Series,
    oof_proba: np.ndarray,
    oof_pred: np.ndarray,
    metrics: Dict,
    best_params_list: List[Dict],
    final_model: Pipeline,
    groups: np.ndarray
):
    os.makedirs(out_dir, exist_ok=True)

    # Metrikler
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # OOF tahminler
    preds_df = pd.DataFrame({
        "y_true": y.values,
        "y_pred": oof_pred
    })
    if oof_proba.ndim == 1:
        preds_df["proba_1"] = oof_proba
    else:
        for c in range(oof_proba.shape[1]):
            preds_df[f"proba_{c}"] = oof_proba[:, c]
    preds_df.to_csv(os.path.join(out_dir, "preds_oof.csv"), index=False)

    # Confusion matrix (OOF)
    cm = confusion_matrix(y, oof_pred)
    pd.DataFrame(cm).to_csv(os.path.join(out_dir, "confusion_matrix.csv"), index=False, header=None)

    # Katsayılar
    coef_df = extract_coefficients(final_model, X.columns.tolist())
    coef_df.to_csv(os.path.join(out_dir, "coef_matrix.csv"), index=False)

    # Grup katkıları
    gimp = group_importance_from_coefs(coef_df, X.columns.tolist(), groups)
    gimp.to_csv(os.path.join(out_dir, "group_importance.csv"), index=False)

    # En önemli 20 community grafiği (opsiyonel)
    try:
        top = gimp.head(20)
        plt.figure(figsize=(10, 6))
        plt.barh(top["community_id"].astype(str), top["l2_norm"])
        plt.gca().invert_yaxis()
        plt.title("Top 20 Community (L2 norm of coefficients)")
        plt.xlabel("L2 norm")
        plt.ylabel("community_id")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "top_groups.png"), dpi=200)
        plt.close()
    except Exception:
        pass

    # En iyi hyperparam listesi
    with open(os.path.join(out_dir, "best_params.json"), "w", encoding="utf-8") as f:
        json.dump(best_params_list, f, ensure_ascii=False, indent=2)

    print(f"[BİLGİ] Stage-B çıktıları yazıldı -> {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_dir", type=str, required=True, help="Stage-A çıktı klasörü")
    parser.add_argument("--out_dir", type=str, required=True, help="Stage-B çıktı klasörü")
    parser.add_argument("--outer_folds", type=int, default=5)
    parser.add_argument("--inner_folds", type=int, default=3)
    parser.add_argument("--grid", type=str, default="0.01,0.03,0.1",
                        help="group_reg grid (virgülle ayrılmış). Örn: 0.001,0.003,0.01,0.03,0.1")
    parser.add_argument("--l1", type=str, default="0.0,0.001,0.01",
                        help="l1_reg grid (virgülle ayrılmış).")
    parser.add_argument("--max_iter", type=int, default=2000)

    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # 1) Girdileri yükle
    X, y, comm = load_stage_a_inputs(args.in_dir)

    # 2) Grup vektörü hazırla
    groups = build_groups_vector(X.columns.tolist(), comm)

    # 3) Nested CV ile eğit
    grid_group = [float(x) for x in args.grid.split(",") if x.strip() != ""]
    grid_l1 = [float(x) for x in args.l1.split(",") if x.strip() != ""]

    oof_proba, oof_pred, metrics, best_params_list, models = nested_cv_train(
        X, y, groups,
        outer_folds=args.outer_folds,
        inner_folds=args.inner_folds,
        grid_group=grid_group,
        grid_l1=grid_l1,
        max_iter=args.max_iter
    )

    # 4) Final modeli tüm veri ile, inner-CV’de en sık seçilen (veya en iyi ilk fold) parametrelerle eğit
    # Basit seçim: ilk outer fold'un en iyisini al
    pick = 0 if len(best_params_list) == 0 else np.argmax([bp["group_reg"] for bp in best_params_list]) * 0  # sadece 0 al
    g_best = best_params_list[pick]["group_reg"] if best_params_list else grid_group[0]
    l1_best = best_params_list[pick]["l1_reg"] if best_params_list else grid_l1[0]

    final_model = make_model(groups, g_best, l1_best, max_iter=args.max_iter)
    final_model.fit(X.values, y.values)

    # 5) Çıktıları yaz
    save_outputs(args.out_dir, X, y, oof_proba, oof_pred, metrics, best_params_list, final_model, groups)


if __name__ == "__main__":
    main()
