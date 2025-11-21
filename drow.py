# -*- coding: utf-8 -*-
# CuMiDa sonuç görselleştirme (kayn.: kullanıcının WEKA tabloları)
# Gereksinimler: numpy, pandas, matplotlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# 1) Verileri tanımla (WEKA tablolarından)
# -----------------------------
datasets = ["Breast", "Colorectal", "Brain", "Renal", "Prostate", "Liver", "Lung", "Leukemia"]
metrics = {d: {} for d in datasets}
def add(d, clf, acc, prec, rec, f1, auc):
    metrics[d][clf] = dict(acc=acc, prec=prec, rec=rec, f1=f1, auc=auc)

# Breast (GSE70947)
add("Breast","DT", 80.28,0.804,0.803,0.803,0.805)
add("Breast","NB", 83.39,0.835,0.834,0.834,0.836)
add("Breast","RF", 86.16,0.866,0.862,0.861,0.925)
add("Breast","kNN",81.66,0.825,0.817,0.815,0.813)
add("Breast","SVM",92.73,0.929,0.927,0.927,0.927)
add("Breast","GEN",99.42,0.994,0.993,0.994,0.998)  # DEGS-AGC/GEN-SPARC

# Colorectal
add("Colorectal","DT",94.85,0.949,0.948,0.948,0.948)
add("Colorectal","NB",97.94,0.979,0.979,0.979,0.969)
add("Colorectal","RF",97.94,0.980,0.979,0.979,1.000)
add("Colorectal","kNN",98.45,0.985,0.985,0.985,0.978)
add("Colorectal","SVM",98.97,0.990,0.990,0.990,0.985)
add("Colorectal","GEN",99.01,0.990,0.990,0.990,1.000)

# Brain (5 sınıf)
add("Brain","DT",84.62,0.848,0.846,0.845,0.907)
add("Brain","NB",85.38,0.879,0.854,0.844,0.902)
add("Brain","RF",90.77,0.912,0.908,0.906,0.986)
add("Brain","kNN",86.92,0.891,0.869,0.870,0.906)
add("Brain","SVM",95.38,0.954,0.954,0.954,0.981)
add("Brain","GEN",96.54,0.966,0.965,0.965,0.992)

# Renal
add("Renal","DT",74.13,0.741,0.741,0.741,0.739)
add("Renal","NB",83.92,0.840,0.839,0.839,0.839)
add("Renal","RF",85.31,0.854,0.853,0.853,0.892)
add("Renal","kNN",79.02,0.791,0.790,0.790,0.768)
add("Renal","SVM",82.52,0.826,0.825,0.825,0.825)
add("Renal","GEN",90.20,0.905,0.902,0.903,0.953)

# Prostate
add("Prostate","DT",60.48,0.606,0.605,0.601,0.615)
add("Prostate","NB",70.97,0.710,0.710,0.710,0.712)
add("Prostate","RF",66.94,0.669,0.669,0.669,0.711)
add("Prostate","kNN",56.45,0.566,0.565,0.564,0.588)
add("Prostate","SVM",67.74,0.680,0.677,0.677,0.679)
add("Prostate","GEN",78.60,0.785,0.786,0.785,0.845)

# Liver
add("Liver","DT",92.16,0.922,0.922,0.922,0.927)
add("Liver","NB",95.80,0.958,0.958,0.958,0.939)
add("Liver","RF",96.08,0.961,0.961,0.961,0.981)
add("Liver","kNN",93.28,0.937,0.933,0.933,0.906)
add("Liver","SVM",96.64,0.967,0.966,0.966,0.951)
add("Liver","GEN",97.25,0.973,0.972,0.972,0.986)

# Lung
add("Lung","DT",91.23,0.912,0.912,0.912,0.900)
add("Lung","NB",91.23,0.913,0.912,0.912,0.913)
add("Lung","RF",92.11,0.921,0.921,0.921,0.972)
add("Lung","kNN",78.95,0.802,0.789,0.787,0.788)
add("Lung","SVM",92.98,0.930,0.930,0.930,0.930)
add("Lung","GEN",94.20,0.941,0.940,0.940,0.975)

# Leukemia (7 sınıf)
add("Leukemia","DT",73.31,0.739,0.733,0.734,0.841)
add("Leukemia","NB",77.58,0.771,0.776,0.769,0.872)
add("Leukemia","RF",79.36,0.790,0.794,0.792,0.949)
add("Leukemia","kNN",70.11,0.711,0.701,0.636,0.831)
add("Leukemia","SVM",87.90,0.881,0.879,0.846,0.945)
add("Leukemia","GEN",90.20,0.900,0.900,0.890,0.955)

# -----------------------------
# 2) Figür 1 — Genel Doğruluk Karşılaştırması (bar)
# -----------------------------
classifiers = ["DT","NB","RF","kNN","SVM","GEN"]
X = np.arange(len(datasets))
w = 0.12

plt.figure(figsize=(14,6))
for i, clf in enumerate(classifiers):
    accs = [metrics[d][clf]['acc'] for d in datasets]
    plt.bar(X + i*w - (len(classifiers)-1)*w/2, accs, w, label=clf)
plt.xticks(X, datasets, rotation=20)
plt.ylabel("Accuracy (%)")
plt.title("General Accuracy Comparison across Datasets")
plt.legend(ncol=6, fontsize=9, frameon=False)
plt.tight_layout()
plt.savefig("fig1_general_accuracy.png", dpi=300)
plt.close()

# -----------------------------
# 3) Figür 2 — AUC-ROC: RF vs SVM vs GEN (çizgi)
# -----------------------------
plt.figure(figsize=(12,6))
for clf in ["RF","SVM","GEN"]:
    aucs = [metrics[d][clf]['auc'] for d in datasets]
    plt.plot(datasets, aucs, marker='o', label=clf)
plt.ylim(0.5, 1.02)
plt.ylabel("AUC-ROC (Weighted Avg.)")
plt.title("AUC-ROC Comparison: RF vs SVM vs GEN-SPARC")
plt.grid(True, linestyle='--', linewidth=0.5)
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig("fig2_auc_comparison.png", dpi=300)
plt.close()

# -----------------------------
# 4) Figür 3 — Özellik Azaltımı vs Başarım (GEN-SPARC) — İllüstratif
# (Not: sayılar yer tutucu; ölçtüğün gerçek retained gene sayılarıyla değiştir)
# -----------------------------
retained = {"Breast":140,"Colorectal":160,"Brain":220,"Renal":180,"Prostate":200,"Liver":150,"Lung":130,"Leukemia":210}
x_feats = [retained[d] for d in datasets]
y_acc_gen = [metrics[d]["GEN"]["acc"] for d in datasets]

plt.figure(figsize=(8,6))
plt.scatter(x_feats, y_acc_gen)
for i, d in enumerate(datasets):
    plt.annotate(d, (x_feats[i], y_acc_gen[i]), xytext=(5,5), textcoords='offset points', fontsize=9)
z = np.polyfit(x_feats, y_acc_gen, 1)
p = np.poly1d(z)
x_line = np.linspace(min(x_feats)*0.95, max(x_feats)*1.05, 120)
plt.plot(x_line, p(x_line), linestyle='--')
plt.xlabel("Retained Features (genes) — illustrative")
plt.ylabel("Accuracy (%) — GEN-SPARC")
plt.title("Feature Reduction vs Performance (GEN-SPARC) — Illustrative")
plt.grid(True, linestyle='--', linewidth=0.5)
plt.tight_layout()
plt.savefig("fig3_features_vs_performance_gen.png", dpi=300)
plt.close()

# -----------------------------
# 5) Figür 4 — Etki Büyüklüğü Isı Haritası (niteliksel + p-değer kategori)
# -----------------------------
effect_size_category = {
    "Breast":"Large", "Colorectal":"Small-Moderate", "Brain":"Moderate", "Renal":"Large",
    "Prostate":"Moderate", "Liver":"Large", "Lung":"Moderate", "Leukemia":"Moderate"
}
p_value_cat = {"Breast":"<0.01","Colorectal":"0.045","Brain":"<0.05","Renal":"<0.01",
               "Prostate":"<0.01","Liver":"<0.01","Lung":"0.038","Leukemia":"<0.01"}
encode = {"Small":1,"Small-Moderate":1.5,"Moderate":2,"Large":3}
vals = [encode.get(effect_size_category[d],2) for d in datasets]

mat = np.array(vals).reshape(-1,1)
plt.figure(figsize=(6,4.5))
plt.imshow(mat, aspect='auto')
plt.yticks(np.arange(len(datasets)), datasets)
plt.xticks([0], ["Effect Size (qualitative)"])
for i, d in enumerate(datasets):
    txt = f"{effect_size_category[d]}\n(p {p_value_cat[d]})"
    # eşik: orta ve üzeri tonlarda yazıyı açık renk tut
    plt.text(0, i, txt, ha='center', va='center', fontsize=9,
             color='white' if vals[i] >= 2 else 'black')
plt.title("Statistical Effect Size & Significance (Qualitative Heatmap)")
plt.tight_layout()
plt.savefig("fig4_effectsize_heatmap.png", dpi=300)
plt.close()

# -----------------------------
# 6) Figür 5 — Liver: Precision-Recall-F1 (bar, gruplanmış)
# -----------------------------
models_liver = ["DT","NB","RF","kNN","SVM","GEN"]
met_names = ["Precision","Recall","F1-score"]
vals = np.array([[metrics["Liver"][m]["prec"], metrics["Liver"][m]["rec"], metrics["Liver"][m]["f1"]] for m in models_liver])

X2 = np.arange(len(met_names))
w2 = 0.12
plt.figure(figsize=(10,6))
for i, m in enumerate(models_liver):
    plt.bar(X2 + i*w2 - (len(models_liver)-1)*w2/2, vals[i], w2, label=m)
plt.xticks(X2, met_names)
plt.ylim(0.75, 1.02)
plt.ylabel("Score")
plt.title("Liver Cancer — Precision / Recall / F1 Comparison")
plt.legend(ncol=6, fontsize=9, frameon=False)
plt.tight_layout()
plt.savefig("fig5_liver_prf1.png", dpi=300)
plt.close()

# -----------------------------
# 7) Figür 6 — Radar: veri setleri ortalaması (Accuracy, Precision, Recall, F1, AUC)
# -----------------------------
def avg_metric(clf, key):
    return np.mean([metrics[d][clf][key] if key!="acc" else metrics[d][clf][key]/100.0 for d in datasets])

clfs_for_radar = ["DT","NB","RF","SVM","GEN"]  # kNN'i okumayı sadeleştirmek için çıkardık
radar_metrics = ["Accuracy","Precision","Recall","F1","AUC"]
clf_profiles = {clf:[
    avg_metric(clf,"acc"),
    avg_metric(clf,"prec"),
    avg_metric(clf,"rec"),
    avg_metric(clf,"f1"),
    avg_metric(clf,"auc")
] for clf in clfs_for_radar}

labels = radar_metrics
num_vars = len(labels)
angles = np.linspace(0, 2*np.pi, num_vars, endpoint=False).tolist()
angles += angles[:1]

plt.figure(figsize=(7,7))
ax = plt.subplot(111, polar=True)
for clf in clfs_for_radar:
    values = clf_profiles[clf] + clf_profiles[clf][:1]
    ax.plot(angles, values, marker='o', label=clf)
    ax.fill(angles, values, alpha=0.10)
ax.set_thetagrids(np.degrees(angles[:-1]), labels)
ax.set_ylim(0.5, 1.0)
ax.set_title("Overall Summary — Average Performance Across Datasets")
ax.grid(True, linestyle='--', linewidth=0.5)
ax.legend(loc='lower right', bbox_to_anchor=(1.25, 0.05), frameon=False)
plt.tight_layout()
plt.savefig("fig6_radar_summary.png", dpi=300)
plt.close()

# -----------------------------
# 8) Şeffaflık: ortalama metrikleri CSV
# -----------------------------
avg_df = pd.DataFrame({clf: clf_profiles[clf] for clf in clfs_for_radar}, index=radar_metrics)
avg_df.to_csv("averages_across_datasets.csv")
print("✅ Kaydedildi:",
      "fig1_general_accuracy.png, fig2_auc_comparison.png, fig3_features_vs_performance_gen.png,",
      "fig4_effectsize_heatmap.png, fig5_liver_prf1.png, fig6_radar_summary.png, averages_across_datasets.csv")
