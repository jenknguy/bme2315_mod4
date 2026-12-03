# part1_PCA_clustering_3cancers.py
# BME 2315 Fall 2026, Module 4, Part 1 (1a PCA + 1b clustering)
# Question: Do "Tissue Invasion and Metastasis" hallmark genes separate BRCA, THCA and DLBC patients?
# Run from the folder containing the CSV files:  python part1_PCA_clustering_3cancers.py

#%% Import required packages
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram

#%% 1. Load data
expression = pd.read_csv('train_expression_log2TPM.csv', index_col=0)
metadata = pd.read_csv('train_metadata.csv', index_col=0)
hallmarks = pd.read_csv('hallmark_genes_core.csv')

#%% 2. Filter genes (hallmark) and samples (BRCA, THCA, UCEC)
HALLMARK = "Tissue Invasion and Metastasis"
CANCERS = ["BRCA", "THCA", "UCEC"]
genes = hallmarks[HALLMARK].dropna()
X = expression[genes]
metadata = metadata.loc[X.index]

keep = metadata["cancer_type"].isin(CANCERS)
X = X.loc[keep]
metadata = metadata.loc[keep].copy()

# Clean labels used for coloring
metadata["stage_group"] = metadata["ajcc_pathologic_tumor_stage"].str.extract(r"(Stage (?:IV|III|II|I))")[0]
metadata["age_group"] = pd.cut(metadata["age_at_initial_pathologic_diagnosis"], [0, 50, 120],
                               labels=["<50", ">=50"]).astype(object)

print(f"1 hallmark ({HALLMARK}), {X.shape[1]} genes, {X.shape[0]} samples")
print(metadata["cancer_type"].value_counts())

#%% 3. Boxplot of top 10 most highly expressed genes
top10 = X.mean().nlargest(10).index
plt.figure(figsize=(8, 5))
sns.boxplot(data=X[top10], fliersize=0.5)
plt.xlabel("Gene")
plt.ylabel("Expression (log2(TPM))")
plt.xticks(rotation=45)
plt.title(f"Top 10 most highly expressed genes ")
plt.tight_layout()
plt.show()

#%% 4. PCA (genes z-scored before PCA)
Z = StandardScaler().fit_transform(X)
pca = PCA(n_components=10)
PCs = pd.DataFrame(pca.fit_transform(Z), index=X.index, columns=[f"PC{i+1}" for i in range(10)])
variance_explained = pca.explained_variance_ratio_ * 100
print("% variance explained:", variance_explained.round(1))

plt.bar(PCs.columns, variance_explained)
plt.xlabel("Principal component")
plt.ylabel("% variance explained")
plt.title("Variance explained by each PC")
plt.tight_layout()
plt.show()

#%% 5. PCA scatterplots colored by each metadata label
LABELS = ["cancer_type", "age_group", "stage_group"]
for metadata_label in LABELS:
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=PCs["PC1"], y=PCs["PC2"], hue=metadata[metadata_label], s=20, palette="tab10")
    plt.xlabel(f"PC1 ({variance_explained[0]:.1f}%)")
    plt.ylabel(f"PC2 ({variance_explained[1]:.1f}%)")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7, title=metadata_label)
    plt.title("PCA colored by " + metadata_label)
    plt.tight_layout()
    plt.show()

#%% 6. Top 5 positive and top 5 negative PC1 loadings
loadings = pd.Series(pca.components_[0], index=X.columns).sort_values()
top_load = pd.concat([loadings.head(5), loadings.tail(5)])
print(top_load)
top_load.plot.barh()
plt.xlabel("PC1 loading")
plt.ylabel("Gene")
plt.title("Genes contributing most to PC1")
plt.tight_layout()
plt.show()

#%% 7. Choose K: elbow + silhouette (k-means on the top 10 PCs)
ks = range(2, 11)
inertia, sil = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(PCs)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(PCs, km.labels_))

plt.plot(ks, inertia, "o-")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia (within-cluster sum of squares)")
plt.title("Elbow plot")
plt.show()

plt.plot(ks, sil, "o-")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Silhouette score")
plt.title("Silhouette plot")
plt.show()
print("Silhouette by k:", dict(zip(ks, [round(s, 3) for s in sil])))

#%% 8. Hierarchical clustering (euclidean distance, ward linkage)
K = 3  # <-- SET THIS from your elbow / silhouette / dendrogram plots, then re-run from here
tree = linkage(PCs, method="ward", metric="euclidean")
hier_labels = fcluster(tree, t=K, criterion="maxclust")

cut = (tree[-K, 2] + tree[-(K - 1), 2]) / 2
dendrogram(tree, truncate_mode="lastp", p=30, color_threshold=cut, leaf_rotation=90, leaf_font_size=7)
plt.axhline(cut, color="k", linestyle="--", label=f"Cut at K = {K}")
plt.legend()
plt.xlabel("Samples per branch (tree truncated to 30 branches)")
plt.ylabel("Ward distance")
plt.title("Hierarchical clustering dendrogram")
plt.tight_layout()
plt.show()

plot_df = PCs[["PC1", "PC2"]].assign(cluster=hier_labels)
plt.figure(figsize=(8, 6))
sns.scatterplot(data=plot_df, x="PC1", y="PC2", hue="cluster", palette=sns.color_palette("tab10", K), s=20, alpha=0.7)
plt.xlabel(f"PC1 ({variance_explained[0]:.1f}%)")
plt.ylabel(f"PC2 ({variance_explained[1]:.1f}%)")
plt.legend(title="Cluster")
plt.title(f"Hierarchical clusters, K = {K}")
plt.tight_layout()
plt.show()

#%% 9. K-means clustering with chosen K
kmeans = KMeans(n_clusters=K, n_init=10, random_state=0).fit(PCs)
km_labels = kmeans.labels_
centroids = kmeans.cluster_centers_[:, :2]

plot_df = PCs[["PC1", "PC2"]].assign(cluster=km_labels)
plt.figure(figsize=(8, 6))
sns.scatterplot(data=plot_df, x="PC1", y="PC2", hue="cluster", palette=sns.color_palette("tab10", K), s=20, alpha=0.7)
plt.scatter(centroids[:, 0], centroids[:, 1], marker="X", s=150, color="black", edgecolor="white", label="Centroid", zorder=3)
plt.xlabel(f"PC1 ({variance_explained[0]:.1f}%)")
plt.ylabel(f"PC2 ({variance_explained[1]:.1f}%)")
plt.legend(title="Cluster")
plt.title(f"K-means clusters, K = {K}")
plt.tight_layout()
plt.show()

#%% 10. Fraction of each metadata label in each k-means cluster
for metadata_label in LABELS:
    ct = pd.crosstab(km_labels, metadata[metadata_label], normalize="index")
    plt.figure(figsize=(6, 4))
    sns.heatmap(ct, vmin=0, vmax=1, cmap="viridis", annot=True, fmt=".2f", cbar_kws={"label": "Fraction of cluster"})
    plt.xlabel(metadata_label); plt.ylabel("Cluster")
    plt.tight_layout()
    plt.show()