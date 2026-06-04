# ==============================================================
#  INFO1184 - Inteligencia de Negocios  |  Tarea 5
#  Dataset : CDC Diabetes Health Indicators (BRFSS 2015)
#  Generación de Gráficos Estratégicos para Informe LaTeX
# ==============================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

# Configuración visual
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({'figure.dpi': 150, 'font.size': 11})

# ==============================================================
# 1. CARGA DE DATOS
# ==============================================================
DATASET = 'diabetes_012_health_indicators_BRFSS2015.csv'
TARGET = 'Diabetes_012'

print("Cargando dataset...")
df = pd.read_csv(DATASET)

# ── GRÁFICO 1: Distribución de la variable objetivo (Contexto) ──
print("Generando fig01_distribucion_objetivo.png...")
fig, ax = plt.subplots(figsize=(8, 4))
counts = df[TARGET].value_counts().sort_index()
labels = ['Sin Diabetes (0)', 'Prediabetes (1)', 'Diabetes (2)']
colors = ['#4C9BE8', '#F0A500', '#E8694C']

bars = ax.bar(labels[:len(counts)], counts.values,
              color=colors[:len(counts)], edgecolor='white', linewidth=1.5)

for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 300,
            f'{val:,}\n({val/len(df)*100:.1f}%)',
            ha='center', va='bottom', fontsize=10)

ax.set_title('Distribución de la Variable Objetivo\n(Diabetes_012 — BRFSS 2015 · 3 clases)',
             fontsize=13, fontweight='bold')
ax.set_ylabel('Número de pacientes')
ax.set_ylim(0, counts.max() * 1.18)
plt.tight_layout()
plt.savefig('fig01_distribucion_objetivo.png', bbox_inches='tight')
plt.close()

# ==============================================================
# 2. PREPROCESAMIENTO
# ==============================================================
print("Preprocesando datos...")
FEATURES = ['BMI', 'GenHlth', 'MentHlth', 'PhysHlth', 'Age',
            'HighBP', 'HighChol', 'PhysActivity', 'Smoker', 'Income']

X = df[FEATURES].copy()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==============================================================
# 3. K-MEANS: DETERMINACIÓN DEL K ÓPTIMO
# ==============================================================
print("Calculando Método del Codo y Silhouette...")
np.random.seed(42)
SAMPLE_SIZE = 20_000
sample_idx = np.random.choice(len(X_scaled), size=SAMPLE_SIZE, replace=False)
X_sample = X_scaled[sample_idx]

inertias = []
silhouettes = []
K_RANGE = range(2, 11)

for k in K_RANGE:
    km = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
    km.fit(X_sample)
    inertias.append(km.inertia_)
    sil = silhouette_score(X_sample, km.labels_, sample_size=5_000, random_state=42)
    silhouettes.append(sil)

K_OPTIMO = list(K_RANGE)[silhouettes.index(max(silhouettes))]

# ── GRÁFICO 2: Codo y Silhouette (Justificación) ──
print("Generando fig05_codo_silhouette.png...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

ax1.plot(K_RANGE, inertias, 'o-', color='#4C9BE8', lw=2, ms=7)
ax1.set_title('Método del Codo (Elbow Method)', fontsize=12, fontweight='bold')
ax1.set_xlabel('Número de Clústeres (k)')
ax1.set_ylabel('Inercia (WCSS)')
ax1.grid(True, alpha=0.4)

ax2.plot(K_RANGE, silhouettes, 's-', color='#E8694C', lw=2, ms=7)
ax2.axvline(K_OPTIMO, color='green', ls='--', alpha=0.8, label=f'k óptimo = {K_OPTIMO}')
ax2.set_title('Coeficiente de Silhouette', fontsize=12, fontweight='bold')
ax2.set_xlabel('Número de Clústeres (k)')
ax2.set_ylabel('Silhouette Score')
ax2.legend()
ax2.grid(True, alpha=0.4)

fig.suptitle('Selección del K Óptimo para K-Means', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('fig05_codo_silhouette.png', bbox_inches='tight')
plt.close()

# ==============================================================
# 4. APLICACIÓN DEL MODELO FINAL Y PERFILADO
# ==============================================================
print(f"Aplicando K-Means con k={K_OPTIMO}...")
kmeans = KMeans(n_clusters=K_OPTIMO, init='k-means++', n_init=10, random_state=42)
df['Cluster'] = kmeans.fit_predict(X_scaled)
PALETTE = sns.color_palette("Set2", K_OPTIMO)

# ── GRÁFICO 3: Heatmap de Centroides (Características) ──
print("Generando fig07_centroides_heatmap.png...")
centroids_norm = pd.DataFrame(kmeans.cluster_centers_, columns=FEATURES)

fig, ax = plt.subplots(figsize=(11, 6))
sns.heatmap(centroids_norm.T, annot=True, fmt='.2f', cmap='RdYlGn_r', center=0, 
            linewidths=0.5, ax=ax, xticklabels=[f'Clúster {i}' for i in range(K_OPTIMO)])
ax.set_title('Perfil de Centroides por Clúster (valores normalizados)', fontsize=13, fontweight='bold')
ax.set_xlabel('Clúster')
ax.set_ylabel('Variable')
plt.tight_layout()
plt.savefig('fig07_centroides_heatmap.png', bbox_inches='tight')
plt.close()

# ── GRÁFICO 4: Prevalencia de Diabetes por Clúster (Impacto) ──
print("Generando fig08_diabetes_por_cluster.png...")
df['tiene_diabetes'] = (df[TARGET] > 0).astype(int)
diabetes_pct = df.groupby('Cluster')['tiene_diabetes'].mean().mul(100)

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar([f'Clúster {i}' for i in range(K_OPTIMO)], diabetes_pct.values,
              color=PALETTE, edgecolor='white', linewidth=1.5)

for bar, val in zip(bars, diabetes_pct.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4,
            f'{val:.1f}%', ha='center', va='bottom', fontweight='bold')

ax.set_title('Prevalencia de Diabetes y Prediabetes por Clúster', fontsize=13, fontweight='bold')
ax.set_ylabel('% con diagnóstico positivo')
ax.set_ylim(0, diabetes_pct.max() * 1.18)
plt.tight_layout()
plt.savefig('fig08_diabetes_por_cluster.png', bbox_inches='tight')
plt.close()

# Generación de resumen de datos
summary = df.groupby('Cluster')[FEATURES + [TARGET]].mean().round(3)
summary.T.to_csv('resumen_clusters.csv')

print("\nProceso finalizado. Las 4 imágenes estratégicas y el resumen han sido generados.")