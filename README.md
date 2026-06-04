# TI5_INFO1184 — Tarea 5: K-Means Clustering sobre CDC BRFSS 2015

**Curso:** INFO1184 — Inteligencia de Negocios | Semestre I-2026  
**Integrantes:** Patricio Valdés, Enzo Mancilla, Débora Vizama

## Descripción
Identificación de perfiles de riesgo en pacientes con diabetes mediante K-Means Clustering
sobre el dataset CDC Diabetes Health Indicators (BRFSS 2015), aplicando la metodología CRISP-DM en sus fases 1 a 5.

## Requisitos
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## Uso
1. Descarga el dataset desde [Kaggle](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset)
2. Coloca `diabetes_012_health_indicators_BRFSS2015.csv` en la misma carpeta que `analisis.py`
3. Ejecuta:
```bash
python analisis.py
```

## Archivos generados
| Archivo | Descripción |
|---|---|
| `fig01_distribucion_objetivo.png` | Distribución de la variable objetivo |
| `fig05_codo_silhouette.png` | Método del codo y Silhouette |
| `fig07_centroides_heatmap.png` | Perfil de centroides por clúster |
| `fig08_diabetes_por_cluster.png` | Prevalencia de diabetes por clúster |
| `resumen_clusters.csv` | Medias por clúster exportadas |