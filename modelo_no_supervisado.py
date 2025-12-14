"""
Modelo de Aprendizaje No Supervisado - TransMilenio
Agrupamiento de Estaciones usando K-Means
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

print("="*60)
print("🚍 CLUSTERING DE ESTACIONES - TRANSMILENIO")
print("="*60)

# ----------------------------------------------------------
# 1. CARGAR DATOS
# ----------------------------------------------------------
print("\n📂 Cargando datos de estaciones...")
df = pd.read_csv('../datos/estaciones_transmilenio.csv')

print(f"✅ Datos cargados: {len(df)} estaciones")
print(f"\n📊 Datos de estaciones:")
print(df)

# ----------------------------------------------------------
# 2. PREPROCESAMIENTO
# ----------------------------------------------------------
print("\n🔧 Preprocesamiento de datos...")

# Seleccionar características numéricas para clustering
caracteristicas = ['pasajeros_manana', 'pasajeros_mediodia', 
                  'pasajeros_tarde', 'pasajeros_noche',
                  'num_rutas', 'transbordos_dia', 'distancia_centro']

X = df[caracteristicas]

print(f"✅ Características seleccionadas:")
print(caracteristicas)

# Normalizar datos (importante para K-Means)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("✅ Datos normalizados")

# ----------------------------------------------------------
# 3. MÉTODO DEL CODO (para encontrar K óptimo)
# ----------------------------------------------------------
print("\n📈 Calculando método del codo...")

inertias = []
K_range = range(2, 7)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)

# Visualizar método del codo
plt.figure(figsize=(8, 5))
plt.plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
plt.xlabel('Número de Clusters (K)', fontsize=12)
plt.ylabel('Inercia', fontsize=12)
plt.title('Método del Codo - Selección de K Óptimo', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.xticks(K_range)
plt.savefig('metodo_codo.png', dpi=300, bbox_inches='tight')
print("✅ Gráfica guardada: metodo_codo.png")

# ----------------------------------------------------------
# 4. APLICAR K-MEANS (K=3)
# ----------------------------------------------------------
print("\n🤖 Aplicando K-Means con K=3...")

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

# Agregar clusters al dataframe
df['cluster'] = clusters

print("✅ Clustering completado!")

# ----------------------------------------------------------
# 5. EVALUAR MÉTRICAS
# ----------------------------------------------------------
print("\n" + "="*60)
print("📊 MÉTRICAS DE EVALUACIÓN")
print("="*60)

# Silhouette Score
silhouette = silhouette_score(X_scaled, clusters)
print(f"\n🎯 Silhouette Score: {silhouette:.3f}")
print("   (Valores cercanos a 1 indican buenos clusters)")

# Distribución de estaciones por cluster
print(f"\n📈 Distribución de estaciones por cluster:")
print(df['cluster'].value_counts().sort_index())

# ----------------------------------------------------------
# 6. ANALIZAR CLUSTERS
# ----------------------------------------------------------
print("\n" + "="*60)
print("🔍 ANÁLISIS DE CLUSTERS")
print("="*60)

for cluster_id in sorted(df['cluster'].unique()):
    print(f"\n{'='*60}")
    print(f"CLUSTER {cluster_id}")
    print(f"{'='*60}")
    
    cluster_data = df[df['cluster'] == cluster_id]
    print(f"\n🚏 Estaciones: {', '.join(cluster_data['estacion'].values)}")
    
    print(f"\n📊 Características promedio:")
    for col in caracteristicas:
        promedio = cluster_data[col].mean()
        print(f"   {col}: {promedio:.0f}")

# ----------------------------------------------------------
# 7. VISUALIZACIONES
# ----------------------------------------------------------
print("\n🎨 Generando visualizaciones...")

# Crear figura con múltiples gráficas
fig = plt.figure(figsize=(16, 10))

# Gráfica 1: Pasajeros por franja horaria
ax1 = plt.subplot(2, 2, 1)
df_plot = df.set_index('estacion')[['pasajeros_manana', 'pasajeros_mediodia', 
                                     'pasajeros_tarde', 'pasajeros_noche']]
df_plot.plot(kind='bar', ax=ax1, colormap='viridis')
ax1.set_title('Pasajeros por Franja Horaria', fontsize=12, fontweight='bold')
ax1.set_ylabel('Número de Pasajeros')
ax1.set_xlabel('Estación')
ax1.legend(['Mañana', 'Mediodía', 'Tarde', 'Noche'])
ax1.tick_params(axis='x', rotation=0)

# Gráfica 2: Clusters por estación
ax2 = plt.subplot(2, 2, 2)
colors = ['red', 'green', 'blue']
for i, cluster_id in enumerate(sorted(df['cluster'].unique())):
    cluster_data = df[df['cluster'] == cluster_id]
    ax2.scatter(cluster_data.index, cluster_data['pasajeros_tarde'], 
               s=200, c=colors[i], label=f'Cluster {cluster_id}', alpha=0.6, edgecolors='black')
    
    for idx, row in cluster_data.iterrows():
        ax2.text(idx, row['pasajeros_tarde'], row['estacion'], 
                ha='center', va='center', fontweight='bold')

ax2.set_title('Clusters de Estaciones', fontsize=12, fontweight='bold')
ax2.set_ylabel('Pasajeros en Tarde (hora pico)')
ax2.set_xlabel('Índice de Estación')
ax2.legend()
ax2.grid(True, alpha=0.3)

# Gráfica 3: Heatmap de características por cluster
ax3 = plt.subplot(2, 2, 3)
cluster_means = df.groupby('cluster')[caracteristicas].mean()
sns.heatmap(cluster_means.T, annot=True, fmt='.0f', cmap='YlOrRd', ax=ax3, cbar_kws={'label': 'Valor'})
ax3.set_title('Características Promedio por Cluster', fontsize=12, fontweight='bold')
ax3.set_xlabel('Cluster')
ax3.set_ylabel('Característica')

# Gráfica 4: Distancia al centro vs Pasajeros
ax4 = plt.subplot(2, 2, 4)
for i, cluster_id in enumerate(sorted(df['cluster'].unique())):
    cluster_data = df[df['cluster'] == cluster_id]
    ax4.scatter(cluster_data['distancia_centro'], 
               cluster_data['pasajeros_tarde'],
               s=300, c=colors[i], label=f'Cluster {cluster_id}', 
               alpha=0.6, edgecolors='black')
    
    for idx, row in cluster_data.iterrows():
        ax4.text(row['distancia_centro'], row['pasajeros_tarde'], 
                row['estacion'], ha='center', va='center', fontweight='bold', fontsize=9)

ax4.set_title('Distancia al Centro vs Pasajeros (Tarde)', fontsize=12, fontweight='bold')
ax4.set_xlabel('Distancia al Centro (km)')
ax4.set_ylabel('Pasajeros en Tarde')
ax4.legend()
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('analisis_clustering.png', dpi=300, bbox_inches='tight')
print("✅ Gráfica guardada: analisis_clustering.png")

# ----------------------------------------------------------
# 8. INTERPRETACIÓN DE CLUSTERS
# ----------------------------------------------------------
print("\n" + "="*60)
print("📝 INTERPRETACIÓN DE CLUSTERS")
print("="*60)

# Definir nombres descriptivos basados en características
cluster_names = {}
for cluster_id in sorted(df['cluster'].unique()):
    cluster_data = df[df['cluster'] == cluster_id]
    avg_pasajeros = cluster_data['pasajeros_tarde'].mean()
    avg_distancia = cluster_data['distancia_centro'].mean()
    
    if avg_pasajeros > 1400:
        nombre = "🏙️ ESTACIONES DE ALTO TRÁFICO (Zona Central)"
    elif avg_distancia > 7:
        nombre = "🏘️ ESTACIONES PERIFÉRICAS (Bajo Tráfico)"
    else:
        nombre = "🏢 ESTACIONES INTERMEDIAS (Tráfico Medio)"
    
    cluster_names[cluster_id] = nombre

print("\n🔍 Clasificación de estaciones:")
for cluster_id in sorted(df['cluster'].unique()):
    cluster_data = df[df['cluster'] == cluster_id]
    print(f"\n{cluster_names[cluster_id]}")
    print(f"   Estaciones: {', '.join(cluster_data['estacion'].values)}")
    print(f"   Pasajeros promedio (tarde): {cluster_data['pasajeros_tarde'].mean():.0f}")
    print(f"   Distancia promedio al centro: {cluster_data['distancia_centro'].mean():.1f} km")

# ----------------------------------------------------------
# 9. CONCLUSIONES
# ----------------------------------------------------------
print("\n" + "="*60)
print("📝 CONCLUSIONES")
print("="*60)

print(f"""
✅ Se identificaron {len(df['cluster'].unique())} grupos de estaciones con características similares

🎯 Silhouette Score: {silhouette:.3f} - Indica una separación {'buena' if silhouette > 0.5 else 'aceptable'} entre clusters

💡 Aplicaciones prácticas:
   - Asignación de recursos según demanda de cada grupo
   - Planificación de mantenimiento diferenciado
   - Estrategias de marketing personalizadas por tipo de estación
   - Optimización de frecuencias de buses según cluster

📊 El clustering reveló patrones claros:
   - Estaciones centrales: Alto tráfico, muchas rutas
   - Estaciones periféricas: Bajo tráfico, pocas rutas  
   - Estaciones intermedias: Tráfico y servicios moderados
""")

print("="*60)
print("✅ PROCESO COMPLETADO")
print("="*60)