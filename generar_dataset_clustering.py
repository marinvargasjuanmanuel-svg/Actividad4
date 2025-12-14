"""
Generador de Dataset para Clustering - TransMilenio
Actividad 4: Agrupamiento de Estaciones
"""

import pandas as pd
import numpy as np

np.random.seed(42)

print("🚍 Generando dataset de estaciones TransMilenio...")

# Datos de las 6 estaciones (A, B, C, D, E, F)
estaciones = {
    'estacion': ['A', 'B', 'C', 'D', 'E', 'F'],
    
    # Pasajeros promedio por franja horaria
    'pasajeros_manana': [1200, 800, 1500, 1100, 900, 600],      # 6-10 AM
    'pasajeros_mediodia': [800, 600, 1200, 900, 700, 400],      # 11-2 PM
    'pasajeros_tarde': [1500, 900, 1800, 1300, 1000, 700],      # 3-7 PM
    'pasajeros_noche': [400, 300, 600, 500, 350, 200],          # 8-10 PM
    
    # Características adicionales
    'num_rutas': [5, 3, 6, 4, 3, 2],                           # Rutas que pasan
    'transbordos_dia': [300, 150, 400, 250, 180, 100],         # Transbordos promedio
    'distancia_centro': [2.5, 8.0, 1.0, 3.5, 6.0, 10.0],       # km al centro
}

df = pd.DataFrame(estaciones)

# Guardar CSV
df.to_csv('estaciones_transmilenio.csv', index=False)

print("✅ Dataset de estaciones generado!")
print(f"\n📊 Estaciones creadas: {len(df)}")
print(f"\n🔍 Datos generados:")
print(df)
print(f"\n💾 Archivo guardado: estaciones_transmilenio.csv")