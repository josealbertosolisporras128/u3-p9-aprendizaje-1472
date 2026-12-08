import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.preprocessing import StandardScaler

os.makedirs("datos", exist_ok=True)
np.random.seed(42)
print("jose solis nc 1472")

# 1. Tus datos de películas
datos_peliculas = {
    "Movie_ID": [f"MOV-{i:03d}" for i in range(1, 13)],
    "Presupuesto_Millones": [2, 3, 1.5, 4, 180, 220, 200, 250, 35, 45, 30, 40],
    "Recaudacion_Millones": [8, 12, 6, 15, 750, 920, 850, 1100, 95, 120, 85, 110],
    "Genero": [
        "Cine Indie", "Documental", "Cine Arte", "Terror Bajo Costo",
        "Superhéroes", "Ciencia Ficción", "Blockbuster", "Superhéroes",
        "Comedia", "Drama", "Romance", "Comedia"
    ]
}

df = pd.DataFrame(datos_peliculas)

# Categorías reales ocultas:
# 0 = Bajo Presupuesto (indices 0-3)
# 1 = Presupuesto Medio (indices 8-11)
# 2 = Mega Producción / Blockbuster (indices 4-7)
etiquetas_reales = np.array([0, 0, 0, 0, 2, 2, 2, 2, 1, 1, 1, 1])

# Simulamos la realidad: ocultamos el 75% de las etiquetas asignándoles -1
etiquetas_semisupervisadas = np.full(len(df), -1)
indices_conocidos = [0, 4, 8]  # Solo 1 película conocida de cada tipo
etiquetas_semisupervisadas[indices_conocidos] = etiquetas_reales[indices_conocidos]

df["Etiqueta_Conocida"] = etiquetas_semisupervisadas

df.to_csv("datos/peliculas.csv", index=False)
print("--- RESUMEN DE ETIQUETAS INICIALES ---")
print(df["Etiqueta_Conocida"].value_counts().rename({
    -1: "Sin Etiquetar (-1)",
    0: "Bajo Presupuesto (0)",
    1: "Presupuesto Medio (1)",
    2: "Mega Producción (2)"
}))

# Características numéricas para entrenar
X = df[["Presupuesto_Millones", "Recaudacion_Millones"]]
y_semi = df["Etiqueta_Conocida"]

scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# 2. Definimos el algoritmo base
modelo_base = RandomForestClassifier(n_estimators=100, random_state=42)

# 3. Lo convertimos en semisupervisado (threshold=0.85 exige 85% de seguridad)
modelo_semisupervisado = SelfTrainingClassifier(
    estimator=modelo_base,
    threshold=0.85,
    verbose=True
)

# 4. Entrenamos combinando los 3 datos etiquetados y los 9 sin etiquetar
modelo_semisupervisado.fit(X_escalado, y_semi)

# Obtenemos las etiquetas finales aprendidas para toda la tabla
df["Prediccion_Final"] = modelo_semisupervisado.predict(X_escalado)
mapa_categorias = {
    0: "Bajo Presupuesto",
    1: "Presupuesto Medio",
    2: "Mega Producción"
}
df["Categoria_Final"] = df["Prediccion_Final"].map(mapa_categorias)

print("\n--- RESULTADOS TRAS EL AUTO-ENTRENAMIENTO ---")
print(df["Categoria_Final"].value_counts())

print("\nPelículas clasificadas automáticamente por el modelo:")
peliculas_descubiertas = df[df["Etiqueta_Conocida"] == -1]
print(peliculas_descubiertas[["Movie_ID", "Genero", "Presupuesto_Millones", "Recaudacion_Millones", "Categoria_Final"]])

# 5. Gráficas comparativas
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Gráfica 1: Lo que se sabía al principio
sns.scatterplot(
    data=df, x="Presupuesto_Millones", y="Recaudacion_Millones",
    hue="Etiqueta_Conocida",
    palette={-1: "lightgray", 0: "mediumseagreen", 1: "dodgerblue", 2: "crimson"},
    s=120, ax=axes[0]
)
axes[0].set_title("1. Datos Iniciales (75% Sin Etiquetar en Gris)")
axes[0].set_xlabel("Presupuesto (Millones USD)")
axes[0].set_ylabel("Recaudación (Millones USD)")

# Gráfica 2: Lo que descubrió el modelo semisupervisado
sns.scatterplot(
    data=df, x="Presupuesto_Millones", y="Recaudacion_Millones",
    hue="Categoria_Final",
    palette={"Bajo Presupuesto": "mediumseagreen", "Presupuesto Medio": "dodgerblue", "Mega Producción": "crimson"},
    s=120, ax=axes[1]
)
axes[1].set_title("2. Resultado Semisupervisado (Categorías Propagadas)")
axes[1].set_xlabel("Presupuesto (Millones USD)")
axes[1].set_ylabel("Recaudación (Millones USD)")

plt.tight_layout()
plt.savefig("grafica_peliculas_1472.png", dpi=300)
plt.show()
print("jose solis nc 1472")