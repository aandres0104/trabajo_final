import streamlit as st
import pandas as pd
import joblib

# Configuración de página
st.set_page_config(
    page_title="Clasificador de Alquileres - Lima Metropolitana",
    page_icon="🏢",
    layout="wide"
)

# Cargar modelo entrenado
@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_rfchurn_tunning.joblib")

modelo = cargar_modelo()

st.title("🏢 Clasificador de Rango de Alquileres en Lima Metropolitana")
st.markdown(
    "Aplicación de Machine Learning (**Random Forest**) para clasificar si un inmueble "
    "pertenece al segmento **Estándar (≤ S/ 1,800)** o **Alto/Premium (> S/ 1,800)**."
)

tab1, tab2 = st.tabs(["Predicción Individual", "Predicción por Lotes (Excel)"])

# Lista de distritos presentes en la base
distritos_lista = [
    "Surquillo", "Jesús María", "Chorrillos", "San Miguel", "Pueblo Libre",
    "Santiago de Surco", "Lince", "Los Olivos", "Magdalena del Mar", "La Victoria",
    "Villa El Salvador", "San Martín de Porres", "La Molina", "Miraflores", "Comas",
    "Barranco", "Ate", "San Borja", "Breña", "Cercado de Lima",
    "San Juan de Miraflores", "Chaclacayo", "Lurín", "Carabayllo", "Pachacámac",
    "El Agustino", "Rímac", "Puente Piedra", "Cieneguilla", "Villa María del Triunfo",
    "Santa Rosa", "Independencia", "Punta Negra", "San Bartolo", "San Isidro",
    "San Luis", "Santa Anita"
]

tipos_inmueble = [
    "departamento", "casa", "mini departamento", "habitación", "cuarto", "No especificado"
]

with tab1:
    st.subheader("Características del Inmueble")
    col1, col2, col3 = st.columns(3)

    with col1:
        distrito = st.selectbox("Distrito", sorted(distritos_lista), index=sorted(distritos_lista).index("Surquillo"))
        tipo_inmueble = st.selectbox("Tipo de Inmueble", tipos_inmueble)
        area_total = st.number_input("Área Total (m²)", min_value=15.0, max_value=500.0, value=75.0, step=1.0)

    with col2:
        dormitorios = st.number_input("Dormitorios", min_value=1, max_value=10, value=2, step=1)
        banos = st.number_input("Baños", min_value=1.0, max_value=8.0, value=2.0, step=0.5)
        estacionamientos = st.number_input("Estacionamientos", min_value=0, max_value=5, value=1, step=1)

    with col3:
        st.markdown("**Equipamiento y Amenidades**")
        amoblado = st.checkbox("Amoblado")
        linea_blanca = st.checkbox("Línea Blanca")
        agua_caliente = st.checkbox("Agua Caliente")
        ascensor = st.checkbox("Ascensor")
        piscina = st.checkbox("Piscina")
        gimnasio = st.checkbox("Gimnasio")
        lavanderia = st.checkbox("Lavandería")
        seguridad = st.checkbox("Seguridad / Vigilancia")
        pet_friendly = st.checkbox("Pet Friendly")
        terraza = st.checkbox("Terraza")
        de_estreno = st.checkbox("De Estreno")

    if st.button("Predecir Segmento de Alquiler", type="primary"):
        datos_entrada = pd.DataFrame([{
            "distrito": distrito,
            "tipo_inmueble_homologado": tipo_inmueble,
            "area_total_m2": area_total,
            "dormitorios_num": dormitorios,
            "banos_num": banos,
            "estacionamientos_num": estacionamientos,
            "amoblado": int(amoblado),
            "linea_blanca": int(linea_blanca),
            "agua_caliente": int(agua_caliente),
            "ascensor": int(ascensor),
            "piscina": int(piscina),
            "gimnasio": int(gimnasio),
            "lavanderia": int(lavanderia),
            "seguridad": int(seguridad),
            "pet_friendly": int(pet_friendly),
            "terraza": int(terraza),
            "de_estreno": int(de_estreno)
        }])

        prediccion = modelo.predict(datos_entrada)[0]
        probabilidades = modelo.predict_proba(datos_entrada)[0]

        st.divider()
        if prediccion == 1:
            st.warning(f"**Resultado: Alquiler Alto / Premium (> S/ 1,800)** — Probabilidad: {probabilidades[1]:.1%}")
        else:
            st.success(f"**Resultado: Alquiler Económico / Estándar (≤ S/ 1,800)** — Probabilidad: {probabilidades[0]:.1%}")

with tab2:
    st.subheader("Carga Masiva desde Excel (datanueva.xlsx)")
    archivo_subido = st.file_uploader("Sube tu archivo Excel (.xlsx)", type=["xlsx"])

    if archivo_subido is not None:
        df_nuevo = pd.read_excel(archivo_subido)
        st.write("Vista previa de datos cargados:")
        st.dataframe(df_nuevo.head())

        if st.button("Ejecutar Predicción por Lotes"):
            preds = modelo.predict(df_nuevo)
            probs = modelo.predict_proba(df_nuevo)[:, 1]

            df_resultado = df_nuevo.copy()
            df_resultado["Prediccion_Clase"] = preds
            df_resultado["Segmento_Estimado"] = df_resultado["Prediccion_Clase"].map({
                0: "Estándar (<= S/ 1,800)",
                1: "Alto/Premium (> S/ 1,800)"
            })
            df_resultado["Probabilidad_Alto"] = (probs * 100).round(2)

            st.success("Predicciones generadas correctamente:")
            st.dataframe(df_resultado)
