import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Predicción de recompra Olist", page_icon="🛍️", layout="centered")

MODEL_DIR = Path(__file__).parent / "models"
MODEL_PATH = MODEL_DIR / "best_churn_model.joblib"
FEATURES_PATH = MODEL_DIR / "feature_columns.joblib"

st.title("🛍️ Predicción de recompra de clientes")
st.caption("Proyecto ACA 1 · Brazilian E-Commerce Public Dataset by Olist")

st.markdown("""
Esta aplicación estima la probabilidad de que un cliente realice una segunda compra
dentro de los 90 días posteriores a su primer pedido. La predicción es una ayuda
analítica y no garantiza el comportamiento futuro del cliente.
""")

if not MODEL_PATH.exists() or not FEATURES_PATH.exists():
    st.error("No se encontraron los archivos del modelo. Debes copiar best_churn_model.joblib y feature_columns.joblib en la carpeta models/.")
    st.info("En Google Colab, ejecuta la celda 11 y descarga ambos archivos desde /content/models.")
    st.stop()

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    features = joblib.load(FEATURES_PATH)
    return model, features

model, features = load_model()

with st.form("prediction_form"):
    st.subheader("Características del primer pedido")
    col1, col2 = st.columns(2)
    with col1:
        city = st.text_input("Ciudad del cliente", value="sao paulo").strip().lower()
        state = st.selectbox("Estado (UF)", ["SP", "RJ", "MG", "RS", "PR", "SC", "BA", "DF", "GO", "ES", "PE", "CE", "PA", "MT", "MS", "PB", "RN", "AL", "PI", "SE", "MA", "TO", "RO", "AM", "AC", "AP", "RR"])
        items = st.number_input("Cantidad de artículos", min_value=1, max_value=100, value=1)
        order_value = st.number_input("Valor de artículos (R$)", min_value=0.0, value=100.0, step=5.0)
        freight = st.number_input("Valor del flete (R$)", min_value=0.0, value=15.0, step=1.0)
    with col2:
        payment_value = st.number_input("Valor total pagado (R$)", min_value=0.0, value=115.0, step=5.0)
        installments = st.number_input("Cuotas de pago", min_value=1, max_value=24, value=1)
        methods = st.number_input("Cantidad de medios de pago", min_value=1, max_value=5, value=1)
        month = st.selectbox("Mes del pedido", list(range(1, 13)), index=5)
        weekday = st.selectbox("Día de la semana (0 lunes – 6 domingo)", list(range(7)), index=2)
        hour = st.slider("Hora del pedido", 0, 23, 14)
    submitted = st.form_submit_button("Calcular probabilidad", type="primary")

if submitted:
    row = {
        "customer_city": city,
        "customer_state": state,
        "first_order_items": int(items),
        "first_order_value": float(order_value),
        "first_order_freight": float(freight),
        "payment_value": float(payment_value),
        "payment_installments": int(installments),
        "payment_methods": int(methods),
        "first_order_month": int(month),
        "first_order_dayofweek": int(weekday),
        "first_order_hour": int(hour),
    }
    X = pd.DataFrame([row], columns=features)
    prediction = int(model.predict(X)[0])
    probability = float(model.predict_proba(X)[0, 1])

    st.divider()
    st.subheader("Resultado")
    st.metric("Probabilidad estimada de recompra en 90 días", f"{probability:.2%}")
    if prediction == 1:
        st.success("El modelo clasifica al cliente como probable recompra dentro de 90 días.")
    else:
        st.warning("El modelo no clasifica al cliente como probable recompra dentro de 90 días.")
    st.caption("La salida depende del umbral de clasificación configurado por el modelo y debe interpretarse teniendo en cuenta el desbalance de clases del conjunto de datos.")
