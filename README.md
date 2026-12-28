# SmartAssist Olist - Predicción de recompra

Aplicación Streamlit para estimar la probabilidad de recompra de un cliente dentro de los 90 días posteriores a su primer pedido.

## Contenido
- `app.py`: interfaz de predicción.
- `models/best_churn_model.joblib`: modelo entrenado seleccionado.
- `models/feature_columns.joblib`: columnas esperadas por el modelo.
- `models/model_comparison.csv`: comparación de los tres modelos.
- `requirements.txt`: dependencias con scikit-learn fijado a 1.6.1, versión usada al entrenar el modelo.
- `runtime.txt`: versión de Python sugerida para el despliegue.

## Ejecutar localmente
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Publicar en Streamlit Community Cloud
1. Descomprime este ZIP.
2. Sube el contenido de la carpeta `SmartAssist_Olist_Streamlit` a un repositorio de GitHub.
3. Entra a https://share.streamlit.io/ e inicia sesión con GitHub.
4. Selecciona **Create app**, el repositorio, la rama y `app.py`.
5. Pulsa **Deploy** y espera a que termine la instalación de dependencias.

No cambies ni elimines la carpeta `models/`: la aplicación necesita los dos archivos `.joblib` que contiene.

## Nota sobre el modelo
La predicción es una estimación basada en los datos y variables del primer pedido. No garantiza el comportamiento futuro del cliente. Las métricas deben interpretarse considerando el fuerte desbalance de clases observado en el conjunto de datos.
