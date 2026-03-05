import streamlit as st
import numpy as np
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

WAVENUMBERS = np.linspace(100, 4278, 2090)

@st.cache_resource
def load_model():
    return joblib.load('models/best_model.pkl')

model = load_model()

st.title("🔬 Диагностика по Рамановскому спектру")

uploaded = st.file_uploader("Загрузите CSV файл со спектром", type='csv')

if uploaded:
    df = pd.read_csv(uploaded, header=None)
    spectrum = df.iloc[0].values.astype(np.float32)

    spectrum_smooth = savgol_filter(spectrum, 11, 3)
    spectrum_norm = spectrum_smooth / (spectrum_smooth.max() + 1e-8)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(WAVENUMBERS, spectrum_norm, linewidth=1, color='steelblue')
    ax.set_xlabel('Волновое число (см⁻¹)')
    ax.set_ylabel('Интенсивность')
    ax.set_title('Загруженный спектр')
    st.pyplot(fig)

    proba = model.predict_proba([spectrum_norm])[0]
    pred = model.predict([spectrum_norm])[0]

    col1, col2 = st.columns(2)
    col1.metric("Вероятность нормы", f"{proba[0]:.1%}")
    col2.metric("Вероятность рака", f"{proba[1]:.1%}")

    if pred == 1:
        st.error("⚠️ Обнаружены признаки опухолевой ткани")
    else:
        st.success("✅ Признаки злокачественных клеток не обнаружены")

    st.caption("Результат носит исследовательский характер")