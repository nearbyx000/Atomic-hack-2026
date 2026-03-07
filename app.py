import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
import os

st.set_page_config(page_title="HSP70 Raman Classifier", layout="wide")

WAVENUMBERS = np.linspace(800, 1800, 1015)
CLASS_NAMES = ['Control', 'Endo HSP70', 'Exo HSP70']
COLORS = ['blue', 'red', 'green']
BASE_PATH = '/home/baru/Atomic-Hack-2026/data/raw'

@st.cache_resource
def load_model():
    return joblib.load('models/best_model.pkl')

model = load_model()

def remove_baseline(spectrum):
    baseline = savgol_filter(spectrum, window_length=200, polyorder=2)
    return spectrum - baseline

def preprocess(spectrum):
    s = remove_baseline(spectrum.astype(np.float32))
    s = savgol_filter(s, 11, 3)
    s = s / (s.max() + 1e-8)
    return s

def load_file(filepath):
    df = pd.read_csv(filepath, sep='\t', comment='#',
                     names=['x', 'y', 'wave', 'intensity'])
    return df

st.title("🧠 Классификация тканей мозга по Рамановскому спектру")
st.caption("NuclearHack 2026 — HSP70 нейропротективные изменения")

st.sidebar.header("Входные данные")

mode = st.sidebar.radio("Режим", ["Загрузить файл", "Выбрать из датасета"])

df = None
filepath = None

if mode == "Загрузить файл":
    uploaded = st.sidebar.file_uploader("Загрузите .txt файл спектра", type='txt')
    if uploaded:
        df = pd.read_csv(uploaded, sep='\t', comment='#',
                         names=['x', 'y', 'wave', 'intensity'])

elif mode == "Выбрать из датасета":
    group = st.sidebar.selectbox("Группа", ['control', 'endo', 'exo'])
    group_path = os.path.join(BASE_PATH, group)
    animals = sorted(os.listdir(group_path))
    animal = st.sidebar.selectbox("Животное", animals)
    animal_path = os.path.join(group_path, animal)
    files = sorted([f for f in os.listdir(animal_path) if 'center1500' in f and f.endswith('.txt')])
    fname = st.sidebar.selectbox("Файл (регион)", files)
    filepath = os.path.join(animal_path, fname)
    df = load_file(filepath)

if df is not None:
    coords = sorted(df.groupby(['x', 'y']).groups.keys())
    coord_labels = [f"x={x:.1f}, y={y:.1f}" for x, y in coords]

    st.sidebar.subheader("Выбор пикселя")
    selected_idx = st.sidebar.selectbox("Пиксель", range(len(coords)),
                                         format_func=lambda i: coord_labels[i])
    px, py = coords[selected_idx]

    point_df = df[(df['x'] == px) & (df['y'] == py)].sort_values('wave')
    raw_spectrum = point_df['intensity'].values[:1015]
    wave_values = point_df['wave'].values[:1015]
    processed = preprocess(raw_spectrum)

    pred = model.predict([processed])[0]
    proba = model.predict_proba([processed])[0]

    st.divider()
    col1, col2, col3 = st.columns(3)
    col1.metric("Предсказание", CLASS_NAMES[pred])
    col2.metric("Уверенность", f"{proba[pred]:.1%}")
    col3.metric("Пиксель", f"x={px:.0f}, y={py:.0f}")

    if pred == 0:
        st.success("✅ Контрольная группа — признаков экспрессии HSP70 не обнаружено")
    elif pred == 1:
        st.warning("🔬 Эндогенная экспрессия HSP70")
    else:
        st.info("💉 Экзогенная экспрессия HSP70")

    st.divider()
    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Спектр", "🗺️ Карта", "📊 Таблица", "🔬 Важные пики"
    ])

    with tab1:
        fig, axes = plt.subplots(1, 2, figsize=(14, 4))
        axes[0].plot(wave_values, raw_spectrum, color='gray', linewidth=1, label='Исходный')
        axes[0].set_title('Исходный спектр')
        axes[0].set_xlabel('Волновое число (см⁻¹)')
        axes[0].set_ylabel('Интенсивность')
        axes[0].legend()

        axes[1].plot(WAVENUMBERS, processed, color='darkblue', linewidth=1, label='Обработанный')
        axes[1].set_title('После baseline removal + нормализации')
        axes[1].set_xlabel('Волновое число (см⁻¹)')
        axes[1].set_ylabel('Интенсивность')
        axes[1].legend()
        st.pyplot(fig)

        st.subheader("Вероятности классов")
        fig2, ax2 = plt.subplots(figsize=(6, 3))
        bars = ax2.bar(CLASS_NAMES, proba, color=COLORS, alpha=0.7)
        ax2.set_ylabel('Вероятность')
        ax2.set_ylim(0, 1)
        for bar, p in zip(bars, proba):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{p:.1%}', ha='center', fontsize=10)
        st.pyplot(fig2)

    with tab2:
        coords_all, spectra_all = [], []
        for (cx, cy), grp in df.groupby(['x', 'y']):
            s = grp.sort_values('wave')['intensity'].values[:1015]
            if len(s) >= 100:
                coords_all.append((cx, cy))
                spectra_all.append(preprocess(s))

        X_all = np.array(spectra_all)
        preds_all = model.predict(X_all)
        probas_all = model.predict_proba(X_all)

        xs = np.array([c[0] for c in coords_all])
        ys = np.array([c[1] for c in coords_all])
        xs_u = np.sort(np.unique(xs))
        ys_u = np.sort(np.unique(ys))
        W, H = len(xs_u), len(ys_u)
        xi = {v: i for i, v in enumerate(xs_u)}
        yi = {v: i for i, v in enumerate(ys_u)}

        pred_map = np.full((H, W), np.nan)
        conf_map = np.full((H, W), np.nan)

        for i, (cx, cy) in enumerate(coords_all):
            pred_map[yi[cy], xi[cx]] = preds_all[i]
            conf_map[yi[cy], xi[cx]] = probas_all[i].max()

        selected_wave = st.slider(
            "Волновое число для карты интенсивности (см⁻¹)",
            int(WAVENUMBERS.min()), int(WAVENUMBERS.max()), 976
        )
        wave_idx = np.argmin(np.abs(WAVENUMBERS - selected_wave))
        intensity_map = np.full((H, W), np.nan)
        for i, (cx, cy) in enumerate(coords_all):
            intensity_map[yi[cy], xi[cx]] = spectra_all[i][wave_idx]

        fig3, axes3 = plt.subplots(1, 3, figsize=(16, 5))

        im1 = axes3[0].imshow(pred_map, cmap='RdYlBu', aspect='auto')
        axes3[0].set_title('Предсказанный класс')
        cbar1 = plt.colorbar(im1, ax=axes3[0], ticks=[0, 1, 2])
        cbar1.set_ticklabels(CLASS_NAMES)

        im2 = axes3[1].imshow(conf_map, cmap='hot', aspect='auto', vmin=0, vmax=1)
        axes3[1].set_title('Уверенность модели')
        plt.colorbar(im2, ax=axes3[1])

        im3 = axes3[2].imshow(intensity_map, cmap='viridis', aspect='auto')
        axes3[2].set_title(f'Интенсивность при {selected_wave} см⁻¹')
        plt.colorbar(im3, ax=axes3[2])

        axes3[0].scatter([xi[px]], [yi[py]], c='yellow', s=100, marker='*', zorder=5)
        axes3[1].scatter([xi[px]], [yi[py]], c='yellow', s=100, marker='*', zorder=5)
        axes3[2].scatter([xi[px]], [yi[py]], c='yellow', s=100, marker='*', zorder=5)

        st.pyplot(fig3)
        st.caption("⭐ Жёлтая звезда — выбранный пиксель")

    with tab3:
        st.subheader("Спектр выбранной точки")
        table_df = pd.DataFrame({
            'Волновое число (см⁻¹)': wave_values,
            'Интенсивность (исходная)': raw_spectrum,
            'Интенсивность (обработанная)': processed
        })
        st.dataframe(table_df.style.format({
            'Волновое число (см⁻¹)': '{:.2f}',
            'Интенсивность (исходная)': '{:.2f}',
            'Интенсивность (обработанная)': '{:.4f}'
        }), height=400)
        st.download_button(
            "Скачать CSV",
            table_df.to_csv(index=False),
            file_name=f"spectrum_x{px:.0f}_y{py:.0f}.csv"
        )

    with tab4:
        pca = model.named_steps['pca']
        clf = model.named_steps['clf']
        importances = clf.feature_importances_
        importance_spectrum = np.abs(pca.components_.T @ importances)

        top5_idx = np.argsort(importance_spectrum)[::-1][:5]
        top5_waves = WAVENUMBERS[top5_idx]

        fig4, ax4 = plt.subplots(figsize=(12, 4))
        ax4.plot(WAVENUMBERS, importance_spectrum, color='darkblue', linewidth=1.5)
        ax4.fill_between(WAVENUMBERS, importance_spectrum, alpha=0.3, color='blue')
        for idx in top5_idx:
            ax4.axvline(WAVENUMBERS[idx], color='red', linestyle='--', alpha=0.7)
            ax4.text(WAVENUMBERS[idx], importance_spectrum.max()*0.85,
                    f'{WAVENUMBERS[idx]:.0f}', rotation=90, color='red', fontsize=9)
        ax4.set_xlabel('Волновое число (см⁻¹)')
        ax4.set_ylabel('Важность')
        ax4.set_title('Информативные спектральные области')
        st.pyplot(fig4)

        st.subheader("Топ-5 информативных пиков")
        peaks_df = pd.DataFrame({
            'Волновое число (см⁻¹)': top5_waves,
            'Важность': importance_spectrum[top5_idx],
            'Биологическое значение': [
                'Фосфатные группы ДНК/РНК' if 960 < w < 990 else
                'C-O связи липидов' if 1100 < w < 1130 else
                'Амидные связи белков' if 1200 < w < 1300 else
                'CH₂ деформация липидов' if 1430 < w < 1470 else
                'Амид I (α-спираль белков)' if 1640 < w < 1680 else
                'Неизвестно'
                for w in top5_waves
            ]
        })
        st.dataframe(peaks_df.style.format({
            'Волновое число (см⁻¹)': '{:.1f}',
            'Важность': '{:.4f}'
        }))

    st.divider()
    st.caption("Модель: XGBoost + PCA | Accuracy: 0.81 | NuclearHack 2026")