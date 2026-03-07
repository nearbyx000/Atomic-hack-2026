import numpy as np
import joblib
import matplotlib.pyplot as plt

model = joblib.load('models/best_model.pkl')
WAVENUMBERS = np.linspace(800, 1800, 1015)

pca = model.named_steps['pca']
clf = model.named_steps['clf']

importances = clf.feature_importances_
importance_spectrum = np.abs(pca.components_.T @ importances)

plt.figure(figsize=(12, 5))
plt.plot(WAVENUMBERS, importance_spectrum, color='darkblue', linewidth=1.5)
plt.fill_between(WAVENUMBERS, importance_spectrum, alpha=0.3, color='blue')
plt.xlabel('Волновое число (см⁻¹)')
plt.ylabel('Важность')
plt.title('Информативные спектральные области')

top5_idx = np.argsort(importance_spectrum)[::-1][:5]
for idx in top5_idx:
    plt.axvline(WAVENUMBERS[idx], color='red', linestyle='--', alpha=0.7)
    plt.text(WAVENUMBERS[idx], importance_spectrum.max()*0.9,
             f'{WAVENUMBERS[idx]:.0f}', rotation=90, color='red', fontsize=8)

plt.tight_layout()
plt.savefig('outputs/important_peaks.png', dpi=150, bbox_inches='tight')
print("Сохранено в outputs/important_peaks.png")