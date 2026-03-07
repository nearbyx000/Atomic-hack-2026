import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

model = joblib.load('models/best_model.pkl')
class_names = ['Control', 'Endo HSP70', 'Exo HSP70']

test_file = '/home/baru/Atomic-Hack-2026/data/raw/control/mk1/cortex_control_1group_633nm_center1500_obj100_power100_1s_5acc_map35x15_step2_place4_1.txt'

df = pd.read_csv(test_file, sep='\t', comment='#',
                 names=['x', 'y', 'wave', 'intensity'])

coords, spectra = [], []
for (px, py), grp in df.groupby(['x', 'y']):
    s = grp.sort_values('wave')['intensity'].values[:1015]
    if len(s) >= 100:
        coords.append((px, py))
        spectra.append(s)

X = np.array(spectra, dtype=np.float32)
X_smooth = np.array([savgol_filter(row, 11, 3) for row in X])
X_norm = X_smooth / (X_smooth.max(axis=1, keepdims=True) + 1e-8)

preds = model.predict(X_norm)
probas = model.predict_proba(X_norm)

xs = np.array([c[0] for c in coords])
ys = np.array([c[1] for c in coords])

xs_unique = np.sort(np.unique(xs))
ys_unique = np.sort(np.unique(ys))
W, H = len(xs_unique), len(ys_unique)

x_idx = {v: i for i, v in enumerate(xs_unique)}
y_idx = {v: i for i, v in enumerate(ys_unique)}

pred_map = np.full((H, W), np.nan)
conf_map = np.full((H, W), np.nan)
proba_maps = [np.full((H, W), np.nan) for _ in range(3)]

for i, (px, py) in enumerate(coords):
    xi, yi = x_idx[px], y_idx[py]
    pred_map[yi, xi] = preds[i]
    conf_map[yi, xi] = probas[i].max()
    for c in range(3):
        proba_maps[c][yi, xi] = probas[i, c]

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Карта Рамановских спектров мозговой ткани', fontsize=14, fontweight='bold')

im = axes[0, 0].imshow(pred_map, cmap='RdYlBu', aspect='auto', interpolation='nearest')
axes[0, 0].set_title('Предсказанный класс')
cbar = plt.colorbar(im, ax=axes[0, 0], ticks=[0, 1, 2])
cbar.set_ticklabels(class_names)

im2 = axes[0, 1].imshow(conf_map, cmap='hot', aspect='auto', vmin=0, vmax=1)
axes[0, 1].set_title('Уверенность модели')
plt.colorbar(im2, ax=axes[0, 1])

counts = [(preds == i).sum() for i in range(3)]
axes[0, 2].bar(class_names, counts, color=['blue', 'red', 'green'], alpha=0.7)
axes[0, 2].set_title('Распределение классов')
axes[0, 2].set_ylabel('Количество точек')

cmaps = ['Blues', 'Reds', 'Greens']
for c in range(3):
    im_c = axes[1, c].imshow(proba_maps[c], cmap=cmaps[c],
                              aspect='auto', vmin=0, vmax=1)
    axes[1, c].set_title(f'Вероятность: {class_names[c]}')
    plt.colorbar(im_c, ax=axes[1, c])

plt.tight_layout()
plt.savefig('outputs/prediction_map.png', dpi=150, bbox_inches='tight')
print("Карта сохранена в outputs/prediction_map.png")