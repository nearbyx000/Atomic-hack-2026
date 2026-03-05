import numpy as np
import pandas as pd
import os
import joblib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GroupKFold
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, RocCurveDisplay

from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.signal import savgol_filter
import xgboost as xgb

base_path = 'data/raw/'

label_map = {
    'A': 1, 'A-S': 1,
    'G': 1, 'G-S': 1,
    'ZAM': 1, 'ZAM-S': 1,
    'HF': 0, 'HF-S': 0,
    'MEL': 0, 'MEL-S': 0,
}

X, y, groups = [], [], []
file_id = 0

for folder, label in label_map.items():
    folder_path = os.path.join(base_path, folder)
    if not os.path.exists(folder_path):
        print(f"Папка {folder} не найдена, пропускаем")
        continue

    for filename in os.listdir(folder_path):
        if not filename.endswith('.csv'):
            continue
        df = pd.read_csv(os.path.join(folder_path, filename), header=None)
        for i in range(len(df)):
            X.append(df.iloc[i].values)
            y.append(label)
            groups.append(file_id)
        file_id += 1

X = np.array(X, dtype=np.float32)
y = np.array(y)
groups = np.array(groups)

print(f"Всего спектров: {len(X)}")
print(f"Рак (1): {(y==1).sum()}, Норма (0): {(y==0).sum()}")

X_smooth = np.array([savgol_filter(row, 11, 3) for row in X])
X = X_smooth / (X_smooth.max(axis=1, keepdims=True) + 1e-8)
from sklearn.ensemble import IsolationForest

iso = IsolationForest(contamination=0.01, random_state=42)
mask = iso.fit_predict(X) == 1
X = X[mask]
y = y[mask]
groups = groups[mask]
print(f"Убрано выбросов: {(~mask).sum()}, осталось: {mask.sum()}")


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

gkf = GroupKFold(n_splits=5)

print("\nПодбор PCA компонент:")
for n in [20, 50, 100, 200]:
    pipe = Pipeline([
        ('pca', PCA(n_components=n)),
        ('clf', xgb.XGBClassifier(n_estimators=300, random_state=42, eval_metric='logloss'))
    ])
    scores = cross_val_score(pipe, X, y, cv=gkf, groups=groups, scoring='f1_weighted')
    print(f"  n={n}: {scores.mean():.3f} ± {scores.std():.3f}")

models = {
    'RF + PCA': Pipeline([
        ('pca', PCA(n_components=50)),
        ('clf', RandomForestClassifier(n_estimators=200, random_state=42))
    ]),
    'XGB + PCA': Pipeline([
        ('pca', PCA(n_components=50)),
        ('clf', xgb.XGBClassifier(n_estimators=300, random_state=42, eval_metric='logloss'))
    ]),
    'SVM + PCA': Pipeline([
        ('scaler', StandardScaler()),
        ('pca', PCA(n_components=50)),
        ('clf', SVC(kernel='rbf', C=10, probability=True, random_state=42))
    ]),
}

print("\nСравнение моделей:")
best_score, best_name = 0.0, ''

for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=gkf, groups=groups, scoring='f1_weighted')
    print(f"  {name}: {scores.mean():.3f} ± {scores.std():.3f}")
    if scores.mean() > best_score:
        best_score = scores.mean()
        best_name = name

print(f"\nЛучшая модель: {best_name} ({best_score:.3f})")

best_model = models[best_name]
best_model.fit(X_train, y_train)
print(classification_report(y_test, best_model.predict(X_test), target_names=['Норма', 'Рак']))

os.makedirs('models', exist_ok=True)
os.makedirs('outputs', exist_ok=True)
joblib.dump(best_model, 'models/best_model.pkl')

WAVENUMBERS = np.linspace(100, 4278, 2090)

plt.figure(figsize=(12, 5))
plt.plot(WAVENUMBERS, X[y==0].mean(axis=0), label='Норма', color='blue', linewidth=1.5)
plt.plot(WAVENUMBERS, X[y==1].mean(axis=0), label='Рак', color='red', linewidth=1.5)
plt.xlabel('Волновое число (см⁻¹)')
plt.ylabel('Интенсивность')
plt.title('Средние Рамановские спектры')
plt.legend()
plt.savefig('outputs/mean_spectra.png', dpi=150, bbox_inches='tight')

pca_vis = PCA(n_components=2).fit_transform(X)
plt.figure(figsize=(8, 6))
plt.scatter(pca_vis[y==0, 0], pca_vis[y==0, 1], label='Норма', alpha=0.5, s=10, color='blue')
plt.scatter(pca_vis[y==1, 0], pca_vis[y==1, 1], label='Рак', alpha=0.5, s=10, color='red')
plt.legend()
plt.title('PCA: разделимость классов')
plt.savefig('outputs/pca_scatter.png', dpi=150, bbox_inches='tight')

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
ConfusionMatrixDisplay.from_estimator(best_model, X_test, y_test,
    display_labels=['Норма', 'Рак'], cmap='Blues', ax=axes[0])
RocCurveDisplay.from_estimator(best_model, X_test, y_test,
    ax=axes[1], color='darkorange')
axes[1].plot([0, 1], [0, 1], 'k--')
plt.tight_layout()
plt.savefig('outputs/results.png', dpi=150, bbox_inches='tight')

print("Готово! Графики сохранены в outputs/")