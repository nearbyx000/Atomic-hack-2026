import numpy as np
import pandas as pd
import os
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, GroupKFold
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.signal import savgol_filter
import xgboost as xgb

base_path = '/home/baru/Atomic-Hack-2026/data/raw'

label_map = {'control': 0, 'endo': 1, 'exo': 2}
class_names = ['Control', 'Endo HSP70', 'Exo HSP70']

X, y, groups = [], [], []
file_id = 0

for class_name, label in label_map.items():
    class_path = os.path.join(base_path, class_name)

    for animal_folder in sorted(os.listdir(class_path)):
        animal_path = os.path.join(class_path, animal_folder)
        if not os.path.isdir(animal_path):
            continue

        files_1500 = sorted([
            f for f in os.listdir(animal_path)
            if 'center1500' in f and f.endswith('.txt')
        ])

        for fname in files_1500:
            filepath = os.path.join(animal_path, fname)
            try:
                df = pd.read_csv(filepath, sep='\t', comment='#',
                                 names=['x', 'y', 'wave', 'intensity'])

                avg = df.groupby('wave')['intensity'].mean().sort_index().values
                if len(avg) >= 100:
                    X.append(avg)
                    y.append(label)
                    groups.append(file_id)

                for (px, py), grp in list(df.groupby(['x', 'y']))[::10]:
                    s = grp.sort_values('wave')['intensity'].values
                    if len(s) >= 100:
                        X.append(s)
                        y.append(label)
                        groups.append(file_id)

            except Exception as e:
                print(f"Ошибка в {fname}: {e}")

            file_id += 1

        print(f"  {class_name}/{animal_folder}: загружено")

min_len = min(len(s) for s in X)
X_raw = np.array([s[:min_len] for s in X], dtype=np.float32)
y = np.array(y)
groups = np.array(groups)

print(f"\nВсего спектров: {len(X_raw)}")
print(f"Размер спектра: {X_raw.shape[1]}")
print(f"Control: {(y==0).sum()}, Endo: {(y==1).sum()}, Exo: {(y==2).sum()}")

X_smooth = np.array([savgol_filter(row, 11, 3) for row in X_raw])
X = X_smooth / (X_smooth.max(axis=1, keepdims=True) + 1e-8)
print("Предобработка выполнена!")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Обучение: {len(X_train)}, Тест: {len(X_test)}")

model = Pipeline([
    ('scaler', StandardScaler()),
    ('pca', PCA(n_components=50)),
    ('clf', xgb.XGBClassifier(
        n_estimators=1000,
        max_depth=10,
        learning_rate=0.02,
        subsample=0.8,
        colsample_bytree=0.6,
        min_child_weight=5,
        gamma=0.1,
        reg_alpha=0.1,
        reg_lambda=1.0,
        eval_metric='mlogloss',
        random_state=42,
        n_jobs=-1
    ))
])

gkf = GroupKFold(n_splits=5)

print("\nCross-validation...")
scores = cross_val_score(model, X, y, cv=gkf, groups=groups, scoring='f1_weighted')
print(f"CV f1: {scores.mean():.3f} ± {scores.std():.3f}")

model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("\n" + classification_report(y_test, y_pred, target_names=class_names))

os.makedirs('models', exist_ok=True)
os.makedirs('outputs', exist_ok=True)
joblib.dump(model, 'models/best_model.pkl')
print("Модель сохранена!")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for label_id, name, color in zip([0, 1, 2], class_names, ['blue', 'red', 'green']):
    axes[0].plot(X[y==label_id].mean(axis=0), label=name, color=color, linewidth=1.5)
axes[0].set_title('Средние спектры center1500')
axes[0].set_xlabel('Индекс точки')
axes[0].set_ylabel('Интенсивность')
axes[0].legend()

ConfusionMatrixDisplay.from_estimator(
    model, X_test, y_test,
    display_labels=class_names,
    cmap='Blues', ax=axes[1]
)
axes[1].set_title('Матрица ошибок')

plt.tight_layout()
plt.savefig('outputs/results.png', dpi=150, bbox_inches='tight')
print("Графики сохранены в outputs/")