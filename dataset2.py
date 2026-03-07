import numpy as np
import pandas as pd
import os
import joblib
import matplotlib.pyplot as plt
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.signal import savgol_filter
from sklearn.model_selection import GroupShuffleSplit, cross_val_score, GroupKFold
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
import xgboost as xgb

def baseline_als(y, lam=1e5, p=0.01, niter=10):
    L = len(y)
    D = sparse.diags([1, -2, 1], [0, -1, -2], shape=(L, L-2))
    D = lam * D.dot(D.transpose())
    w = np.ones(L)
    for i in range(niter):
        W = sparse.spdiags(w, 0, L, L)
        Z = W + D
        z = spsolve(Z, w * y)
        w = p * (y > z) + (1 - p) * (y < z)
    return z

base_path = '/home/baru/Atomic-Hack-2026/data/raw'
label_map = {'control': 0, 'endo': 1, 'exo': 2}
class_names = ['Control', 'Endo HSP70', 'Exo HSP70']

X_list, y_list, groups_list = [], [], []
file_id = 0

for class_name, label in label_map.items():
    class_path = os.path.join(base_path, class_name)
    for animal_folder in sorted(os.listdir(class_path)):
        animal_path = os.path.join(class_path, animal_folder)
        if not os.path.isdir(animal_path): continue

        files_1500 = sorted([f for f in os.listdir(animal_path) if 'center1500' in f and f.endswith('.txt')])
        
        for fname in files_1500:
            filepath = os.path.join(animal_path, fname)
            try:
                df = pd.read_csv(filepath, sep='\t', comment='#', names=['x', 'y', 'wave', 'intensity'])
                avg = df.groupby('wave')['intensity'].mean().sort_index().values
                if len(avg) >= 100:
                    X_list.append(avg)
                    y_list.append(label)
                    groups_list.append(file_id)

                for _, grp in list(df.groupby(['x', 'y']))[::10]:
                    s = grp.sort_values('wave')['intensity'].values
                    if len(s) >= 100:
                        X_list.append(s)
                        y_list.append(label)
                        groups_list.append(file_id)
            except Exception:
                pass
            file_id += 1

min_len = min(len(s) for s in X_list)
X_raw = np.array([s[:min_len] for s in X_list], dtype=np.float32)
y = np.array(y_list)
groups = np.array(groups_list)

X_processed = []
for row in X_raw:
    baseline = baseline_als(row)
    corrected = row - baseline
    smoothed = savgol_filter(corrected, 11, 3)
    snv = (smoothed - np.mean(smoothed)) / np.std(smoothed)
    X_processed.append(snv)

X = np.array(X_processed)

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups))

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]
groups_train = groups[train_idx]

model = xgb.XGBClassifier(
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
)

gkf = GroupKFold(n_splits=5)
scores = cross_val_score(model, X_train, y_train, cv=gkf, groups=groups_train, scoring='f1_weighted')

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print(classification_report(y_test, y_pred, target_names=class_names))

importances = model.feature_importances_
top_indices = np.argsort(importances)[::-1][:10]
print("Индексы наиболее важных частот:", top_indices)
print("Веса важности:", importances[top_indices])

os.makedirs('models', exist_ok=True)
joblib.dump(model, 'models/best_model.pkl')