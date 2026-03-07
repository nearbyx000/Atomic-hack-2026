import numpy as np
import pandas as pd
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split, GroupKFold, cross_val_score
from sklearn.metrics import classification_report
from scipy.signal import savgol_filter

base_path = '/путь/к/данным/data/raw'  # поменяй на правильный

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
                print(f"Ошибка: {e}")
            file_id += 1
        print(f"  {class_name}/{animal_folder}: загружено")

min_len = min(len(s) for s in X)
X_raw = np.array([s[:min_len] for s in X], dtype=np.float32)
y = np.array(y)

X_smooth = np.array([savgol_filter(row, 11, 3) for row in X_raw])
X = X_smooth / (X_smooth.max(axis=1, keepdims=True) + 1e-8)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Устройство: {device}")

class RamanCNN(nn.Module):
    def __init__(self, input_size, n_classes=3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(16)
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, n_classes)
        )

    def forward(self, x):
        return self.fc(self.conv(x.unsqueeze(1)))

X_tr = torch.FloatTensor(X_train).to(device)
y_tr = torch.LongTensor(y_train).to(device)
X_te = torch.FloatTensor(X_test).to(device)
y_te = torch.LongTensor(y_test).to(device)

loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)

model = RamanCNN(X_train.shape[1]).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
criterion = nn.CrossEntropyLoss()

print("\nОбучение CNN...")
for epoch in range(100):
    model.train()
    for X_batch, y_batch in loader:
        optimizer.zero_grad()
        loss = criterion(model(X_batch), y_batch)
        loss.backward()
        optimizer.step()
    scheduler.step()

    if epoch % 10 == 0:
        model.eval()
        with torch.no_grad():
            preds = model(X_te).argmax(1)
            acc = (preds == y_te).float().mean()
        print(f"Epoch {epoch}: accuracy = {acc:.3f}")

model.eval()
with torch.no_grad():
    y_pred = model(X_te).argmax(1).cpu().numpy()

print("\n" + classification_report(y_test, y_pred, target_names=class_names))
torch.save(model.state_dict(), 'cnn_model.pt')
print("CNN сохранена в cnn_model.pt")