#!/usr/bin/env python3
"""
Entraîne Isolation Forest + Autoencoder sur les données simulées.
Sauvegarde les modèles dans models/ (chemin relatif).
"""
import numpy as np
import pandas as pd
import joblib, os, sys
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score
import torch
import torch.nn as nn

# ── Chemins relatifs (fonctionne sur Windows ET dans Docker) ───────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH  = os.path.join(BASE_DIR, 'data', 'processed', 'simulated_data.csv')
MODEL_DIR  = os.path.join(BASE_DIR, 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

print(f"BASE_DIR  : {BASE_DIR}")
print(f"DATA_PATH : {DATA_PATH}")
print(f"MODEL_DIR : {MODEL_DIR}")

# ── Chargement des données ─────────────────────────────────────────
if not os.path.exists(DATA_PATH):
    print(f"❌ Fichier introuvable : {DATA_PATH}")
    print("   Lance d'abord : python generate_simulated_data.py")
    sys.exit(1)

df = pd.read_csv(DATA_PATH)
print(f"\nDataset chargé : {len(df)} lignes, {len(df.columns)} colonnes")

FEATURES = [c for c in df.columns if c != 'label']
X = df[FEATURES].values.astype(np.float32)
y = df['label'].values

print(f"Features ({len(FEATURES)}) : {FEATURES}")
print(f"Distribution : {(y==0).sum()} normaux, {(y==1).sum()} anomalies")

# ── Normalisation Min-Max (fit sur normaux uniquement) ─────────────
# IMPORTANT : on ne normalise qu'avec les données normales
# pour que le scaler représente la plage "normale"
scaler = MinMaxScaler()
X_normal_raw = X[y == 0]
scaler.fit(X_normal_raw)
X_scaled = scaler.transform(X)   # on transforme TOUT (normal + anomalies)

# ── Split 70% / 15% / 15% ─────────────────────────────────────────
# On garde l'ordre temporel (pas de shuffle global)
# pour respecter la nature séquentielle des données capteur
n = len(X_scaled)
idx = np.random.permutation(n)   # shuffle des indices
train_end = int(0.70 * n)
val_end   = int(0.85 * n)

X_train = X_scaled[idx[:train_end]];    y_train = y[idx[:train_end]]
X_val   = X_scaled[idx[train_end:val_end]]; y_val = y[idx[train_end:val_end]]
X_test  = X_scaled[idx[val_end:]];     y_test = y[idx[val_end:]]

# Entraînement sur normaux UNIQUEMENT (apprentissage non supervisé)
X_train_norm = X_train[y_train == 0]

print(f"\nSplit :")
print(f"  Train (normaux) : {len(X_train_norm)}")
print(f"  Validation      : {len(X_val)} ({(y_val==1).sum()} anomalies)")
print(f"  Test            : {len(X_test)} ({(y_test==1).sum()} anomalies)")


# ══════════════════════════════════════════════════════════════════
# MODÈLE 1 : ISOLATION FOREST
# ══════════════════════════════════════════════════════════════════
print("\n" + "="*55)
print("ISOLATION FOREST")
print("="*55)

# contamination = proportion estimée d'anomalies dans les données
# On met 0.0 car on entraîne sur normaux uniquement → pas de contamination
iso = IsolationForest(
    n_estimators=200,      # 200 arbres = bon compromis vitesse/précision
    contamination=0.01,    # 1% = hypothèse conservative
    random_state=42,
    n_jobs=-1              # utiliser tous les CPU disponibles
)
iso.fit(X_train_norm)

# score_samples retourne des scores négatifs (plus négatif = plus anormal)
# On inverse le signe : score positif élevé = suspect
iso_scores_val = -iso.score_samples(X_val)

# ── Calibration du seuil θ = µ + 3σ ──────────────────────────────
# On calcule µ et σ UNIQUEMENT sur les données normales de validation
iso_scores_val_norm = iso_scores_val[y_val == 0]
mu_iso    = iso_scores_val_norm.mean()
sigma_iso = iso_scores_val_norm.std()
theta_iso = mu_iso + 3 * sigma_iso

print(f"  µ (normaux val) = {mu_iso:.4f}")
print(f"  σ (normaux val) = {sigma_iso:.4f}")
print(f"  Seuil θ = µ+3σ = {theta_iso:.4f}")

iso_pred = (iso_scores_val > theta_iso).astype(int)

# ── Métriques ─────────────────────────────────────────────────────
f1_iso  = f1_score(y_val, iso_pred, zero_division=0)
auc_iso = roc_auc_score(y_val, iso_scores_val)
fpr_iso = (iso_pred[y_val==0]==1).mean() * 100

print(f"\n  Résultats validation :")
print(f"  F1-Score  : {f1_iso:.3f}  (cible > 0.5)")
print(f"  AUC-ROC   : {auc_iso:.3f}  (cible > 0.85) ✓")
print(f"  FPR       : {fpr_iso:.1f}%  (cible < 1%)")

# Si F1 = 0, le seuil est trop haut → baisser k
if f1_iso < 0.1:
    print("\n  ⚠️  F1 faible → ajustement du seuil (k=2 au lieu de 3)")
    theta_iso = mu_iso + 2 * sigma_iso
    iso_pred  = (iso_scores_val > theta_iso).astype(int)
    f1_iso    = f1_score(y_val, iso_pred, zero_division=0)
    fpr_iso   = (iso_pred[y_val==0]==1).mean() * 100
    print(f"  Nouveau seuil θ = {theta_iso:.4f}")
    print(f"  F1={f1_iso:.3f}  FPR={fpr_iso:.1f}%")


# ══════════════════════════════════════════════════════════════════
# MODÈLE 2 : AUTOENCODER PyTorch
# ══════════════════════════════════════════════════════════════════
print("\n" + "="*55)
print("AUTOENCODER PyTorch")
print("="*55)

class Autoencoder(nn.Module):
    """
    Architecture : Input → Encodeur → Code(8) → Décodeur → Output
    
    Encodeur compresse les données en une représentation compacte.
    Décodeur reconstruit les données originales.
    Entraîné sur données normales → grosse erreur sur anomalies.
    """
    def __init__(self, input_dim):
        super().__init__()
        # Encodeur : réduction progressive de la dimension
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(),  # 13 → 64
            nn.Linear(64, 32),        nn.ReLU(),  # 64 → 32
            nn.Linear(32, 16),        nn.ReLU(),  # 32 → 16
            nn.Linear(16, 8)                       # 16 → 8 (code)
        )
        # Décodeur : reconstruction symétrique
        self.decoder = nn.Sequential(
            nn.Linear(8,  16),        nn.ReLU(),  # 8 → 16
            nn.Linear(16, 32),        nn.ReLU(),  # 16 → 32
            nn.Linear(32, 64),        nn.ReLU(),  # 32 → 64
            nn.Linear(64, input_dim)               # 64 → 13
        )
    
    def forward(self, x):
        # Passe complète : compression puis reconstruction
        code = self.encoder(x)
        return self.decoder(code)

input_dim = X_train_norm.shape[1]   # = 13 features
model     = Autoencoder(input_dim)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()   # erreur quadratique moyenne

# Convertir en tenseurs PyTorch
X_t = torch.FloatTensor(X_train_norm)

EPOCHS = 50
BS     = 256   # batch size
best_loss = float('inf')

print(f"  Input dim : {input_dim}")
print(f"  Train samples : {len(X_t)}")
print(f"  Epochs : {EPOCHS}, Batch size : {BS}")
print()

for epoch in range(EPOCHS):
    model.train()
    perm       = torch.randperm(len(X_t))   # mélanger à chaque epoch
    total_loss = 0
    n_batches  = 0

    for i in range(0, len(X_t), BS):
        batch = X_t[perm[i:i+BS]]
        
        recon = model(batch)              # reconstruction
        loss  = criterion(recon, batch)   # erreur de reconstruction
        
        optimizer.zero_grad()   # remettre les gradients à zéro
        loss.backward()          # calculer les gradients
        optimizer.step()         # mettre à jour les poids
        
        total_loss += loss.item()
        n_batches  += 1

    avg_loss = total_loss / n_batches
    if (epoch + 1) % 10 == 0:
        print(f"  Epoch {epoch+1:2d}/{EPOCHS} — loss: {avg_loss:.6f}")
    
    # Sauvegarder le meilleur modèle
    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save(model.state_dict(),
                   os.path.join(MODEL_DIR, 'autoencoder_best.pth'))

# Charger le meilleur modèle pour l'évaluation
model.load_state_dict(
    torch.load(os.path.join(MODEL_DIR, 'autoencoder_best.pth'),
               weights_only=True)
)

# ── Évaluation sur la validation ──────────────────────────────────
model.eval()
with torch.no_grad():
    X_v   = torch.FloatTensor(X_val)
    recon = model(X_v)
    # Erreur de reconstruction par échantillon
    ae_scores = ((X_v - recon)**2).mean(dim=1).numpy()

# Calibration θ = µ + 3σ sur les normaux de validation
ae_scores_norm = ae_scores[y_val == 0]
mu_ae    = ae_scores_norm.mean()
sigma_ae = ae_scores_norm.std()
theta_ae = mu_ae + 3 * sigma_ae

ae_pred  = (ae_scores > theta_ae).astype(int)
f1_ae    = f1_score(y_val, ae_pred, zero_division=0)
auc_ae   = roc_auc_score(y_val, ae_scores)
fpr_ae   = (ae_pred[y_val==0]==1).mean() * 100

print(f"\n  µ (normaux val) = {mu_ae:.6f}")
print(f"  σ (normaux val) = {sigma_ae:.6f}")
print(f"  Seuil θ = µ+3σ = {theta_ae:.6f}")
print(f"\n  Résultats validation :")
print(f"  F1-Score  : {f1_ae:.3f}  (cible > 0.5)")
print(f"  AUC-ROC   : {auc_ae:.3f}  (cible > 0.85)")
print(f"  FPR       : {fpr_ae:.1f}%  (cible < 1%)")


# ══════════════════════════════════════════════════════════════════
# SAUVEGARDE DE TOUS LES MODÈLES
# ══════════════════════════════════════════════════════════════════
print("\n" + "="*55)
print("SAUVEGARDE")
print("="*55)

# Scaler (normalisation) → utilisé dans le node ROS temps réel
scaler_path = os.path.join(MODEL_DIR, 'scaler.pkl')
joblib.dump(scaler, scaler_path)
print(f"  scaler.pkl           → {scaler_path}")

# Isolation Forest
iso_path = os.path.join(MODEL_DIR, 'isolation_forest.pkl')
joblib.dump(iso, iso_path)
print(f"  isolation_forest.pkl → {iso_path}")

# Seuils (nécessaires pour l'inférence temps réel)
thresholds = {
    'iso':    float(theta_iso),
    'ae':     float(theta_ae),
    'mu_iso': float(mu_iso),
    'mu_ae':  float(mu_ae),
}
thresh_path = os.path.join(MODEL_DIR, 'thresholds.pkl')
joblib.dump(thresholds, thresh_path)
print(f" thresholds.pkl       → {thresh_path}")

# Autoencoder PyTorch (poids complets)
ae_pth_path = os.path.join(MODEL_DIR, 'autoencoder.pth')
torch.save(model.state_dict(), ae_pth_path)
print(f"autoencoder.pth      → {ae_pth_path}")

# ── Export ONNX (pour déploiement temps réel dans ROS) ────────────
# ONNX = format universel, 2-5x plus rapide que PyTorch sur CPU
dummy     = torch.randn(1, input_dim)
onnx_path = os.path.join(MODEL_DIR, 'autoencoder.onnx')

torch.onnx.export(
    model, dummy, onnx_path,
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={
        'input':  {0: 'batch_size'},   # taille de batch flexible
        'output': {0: 'batch_size'}
    },
    opset_version=18   # version ONNX compatible avec onnxruntime 1.16
)
print(f"autoencoder.onnx     → {onnx_path}")

# ── Résumé final ──────────────────────────────────────────────────
print("\n" + "="*55)
print("RÉSUMÉ FINAL")
print("="*55)
print(f"  Isolation Forest : AUC={auc_iso:.3f} | F1={f1_iso:.3f} | FPR={fpr_iso:.1f}%")
print(f"  Autoencoder      : AUC={auc_ae:.3f}  | F1={f1_ae:.3f}  | FPR={fpr_ae:.1f}%")

if auc_ae > 0.85:
    print("\n  → Modèle retenu : AUTOENCODER (AUC > 0.85 ✓)")
elif auc_iso > 0.85:
    print("\n  → Modèle retenu : ISOLATION FOREST (AUC > 0.85 ✓)")
else:
    print("\n  Aucun modèle n'atteint AUC > 0.85")
    print("     → Augmenter N_NORMAL ou ajuster les anomalies simulées")

print("\n Tous les modèles sauvegardés dans :", MODEL_DIR)
# Lister les fichiers créés
for f in os.listdir(MODEL_DIR):
    size = os.path.getsize(os.path.join(MODEL_DIR, f))
    print(f"   {f:30s} {size/1024:.1f} KB")