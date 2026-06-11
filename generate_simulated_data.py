#!/usr/bin/env python3
"""
Génère un dataset simulé : données normales + 4 types d'anomalies.
Sauvegarde dans data/processed/simulated_data.csv (chemin relatif).
"""
import numpy as np
import pandas as pd
import os

np.random.seed(42)

N_NORMAL  = 5000   # échantillons normaux
N_ANOMALY = 200    # anomalies (50 de chaque type)

# ── Chemin de sauvegarde (relatif au script) ───────────────────────
# os.path.dirname(__file__) = dossier où est ce script (scripts/)
# on remonte d'un niveau pour aller dans data/processed/
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, 'data', 'processed')
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"Dossier de sauvegarde : {OUTPUT_DIR}")

# ── Colonnes (13 features = ce que publie sensor_aggregator_node) ──
COLS = [
    'bat_voltage',   # tension batterie (V)
    'bat_current',   # courant batterie (A)
    'bat_percent',   # pourcentage charge (%)
    'bat_temp',      # température batterie (°C)
    'imu_accel',     # norme accélération (m/s²)
    'imu_gyro',      # norme vitesse angulaire (rad/s)
    'imu_orient',    # orientation Z (rad)
    'imu_temp',      # température IMU (°C)
    'gps_hdop',      # dilution précision GPS
    'gps_fix',       # qualité fix GPS (0-4)
    'gps_cov',       # covariance position GPS
    'odom_linear',   # vitesse linéaire (m/s)
    'odom_angular',  # vitesse angulaire odométrie (rad/s)
]

# ── 1. Données NORMALES ────────────────────────────────────────────
# Chaque feature suit une distribution gaussienne dans sa plage normale
normal = pd.DataFrame({
    'bat_voltage':  np.random.normal(25.5, 0.5,   N_NORMAL),
    'bat_current':  np.abs(np.random.normal(7.0,  1.0,   N_NORMAL)),
    'bat_percent':  np.clip(np.random.normal(70.0,15.0,  N_NORMAL), 20, 100),
    'bat_temp':     np.random.normal(30.0, 3.0,   N_NORMAL),
    'imu_accel':    np.abs(np.random.normal(9.8,  0.3,   N_NORMAL)),
    'imu_gyro':     np.abs(np.random.normal(0.1,  0.05,  N_NORMAL)),
    'imu_orient':   np.random.normal(0.0,  0.02,  N_NORMAL),
    'imu_temp':     np.random.normal(35.0, 2.0,   N_NORMAL),
    'gps_hdop':     np.abs(np.random.normal(1.2,  0.2,   N_NORMAL)),
    'gps_fix':      np.ones(N_NORMAL) * 4.0,
    'gps_cov':      np.abs(np.random.normal(0.01, 0.002, N_NORMAL)),
    'odom_linear':  np.abs(np.random.normal(1.1,  0.2,   N_NORMAL)),
    'odom_angular': np.random.normal(0.0,  0.05,  N_NORMAL),
})
normal['label'] = 0   # 0 = NORMAL

# ── 2. ANOMALIES simulées (4 scénarios réels du PGuard) ────────────

# Scénario A : Surchauffe batterie (ex: long trajet en été)
bat_overheat = normal.sample(N_ANOMALY // 4, random_state=1).copy()
bat_overheat['bat_temp']    = np.random.normal(60.0, 3.0, N_ANOMALY // 4)
bat_overheat['bat_current'] = np.random.normal(18.0, 1.0, N_ANOMALY // 4)
bat_overheat['label'] = 1

# Scénario B : Perte signal GPS (bâtiment, brouillage)
gps_loss = normal.sample(N_ANOMALY // 4, random_state=2).copy()
gps_loss['gps_hdop'] = np.random.normal(8.0, 1.0, N_ANOMALY // 4)
gps_loss['gps_fix']  = np.zeros(N_ANOMALY // 4)  # fix_quality = 0 = invalide
gps_loss['gps_cov']  = np.random.normal(5.0, 0.5, N_ANOMALY // 4)
gps_loss['label'] = 1

# Scénario C : Choc / vibration IMU (collision ou terrain très accidenté)
imu_shock = normal.sample(N_ANOMALY // 4, random_state=3).copy()
imu_shock['imu_accel'] = np.random.normal(15.0, 1.5, N_ANOMALY // 4)
imu_shock['imu_gyro']  = np.random.normal(4.0,  0.5, N_ANOMALY // 4)
imu_shock['label'] = 1

# Scénario D : Blocage moteur (roue coincée, courant monte, vitesse = 0)
motor_block = normal.sample(N_ANOMALY // 4, random_state=4).copy()
motor_block['odom_linear'] = np.zeros(N_ANOMALY // 4)      # robot arrêté
motor_block['bat_current'] = np.random.normal(20.0, 1.0, N_ANOMALY // 4)  # surcharge
motor_block['label'] = 1

# ── 3. Assemblage final ────────────────────────────────────────────
df = pd.concat(
    [normal, bat_overheat, gps_loss, imu_shock, motor_block],
    ignore_index=True
)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # mélanger

# ── 4. Sauvegarde CSV ──────────────────────────────────────────────
output_path = os.path.join(OUTPUT_DIR, 'simulated_data.csv')
df.to_csv(output_path, index=False)

print(f"\n Dataset sauvegardé : {output_path}")
print(f"   Normal    : {(df.label==0).sum()} échantillons")
print(f"   Anomalies : {(df.label==1).sum()} échantillons")
print(f"   Total     : {len(df)} échantillons")
print(f"\nAperçu des statistiques :")
print(df.describe().round(3))