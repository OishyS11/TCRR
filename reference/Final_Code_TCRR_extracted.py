
# ==== CELL 0 (code) ====
from google.colab import drive
drive.mount('/content/drive', force_remount=True)
# ==== CELL 1 (code) ====
text_file_path1 = '/content/drive/My Drive/RWCIN_Data/AAPlant_D1_2GHz_Output/'
text_file_path2 = '/content/drive/My Drive/RWCIN_Data/AAPlant_D2_5GHz_Output/'
text_file_path3 = '/content/drive/My Drive/RWCIN_Data/AAPlant_D3_2GHz_Output/'
text_file_path4 = '/content/drive/My Drive/RWCIN_Data/T2_2G_Boiler/'
text_file_path5 = '/content/drive/My Drive/RWCIN_Data/GBurg_D2_5GHz_Output/'
text_file_path6 = '/content/drive/My Drive/RWCIN_Data/Oats_2G_vpol_Output/'
figure_save_path = '/content/drive/My Drive/RWCIN_Data/Figures/'
new_data = '/content/drive/My Drive/RWCIN_Data/New Data/'
# ==== CELL 2 (markdown) ====
# ## **Import Library**
# ==== CELL 3 (code) ====
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import csv
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, silhouette_score, mean_absolute_percentage_error, root_mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.cluster import AgglomerativeClustering

from sklearn.impute import SimpleImputer
from sklearn.mixture import GaussianMixture
from sklearn.cluster import SpectralClustering
from sklearn.linear_model import Ridge, Lasso, BayesianRidge, ElasticNet, LinearRegression, LogisticRegression

# ==== CELL 4 (code) ====
with open(new_data+'downsample-1-AAPlantD1_2GHz_TX1_hpol_run4_pp.csv', 'r') as file:
    # Read the content of the file
    content1 = pd.read_csv(file)
    data11 = content1.to_numpy()
    print(data11.shape)

with open(new_data+'downsample-1-Tx2 2G Boiler 3115Vpol run2_pp.csv', 'r') as file:
    # Read the content of the file
    content2 = pd.read_csv(file)
    data12 = content2.to_numpy()
    print(data12.shape)

with open(new_data+'GBurgD2_5GHz_TX2high_crossPol_pp_no_DS.csv', 'r') as file:
    # Read the content of the file
    content3 = pd.read_csv(file)
    data13 = content3.to_numpy()
    print(data13.shape)

with open(new_data+'GBurgD2_5GHz_TX2high_crossPol_pp_no_DS_tap128.csv', 'r') as file:
    # Read the content of the file
    content4 = pd.read_csv(file)
    data14 = content4.to_numpy()
    print(data14.shape)

with open(new_data+'AAPlantD2_5GHz_TX1_vpol_run1_pp_no_DS_tap128.csv', 'r') as file:
    # Read the content of the file
    content5 = pd.read_csv(file)
    data15 = content5.to_numpy()
    print(data15.shape)
# ==== CELL 5 (markdown) ====
# ## **Data Handling and Sequencing**
# ==== CELL 6 (code) ====
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# ---------------------------
# Option A: add noise in RAW domain, then scale using TRAIN-fitted scaler (transform only)
# ---------------------------

data = data12  # expects shape (N, L) where each row is one CIR (L taps) OR 1D (L,) time series

test_size = 0.4
percent = int(data.shape[0] * (1 - test_size))
train_data_pre, test_data_pre  = data[:percent], data[percent:]

print(f"Train data shape (raw): {train_data_pre.shape}")
print(f"Test data shape (raw):  {test_data_pre.shape}")

# ---- helper: robustly handle both 1D and 2D inputs ----
def ensure_2d(arr):
    arr = np.asarray(arr)
    if arr.ndim == 1:
        return arr.reshape(-1, 1)     # (L,1)
    elif arr.ndim == 2:
        return arr                   # (N,L)
    else:
        raise ValueError(f"Unsupported data ndim={arr.ndim}, shape={arr.shape}")

train_raw = ensure_2d(train_data_pre)
test_raw  = ensure_2d(test_data_pre)

# If data is (N,L), we want scaling over ALL training samples/taps together.
# Fit scaler ONCE on flattened training values

def add_awgn_per_row(arr, snr_db, rng):
    """
    arr: (T, a) float
    Adds AWGN to reach desired SNR per row (each CIR vector).
    """
    arr = np.asarray(arr, dtype=float)
    snr_linear = 10 ** (snr_db / 10)

    signal_power = np.mean(arr**2, axis=1, keepdims=True)   # (T,1)
    noise_power  = signal_power / snr_linear                # (T,1)
    noise_std    = np.sqrt(noise_power)                     # (T,1)

    noise = rng.normal(0.0, 1.0, size=arr.shape) * noise_std
    return arr + noise

# --- Fit scaler on TRAIN only ---
scaler = MinMaxScaler()
scaler.fit(train_raw.reshape(-1,1))  # global min/max over all train values

train_scaled = scaler.transform(train_raw.reshape(-1, 1)).reshape(train_raw.shape)
test_scaled  = scaler.transform(test_raw.reshape(-1, 1)).reshape(test_raw.shape)

# --- Create noisy RAW train/test independently, then scale using train scaler ---
snr_db = 0
rng = np.random.default_rng(123)

train_noisy_raw = add_awgn_per_row(train_raw, snr_db, rng)
test_noisy_raw  = add_awgn_per_row(test_raw,  snr_db, rng)

train_noisy_scaled = scaler.transform(train_noisy_raw.reshape(-1, 1)).reshape(train_noisy_raw.shape)
test_noisy_scaled  = scaler.transform(test_noisy_raw.reshape(-1, 1)).reshape(test_noisy_raw.shape)

# ---------------------------
# Step 3: Create sequences (NO OVERLAP)
# ---------------------------
seq_length = 40

def create_sequences_no_overlap(data_arr, seq_length):
    """
    No-overlap windows, stride=seq_length.

    If data_arr is 2D (T, a): returns X (nwin, seq_length, a), y (nwin, a)
    If data_arr is 1D-like (T,1): returns X (nwin, seq_length, 1), y (nwin, 1)
    """
    data_arr = np.asarray(data_arr)
    if data_arr.ndim == 1:
        data_arr = data_arr.reshape(-1, 1)

    X, y = [], []
    for i in range(0, len(data_arr) - seq_length, 20):
        X.append(data_arr[i:i+seq_length])
        y.append(data_arr[i+seq_length])
    return np.array(X), np.array(y)

X_train, y_train = create_sequences_no_overlap(train_scaled, seq_length)
X_test, y_test = create_sequences_no_overlap(test_scaled, seq_length)
X_train_noisy, y_train_noisy = create_sequences_no_overlap(train_noisy_scaled, seq_length)
X_train_mix, y_train_mix = np.concatenate((X_train, X_train_noisy), axis=0), np.concatenate((y_train, y_train_noisy))
X_test_noisy, y_test_noisy = create_sequences_no_overlap(test_noisy_scaled, seq_length)

print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
print(f"X_test shape: {X_test.shape}, y_test shape: {y_test.shape}")
print(f"X_train_noisy shape: {X_train_noisy.shape}, y_test_noisy shape: {y_train_noisy.shape}")
print(f"X_test_noisy shape: {X_test_noisy.shape}, y_test_noisy shape: {y_test_noisy.shape}")
print(f"X_train_mix shape: {X_train_mix.shape}, y_train_mix shape: {y_train_mix.shape}")

# ---------------------------
# Step 4: Cluster CIR taps (columns)
# ---------------------------
cluster_range = range(2, 11)

# ---------------------------
# Step 3.5: Validation split (temporal, no shuffle)
# ---------------------------
val_size = 0.1  # fraction of TRAIN windows used for validation

def temporal_train_val_split(X, y, val_size=0.1):
    n = X.shape[0]
    n_val = int(np.ceil(n * val_size))
    n_tr = n - n_val
    X_tr, y_tr = X[:n_tr], y[:n_tr]
    X_val, y_val = X[n_tr:], y[n_tr:]
    return X_tr, y_tr, X_val, y_val

# Split clean-only (optional)
X_tr, y_tr, X_val, y_val = temporal_train_val_split(X_train, y_train, val_size=val_size)

# Split mixed (recommended if you train on mixed)
X_tr_mix, y_tr_mix, X_val_mix, y_val_mix = temporal_train_val_split(X_train_mix, y_train_mix, val_size=val_size)

print("\n--- Validation split (clean) ---")
print(f"X_tr:  {X_tr.shape},  y_tr:  {y_tr.shape}")
print(f"X_val: {X_val.shape}, y_val: {y_val.shape}")

print("\n--- Validation split (mix) ---")
print(f"X_tr_mix:  {X_tr_mix.shape},  y_tr_mix:  {y_tr_mix.shape}")
print(f"X_val_mix: {X_val_mix.shape}, y_val_mix: {y_val_mix.shape}")

# ---------------------------
# Step 4: Cluster CIR taps (columns)
# ---------------------------
cluster_range = range(2, 11)


# ==== CELL 7 (markdown) ====
# ## **Train-Data Preparation**
# ==== CELL 8 (code) ====
# After you create X_train, y_train and split into X_tr/X_val...

n_total_win = X_train.shape[0]
n_val_win   = int(np.ceil(n_total_win * val_size))
n_tr_win    = n_total_win - n_val_win

# Each window consumes seq_length rows, and target y is at i+seq_length,
# so the last training target index is:
last_train_target_row = n_tr_win * seq_length + seq_length  # (i+seq_length)

# train_scaled without validation portion (raw rows)
train_scaled= train_scaled[:last_train_target_row + 1, :]  # +1 for inclusive end

print("train_scaled_tr shape:", train_scaled.shape)

# ==== CELL 9 (markdown) ====
# ## **AGM Clustering**
# ==== CELL 10 (code) ====
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.ensemble import RandomForestRegressor

# Requires these variables already defined:
# train_scaled, cluster_range
# X_tr_mix, y_tr_mix, X_val_mix, y_val_mix
# X_train_mix, y_train_mix  (for final refit after choosing K)
# X_test, y_test, X_test_noisy, y_test_noisy

def predict_full_cir_from_clusters(X_windowed, rf_models, n_taps):
    N = X_windowed.shape[0]
    y_pred = np.zeros((N, n_taps), dtype=float)
    for _, (model, indices) in rf_models.items():
        X_cluster = X_windowed[:, :, indices].reshape(N, -1)
        preds = model.predict(X_cluster)
        preds = np.asarray(preds)
        if preds.ndim == 1:   # |indices| == 1
            preds = preds.reshape(-1, 1)
        y_pred[:, indices] = preds
    return y_pred

def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def train_cluster_rf_models(Xw, yw, cluster_labels, k, rf_kwargs):
    """Train one RF per cluster using windowed input Xw and targets yw."""
    rf_models = {}
    n_taps = yw.shape[1]
    n_train = Xw.shape[0]
    for cluster_id in range(k):
        indices = np.where(cluster_labels == cluster_id)[0]
        if indices.size == 0:
            continue
        Xc = Xw[:, :, indices].reshape(n_train, -1)
        yc = yw[:, indices]
        model = RandomForestRegressor(**rf_kwargs)
        model.fit(Xc, yc)
        rf_models[cluster_id] = (model, indices)
    return rf_models

# RF hyperparameters (yours)
rf_kwargs = dict(
    n_estimators=800,
    max_depth=18,
    min_samples_leaf=5,
    min_samples_split=30,
    max_features=0.5,
    bootstrap=True,
    random_state=42,
    n_jobs=-1,
)

# ============================================================
# 1) Select BEST K by validation RMSE
# ============================================================
best_k = None
best_val = np.inf

for k in cluster_range:
    # cluster taps using TRAIN time-series only
    agm = AgglomerativeClustering(n_clusters=k, metric="manhattan", linkage="average")
    cluster_labels = agm.fit_predict(train_scaled.T)

    # train on TRAIN split (mix) and evaluate on VAL split (mix)
    rf_models_tmp = train_cluster_rf_models(X_tr, y_tr, cluster_labels, k, rf_kwargs)
    y_val_pred = predict_full_cir_from_clusters(X_val, rf_models_tmp, y_tr.shape[1])
    val_rmse = rmse(y_val, y_val_pred)

    print(f"K={k:2d} | val_RMSE={val_rmse:.6f} | clusters_trained={len(rf_models_tmp)}")

    if val_rmse < best_val:
        best_val = val_rmse
        best_k = k

print("\n✅ Best K selected by validation RMSE:", best_k, "| val_RMSE:", best_val)

# ============================================================
# 2) Run clustering AGAIN using BEST K (final clustering labels)
# ============================================================
agm_best = AgglomerativeClustering(n_clusters=best_k, metric="manhattan", linkage="average")
cluster_labels_best = agm_best.fit_predict(train_scaled.T)

# ============================================================
# 3) Refit RF models on ALL training windows (mix) using BEST K
# ============================================================
rf_models_best = train_cluster_rf_models(
    X_tr, y_tr, cluster_labels_best, best_k, rf_kwargs
)

print(f"✅ Final models trained: {len(rf_models_best)}/{best_k} clusters")


n_taps = y_train.shape[1]

y_pred_agm = predict_full_cir_from_clusters(X_test, rf_models_best, n_taps)
y_pred_noisy_agm = predict_full_cir_from_clusters(X_test_noisy, rf_models_best, n_taps)

print("Test RMSE (clean):", rmse(y_test, y_pred_agm))
print("Test RMSE (noisy):", rmse(y_test_noisy, y_pred_noisy_agm))
print("Pred shapes:", y_pred_agm.shape, y_pred_noisy_agm.shape)

# ==== CELL 11 (markdown) ====
# ## **Performance Evaluation**
# ==== CELL 12 (code) ====
from typing_extensions import final
# Step 6: Outputs & Shape Check
# ------------------------
print("Final prediction shapes:")
print("y_pred_agm:", y_pred_agm.shape)
print("y_pred_noisy_agm:", y_pred_noisy_agm.shape)
print("X_test:", X_test.shape)
print("X_test_noisy:", X_test_noisy.shape)

# ------------------------



plt.figure(figsize=(10, 6),dpi = 400)
plt.plot(y_test[15,:], linewidth = 4, label='Test Data')
plt.plot(y_pred_agm[15,:], '--', linewidth = 4, label='Predicted Data')
#plt.title(f'CIR Data Prediction')
plt.xlabel("Tap Index",fontsize = 22)
plt.ylabel("CIR tap value",fontsize = 22)
plt.legend(fontsize=22)
plt.grid(True)
plt.xticks(fontsize=22)
plt.yticks(fontsize=22)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6),dpi = 400)
plt.plot(y_test_noisy[15,:], linewidth = 4, label='Test Data')
plt.plot(y_pred_noisy_agm[15,:], '--', linewidth = 4, color = 'green', label='Predicted Data')
#plt.title(f'Noisy CIR Data Prediction')
plt.xlabel("Tap Index", fontsize = 22)
plt.ylabel("CIR Value", fontsize = 22)
plt.legend(fontsize=22)
plt.grid(True)
plt.xticks(fontsize=22)
plt.yticks(fontsize=22)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6),dpi = 400)
plt.plot(y_test[10,:], linewidth = 4, label='Original Test Data')
plt.plot(y_test_noisy[10,:], linewidth = 4, label='Noisy Test Data')
plt.plot(y_pred_noisy_agm[0,:], '--', linewidth = 4, color = 'green', label='Predicted Noisy Data')
#plt.title(f'Noisy CIR Data Prediction')
plt.xlabel("Tap Index", fontsize = 22)
plt.ylabel("CIR Value", fontsize = 22)
plt.legend(fontsize=22)
plt.grid(True)
plt.xticks(fontsize=22)
plt.yticks(fontsize=22)
plt.tight_layout()
plt.show()


######  Result ######
# SMAPE computation
def smape1(y_true, y_pred):
    numerator = np.abs(y_pred - y_true)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2 + 1e-8
    return np.mean(numerator / denominator) * 100

def smape(actual, predicted):

    actual = np.array(actual)
    predicted = np.array(predicted)
    return np.mean(2 * np.abs(predicted - actual) / (np.abs(actual) + np.abs(predicted))) * 100


### Performance Metrics
mae_data = mean_absolute_error(y_test, y_pred_agm)
mse_data = root_mean_squared_error(y_test, y_pred_agm)
smape_data = smape1(y_test, y_pred_agm)
R2_data = r2_score(y_test, y_pred_agm)


mae_noisy_data = mean_absolute_error(y_test_noisy,y_pred_noisy_agm)
mse_noisy_data = root_mean_squared_error(y_test_noisy,y_pred_noisy_agm)
smape_noisy_data = smape1(y_test_noisy,y_pred_noisy_agm)
R2_noisy_data = r2_score(y_test,y_pred_noisy_agm)


print(f"MAE data: {mae_data:.4f}, RMSE data: {mse_data:.4f}")
print(f"MAE noisy data: {mae_noisy_data:.4f}, RMSE noisy data: {mse_noisy_data:.4f}")
print(f"R2 data: {R2_data:.4f}")
print(f"R2 noisy data: {R2_noisy_data:.4f}")



# ==== CELL 13 (markdown) ====
# ## **GMM Clustering**
# ==== CELL 14 (code) ====
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.ensemble import RandomForestRegressor

# Requires these variables already defined:
# train_scaled, cluster_range
# X_tr_mix, y_tr_mix, X_val_mix, y_val_mix
# X_train_mix, y_train_mix  (for final refit after choosing K)
# X_test, y_test, X_test_noisy, y_test_noisy


def predict_full_cir_from_clusters(X_windowed, rf_models, n_taps):
    N = X_windowed.shape[0]
    y_pred = np.zeros((N, n_taps), dtype=float)
    for _, (model, indices) in rf_models.items():
        X_cluster = X_windowed[:, :, indices].reshape(N, -1)
        preds = model.predict(X_cluster)
        preds = np.asarray(preds)
        if preds.ndim == 1:   # |indices| == 1
            preds = preds.reshape(-1, 1)
        y_pred[:, indices] = preds
    return y_pred

def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def train_cluster_rf_models(Xw, yw, cluster_labels, k, rf_kwargs):
    """Train one RF per cluster using windowed input Xw and targets yw."""
    rf_models = {}
    n_taps = yw.shape[1]
    n_train = Xw.shape[0]
    for cluster_id in range(k):
        indices = np.where(cluster_labels == cluster_id)[0]
        if indices.size == 0:
            continue
        Xc = Xw[:, :, indices].reshape(n_train, -1)
        yc = yw[:, indices]
        model = RandomForestRegressor(**rf_kwargs)
        model.fit(Xc, yc)
        rf_models[cluster_id] = (model, indices)
    return rf_models

# RF hyperparameters (yours)
rf_kwargs = dict(
    n_estimators=800,
    max_depth=18,
    min_samples_leaf=5,
    min_samples_split=30,
    max_features=0.5,
    bootstrap=True,
    random_state=42,
    n_jobs=-1,
)

# ============================================================
# 1) Select BEST K by validation RMSE
# ============================================================
best_k = None
best_val = np.inf

for k in cluster_range:
    # cluster taps using TRAIN time-series only
    agm = GaussianMixture(n_components=k,covariance_type='spherical',random_state=20)
    cluster_labels = agm.fit_predict(train_scaled.T)

    # train on TRAIN split (mix) and evaluate on VAL split (mix)
    rf_models_tmp = train_cluster_rf_models(X_tr, y_tr, cluster_labels, k, rf_kwargs)
    y_val_pred = predict_full_cir_from_clusters(X_val, rf_models_tmp, y_tr.shape[1])
    val_rmse = rmse(y_val, y_val_pred)

    print(f"K={k:2d} | val_RMSE={val_rmse:.6f} | clusters_trained={len(rf_models_tmp)}")

    if val_rmse < best_val:
        best_val = val_rmse
        best_k = k

print("\n✅ Best K selected by validation RMSE:", best_k, "| val_RMSE:", best_val)

# ============================================================
# 2) Run clustering AGAIN using BEST K (final clustering labels)
# ============================================================
agm_best = GaussianMixture(n_components=best_k,covariance_type='spherical',random_state=2)
cluster_labels_best = agm_best.fit_predict(train_scaled.T)

# ============================================================
# 3) Refit RF models on ALL training windows (mix) using BEST K
# ============================================================
rf_models_best = train_cluster_rf_models(
    X_tr, y_tr, cluster_labels_best, best_k, rf_kwargs
)

print(f"✅ Final models trained: {len(rf_models_best)}/{best_k} clusters")

# ============================================================
# 4) Evaluate on test (clean + noisy)
# ============================================================
n_taps = y_train.shape[1]

y_pred_gmm = predict_full_cir_from_clusters(X_test, rf_models_best, n_taps)
y_pred_noisy_gmm = predict_full_cir_from_clusters(X_test_noisy, rf_models_best, n_taps)

print("Test RMSE (clean):", rmse(y_test, y_pred_gmm ))
print("Test RMSE (noisy):", rmse(y_test_noisy, y_pred_noisy_gmm))
print("Pred shapes:", y_pred_gmm.shape, y_pred_noisy_gmm.shape)

# ==== CELL 15 (markdown) ====
# ## **Performance Evaluation**
# ==== CELL 16 (code) ====
# ------------------------
# Step 6: Outputs & Shape Check
# ------------------------
print("Final prediction shapes:")
print("y_pred_gmm:", y_pred_gmm.shape)
print("y_pred_noisy_agm:", y_pred_noisy_gmm.shape)






plt.figure(figsize=(10, 6),dpi = 400)
plt.plot(y_test[0,:], linewidth = 4, label='Test Data')
plt.plot(y_pred_gmm[0,:], '--', linewidth = 4, label='Predicted Data')
#plt.title(f'CIR Data Prediction')
plt.xlabel("Sample Index",fontsize = 22)
plt.ylabel("CIR Value",fontsize = 22)
plt.legend(fontsize = 22)
plt.grid(True)
plt.xticks(fontsize=22)
plt.yticks(fontsize=22)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6),dpi = 400)
plt.plot(y_test_noisy[0,:], linewidth = 4, label='Noisy Test Data')
plt.plot(y_pred_noisy_gmm[0,:], '--', linewidth = 4, color = 'green', label='Predicted (Noisy)')
#plt.title(f'Noisy CIR Data Prediction')
plt.xlabel("Sample Index", fontsize = 22)
plt.ylabel("CIR Value", fontsize = 22)
plt.legend(fontsize = 22)
plt.grid(True)
plt.xticks(fontsize=22)
plt.yticks(fontsize=22)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6),dpi = 400)
plt.plot(y_test[0,:], linewidth = 4, label='Original Test Data')
plt.plot(y_pred_noisy_gmm[0,:], '--', linewidth = 4, color = 'green', label='Predicted (Noisy)')
#plt.title(f'Noisy CIR Data Prediction')
plt.xlabel("Sample Index", fontsize = 22)
plt.ylabel("CIR Value", fontsize = 22)
plt.legend(fontsize=22)
plt.grid(True)
plt.xticks(fontsize=22)
plt.yticks(fontsize=22)
plt.tight_layout()
plt.show()

##### Result ######
# SMAPE computation
def smape1(y_true, y_pred):
    numerator = np.abs(y_pred - y_true)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2 + 1e-8
    return np.mean(numerator / denominator) * 100

def smape(actual, predicted):

    actual = np.array(actual)
    predicted = np.array(predicted)
    return np.mean(2 * np.abs(predicted - actual) / (np.abs(actual) + np.abs(predicted))) * 100


### Performance Metrics
mae_data = mean_absolute_error(y_test, y_pred_gmm)
mse_data = root_mean_squared_error(y_test, y_pred_gmm)
smape_data = smape1(y_test, y_pred_gmm)
R2_data = r2_score(y_test, y_pred_gmm)

mae_noisy_data = mean_absolute_error(y_test_noisy,y_pred_noisy_gmm)
mse_noisy_data = root_mean_squared_error(y_test_noisy,y_pred_noisy_gmm)
smape_noisy_data = smape1(y_test_noisy,y_pred_noisy_gmm)
R2_noisy_data = r2_score(y_test,y_pred_noisy_gmm)


print(f"MAE data: {mae_data:.4f}, RMSE data: {mse_data:.4f}, SMAPE data: {smape_data:.2f}%")
print(f"MAE noisy data: {mae_noisy_data:.4f}, RMSE noisy data: {mse_noisy_data:.4f}, SMAPE noisy data: {smape_noisy_data:.2f}%")
print(f"R2 data: {R2_data:.4f}")
print(f"R2 noisy data: {R2_noisy_data:.4f}")


# ==== CELL 17 (markdown) ====
# ## **Spectral Clustering**
# ==== CELL 18 (code) ====
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.ensemble import RandomForestRegressor

# Requires these variables already defined:
# train_scaled, cluster_range
# X_tr_mix, y_tr_mix, X_val_mix, y_val_mix
# X_train_mix, y_train_mix  (for final refit after choosing K)
# X_test, y_test, X_test_noisy, y_test_noisy


def predict_full_cir_from_clusters(X_windowed, rf_models, n_taps):
    N = X_windowed.shape[0]
    y_pred = np.zeros((N, n_taps), dtype=float)
    for _, (model, indices) in rf_models.items():
        X_cluster = X_windowed[:, :, indices].reshape(N, -1)
        preds = model.predict(X_cluster)
        preds = np.asarray(preds)
        if preds.ndim == 1:   # |indices| == 1
            preds = preds.reshape(-1, 1)
        y_pred[:, indices] = preds
    return y_pred

def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def train_cluster_rf_models(Xw, yw, cluster_labels, k, rf_kwargs):
    """Train one RF per cluster using windowed input Xw and targets yw."""
    rf_models = {}
    n_taps = yw.shape[1]
    n_train = Xw.shape[0]
    for cluster_id in range(k):
        indices = np.where(cluster_labels == cluster_id)[0]
        if indices.size == 0:
            continue
        Xc = Xw[:, :, indices].reshape(n_train, -1)
        yc = yw[:, indices]
        model = RandomForestRegressor(**rf_kwargs)
        model.fit(Xc, yc)
        rf_models[cluster_id] = (model, indices)
    return rf_models

# RF hyperparameters (yours)
rf_kwargs = dict(
    n_estimators=800,
    max_depth=18,
    min_samples_leaf=5,
    min_samples_split=30,
    max_features=0.5,
    bootstrap=True,
    random_state=42,
    n_jobs=-1,
)

# ============================================================
# 1) Select BEST K by validation RMSE
# ============================================================
best_k = None
best_val = np.inf

for k in cluster_range:
    # cluster taps using TRAIN time-series only
    agm = SpectralClustering(n_clusters=k, affinity='nearest_neighbors', random_state=42)
    cluster_labels = agm.fit_predict(train_scaled.T)

    # train on TRAIN split (mix) and evaluate on VAL split (mix)
    rf_models_tmp = train_cluster_rf_models(X_tr, y_tr, cluster_labels, k, rf_kwargs)
    y_val_pred = predict_full_cir_from_clusters(X_val, rf_models_tmp, y_tr.shape[1])
    val_rmse = rmse(y_val, y_val_pred)

    print(f"K={k:2d} | val_RMSE={val_rmse:.6f} | clusters_trained={len(rf_models_tmp)}")

    if val_rmse < best_val:
        best_val = val_rmse
        best_k = k

print("\n✅ Best K selected by validation RMSE:", best_k, "| val_RMSE:", best_val)

# ============================================================
# 2) Run clustering AGAIN using BEST K (final clustering labels)
# ============================================================
agm_best = SpectralClustering(n_clusters=best_k, affinity='nearest_neighbors', random_state=42)
cluster_labels_best = agm_best.fit_predict(train_scaled.T)

# ============================================================
# 3) Refit RF models on ALL training windows (mix) using BEST K
# ============================================================
rf_models_best = train_cluster_rf_models(
    X_tr, y_tr, cluster_labels_best, best_k, rf_kwargs
)

print(f"✅ Final models trained: {len(rf_models_best)}/{best_k} clusters")

# ============================================================
# 4) Evaluate on test (clean + noisy)
# ============================================================
n_taps = y_train.shape[1]

y_pred_spc = predict_full_cir_from_clusters(X_test, rf_models_best, n_taps)
y_pred_noisy_spc = predict_full_cir_from_clusters(X_test_noisy, rf_models_best, n_taps)

print("Test RMSE (clean):", rmse(y_test, y_pred_spc))
print("Test RMSE (noisy):", rmse(y_test_noisy, y_pred_noisy_spc))
print("Pred shapes:", y_pred_spc.shape, y_pred_noisy_spc.shape)

# ==== CELL 19 (markdown) ====
# ## **Performance Evaluation**
# ==== CELL 20 (code) ====
# ------------------------
# Step 6: Outputs & Shape Check
# ------------------------
print("Final prediction shapes:")
print("y_pred_spc:", y_pred_spc.shape)
print("y_pred_noisy_spc:", y_pred_noisy_spc.shape)





plt.figure(figsize=(10, 6),dpi = 400)
plt.plot(y_test[15,:], linewidth = 4, label='Test Data')
plt.plot(y_pred_spc[15,:], '--', linewidth = 4, label='Predicted Data')
#plt.title(f'CIR Data Prediction')
plt.xlabel("Tap Index",fontsize = 22)
plt.ylabel("CIR Value",fontsize = 22)
plt.legend(fontsize = 22)
plt.grid(True)
plt.xticks(fontsize=22)
plt.yticks(fontsize=22)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6),dpi = 400)
plt.plot(y_test_noisy[15,:], linewidth = 4, label='Test Data')
plt.plot(y_pred_noisy_spc[15,:], '--', linewidth = 4, color = 'green', label='Predicted Data')
#plt.title(f'Noisy CIR Data Prediction')
plt.xlabel("Tap Index", fontsize = 22)
plt.ylabel("CIR Value", fontsize = 22)
plt.legend(fontsize = 22)
plt.grid(True)
plt.xticks(fontsize=22)
plt.yticks(fontsize=22)
plt.tight_layout()
plt.show()

###### Result #####
# SMAPE computation
def smape1(y_true, y_pred):
    numerator = np.abs(y_pred - y_true)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2 + 1e-8
    return np.mean(numerator / denominator) * 100

def smape(actual, predicted):

    actual = np.array(actual)
    predicted = np.array(predicted)
    return np.mean(2 * np.abs(predicted - actual) / (np.abs(actual) + np.abs(predicted))) * 100


mae_noisy_data = mean_absolute_error(y_test_noisy,y_pred_noisy_spc)
mse_noisy_data = root_mean_squared_error(y_test_noisy,y_pred_noisy_spc)
smape_noisy_data = smape1(y_test_noisy,y_pred_noisy_spc)
R2_noisy_data = r2_score(y_test,y_pred_noisy_spc)
### Performance Metrics
mae_data = mean_absolute_error(y_test, y_pred_spc)
mse_data = root_mean_squared_error(y_test, y_pred_spc)
smape_data = smape1(y_test, y_pred_spc)
R2_data = r2_score(y_test, y_pred_spc)


print(f"MAE data: {mae_data:.4f}, RMSE data: {mse_data:.4f}, SMAPE data: {smape_data:.2f}%")
print(f"MAE noisy data: {mae_noisy_data:.4f}, RMSE noisy data: {mse_noisy_data:.4f}, SMAPE noisy data: {smape_noisy_data:.2f}%")
print(f"R2 data: {R2_data:.4f}")
print(f"R2 noisy data: {R2_noisy_data:.4f}")


# ==== CELL 21 (markdown) ====
# ## **w/o Clustering**
# ==== CELL 22 (code) ====
import numpy as np
from sklearn.ensemble import RandomForestRegressor

# Requires these variables already defined:
# X_tr, y_tr, X_val, y_val          (temporal split from clean OR mix, your choice)
# X_train, y_train                   (ALL training windows you want to refit on, e.g., mix)
# X_test, y_test, X_test_noisy, y_test_noisy

def rmse(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def flatten_windows(Xw):
    """
    Xw: (N, seq_length, n_taps)
    returns: (N, seq_length * n_taps)
    """
    Xw = np.asarray(Xw)
    if Xw.ndim != 3:
        raise ValueError(f"Expected Xw ndim=3, got {Xw.ndim}, shape={Xw.shape}")
    return Xw.reshape(Xw.shape[0], -1)

# RF hyperparameters (yours)
rf_kwargs = dict(
    n_estimators=800,
    max_depth=18,
    min_samples_leaf=5,
    min_samples_split=30,
    max_features=0.5,
    bootstrap=True,
    random_state=42,
    n_jobs=-1,
)

# ============================================================
# 1) Train on TRAIN split and validate (optional but recommended)
# ============================================================
Xtr_flat  = flatten_windows(X_tr)
Xval_flat = flatten_windows(X_val)

rf_final = RandomForestRegressor(**rf_kwargs)
rf_final.fit(Xtr_flat, y_tr)

y_val_pred = rf_final.predict(Xval_flat)
print("Validation RMSE:", rmse(y_val, y_val_pred))
print("Val pred shape:", y_val_pred.shape)



# ============================================================
# 3) Evaluate on test (clean + noisy)
# ============================================================
Xtest_flat = flatten_windows(X_test)
Xtest_noisy_flat = flatten_windows(X_test_noisy)

y_test_pred = rf_final.predict(Xtest_flat)
y_test_noisy_pred = rf_final.predict(Xtest_noisy_flat)

print("Test RMSE (clean):", rmse(y_test, y_test_pred))
print("Test RMSE (noisy):", rmse(y_test_noisy, y_test_noisy_pred))
print("Pred shapes:", y_test_pred.shape, y_test_noisy_pred.shape)



# SMAPE computation
def smape1(y_true, y_pred):
    numerator = np.abs(y_pred - y_true)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2 + 1e-8
    return np.mean(numerator / denominator) * 100

def smape(actual, predicted):

    actual = np.array(actual)
    predicted = np.array(predicted)
    return np.mean(2 * np.abs(predicted - actual) / (np.abs(actual) + np.abs(predicted))) * 100


### Performance Metrics
mae_data = mean_absolute_error(y_test, y_test_pred)
mse_data = root_mean_squared_error(y_test, y_test_pred)
smape_data = smape1(y_test, y_test_pred)
R2_data = r2_score(y_test, y_test_pred)


mae_noisy_data = mean_absolute_error(y_test_noisy,y_test_noisy_pred)
mse_noisy_data = root_mean_squared_error(y_test_noisy,y_test_noisy_pred)
smape_noisy_data = smape1(y_test_noisy,y_test_noisy_pred)
R2_noisy_data = r2_score(y_test,y_test_noisy_pred)


print(f"MAE data: {mae_data:.4f}, RMSE data: {mse_data:.4f}")
print(f"MAE noisy data: {mae_noisy_data:.4f}, RMSE noisy data: {mse_noisy_data:.4f}")
print(f"R2 data: {R2_data:.4f}")
print(f"R2 noisy data: {R2_noisy_data:.4f}")
# ==== CELL 23 (code) ====
def train_cluster_rf_models_by_labels(Xw, yw, cluster_labels, rf_kwargs, include_noise=True):
    """Train one RF per (label) cluster. Works for DBSCAN/HDBSCAN labels incl. -1 noise."""
    rf_models = {}
    labels = np.unique(cluster_labels)

    for lab in labels:
        if (lab == -1) and (not include_noise):
            continue

        indices = np.where(cluster_labels == lab)[0]
        if indices.size == 0:
            continue

        Xc = Xw[:, :, indices].reshape(Xw.shape[0], -1)
        yc = yw[:, indices]

        model = RandomForestRegressor(**rf_kwargs)
        model.fit(Xc, yc)
        rf_models[int(lab)] = (model, indices)  # key can be -1 too

    return rf_models

def predict_full_cir_from_clusters(X_windowed, rf_models, n_taps):
    N = X_windowed.shape[0]
    y_pred = np.zeros((N, n_taps), dtype=float)
    for _, (model, indices) in rf_models.items():
        X_cluster = X_windowed[:, :, indices].reshape(N, -1)
        preds = model.predict(X_cluster)
        preds = np.asarray(preds)
        if preds.ndim == 1:   # |indices| == 1
            preds = preds.reshape(-1, 1)
        y_pred[:, indices] = preds
    return y_pred

def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

# ==== CELL 24 (code) ====
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

tap = train_scaled.T.astype(float)  # (n_taps, n_timepoints) :contentReference[oaicite:4]{index=4}

# z-normalize each tap time-series (shape-based)
tap = (tap - tap.mean(axis=1, keepdims=True)) / (tap.std(axis=1, keepdims=True) + 1e-8)

# optional: PCA to denoise + speed density clustering
pca_dim = 50  # try 5,10,20
tap_feat = PCA(n_components=pca_dim, random_state=42).fit_transform(tap)

# optional: standardize features for DBSCAN/HDBSCAN stability
tap_feat = StandardScaler().fit_transform(tap_feat)

# ==== CELL 25 (code) ====
import hdbscan

best_params = None
best_val = np.inf

min_cluster_size_grid = [2, 3, 4, 5, 6, 7, 8, 9, 10]
min_samples_grid = [None, 2, 3, 5, 8]  # None lets HDBSCAN choose

rf_kwargs = dict(
    n_estimators=800,
    max_depth=18,
    min_samples_leaf=5,
    min_samples_split=30,
    max_features=0.5,
    bootstrap=True,
    random_state=42,
    n_jobs=-1,
)
for mcs in min_cluster_size_grid:
    for ms in min_samples_grid:
        hdb = hdbscan.HDBSCAN(
            min_cluster_size=mcs,
            min_samples=ms,
            metric="euclidean"
        )
        cluster_labels = hdb.fit_predict(tap_feat)

        n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
        if n_clusters < 1:
            continue

        rf_models_tmp = train_cluster_rf_models_by_labels(X_tr, y_tr, cluster_labels, rf_kwargs, include_noise=True)
        y_val_pred = predict_full_cir_from_clusters(X_val, rf_models_tmp, y_tr.shape[1])
        val_rmse = rmse(y_val, y_val_pred)

        print(f"HDBSCAN mcs={mcs:2d} ms={str(ms):>4} | clusters={n_clusters:2d} | val_RMSE={val_rmse:.6f}")

        if val_rmse < best_val:
            best_val = val_rmse
            best_params = ("hdbscan", mcs, ms, cluster_labels.copy())

print("✅ Best HDBSCAN:", best_params[:3], "val_RMSE:", best_val)

_, best_mcs, best_ms, cluster_labels_best = best_params
rf_models_best = train_cluster_rf_models_by_labels(X_tr, y_tr, cluster_labels_best, rf_kwargs, include_noise=True)

y_pred_hdb = predict_full_cir_from_clusters(X_test, rf_models_best, y_train.shape[1])
print("Test RMSE (HDBSCAN, clean):", rmse(y_test, y_pred_hdb))

# ==== CELL 26 (code) ====
y_pred_noisy_hdb = predict_full_cir_from_clusters(X_test_noisy, rf_models_best, y_train.shape[1])
print("Test RMSE (HDBSCAN, clean):", rmse(y_test_noisy, y_pred_noisy_hdb))
# ==== CELL 27 (code) ====
### Performance Metrics
mae_data = mean_absolute_error(y_test, y_pred_hdb)
mse_data = root_mean_squared_error(y_test, y_pred_hdb)
#smape_data = smape1(y_test, y_test_pred)
R2_data = r2_score(y_test, y_pred_hdb)


mae_noisy_data = mean_absolute_error(y_test_noisy,y_pred_noisy_hdb)
mse_noisy_data = root_mean_squared_error(y_test_noisy,y_pred_noisy_hdb)
#smape_noisy_data = smape1(y_test_noisy,y_pred_noisy_hdb)
R2_noisy_data = r2_score(y_test,y_pred_noisy_hdb)


print(f"MAE data: {mae_data:.4f}, RMSE data: {mse_data:.4f}")
print(f"MAE noisy data: {mae_noisy_data:.4f}, RMSE noisy data: {mse_noisy_data:.4f}")
print(f"R2 data: {R2_data:.4f}")
print(f"R2 noisy data: {R2_noisy_data:.4f}")
# ==== CELL 28 (markdown) ====
# ## **Bar Chart**
# ==== CELL 29 (code) ====
import numpy as np
import matplotlib.pyplot as plt

# ----- environments and SNR levels -----
environments = ["Automotive Factory", "Machine Shop", "Steam Plant"]
snr_levels   = ["-10 dB", "0 dB", "10 dB"]          # low -> high

# ----- performance values (rho^2) -- REPLACE with your measured numbers -----
# one value per environment, per SNR level (same order as snr_levels)
R2_scores = {
    "Automotive Factory": [0.25, 0.27, 0.29],
    "Machine Shop":        [0.39, 0.42, 0.44],
    "Steam Plant":         [0.18, 0.20, 0.21],
}

data = np.array([R2_scores[env] for env in environments])   # shape (n_env, n_snr)
n_env, n_snr = data.shape
x = np.arange(n_env)
width = 0.25
colors = ["#4C72B0", "#DD8452", "#55A868"]

fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
for j in range(n_snr):
    offset = (j - (n_snr - 1) / 2) * width            # centers the group
    bars = ax.bar(x + offset, data[:, j], width,
                  label=snr_levels[j], color=colors[j],
                  edgecolor="black", linewidth=0.6)
    ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=14)

ax.set_xlabel("Industrial Environment", fontsize=18)
ax.set_ylabel(r"$\rho^2$", fontsize=18)               # change if not rho^2
ax.set_title("Prediction Performance vs. SNR Across Environments", fontsize=18)
ax.set_xticks(x)
ax.set_xticklabels(environments)
ax.tick_params(axis='x', labelsize=15) # Set the fontsize for x-axis labels
ax.tick_params(axis='y', labelsize=15)
ax.set_ylim(0, 0.5)                                   # see note below
ax.legend(title="SNR", frameon=False)
ax.grid(axis="y", linestyle="--", alpha=0.4)
fig.tight_layout()
#fig.savefig("performance_vs_snr.pdf", bbox_inches="tight")   # vector, for the paper
fig.savefig("performance_vs_snr.png", dpi=600, bbox_inches="tight")
plt.show()
# ==== CELL 30 (code) ====
