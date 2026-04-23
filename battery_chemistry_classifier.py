"""
Battery Chemistry Classification
=================================
Classifies battery cells by electrode chemistry (LFP, NMC, LCO, etc.)
using cycling data stored as per-cell .pkl files.

Approach
--------
1. Feature extraction
   - Cell metadata  : voltage limits, nominal capacity, DOC/DOD
   - Electrochemical: observed voltage range, mean charge/discharge voltage,
                      discharge voltage std (flatness), coulombic efficiency,
                      internal resistance, temperature statistics
   - Physics-based  : Incremental Capacity Analysis (ICA / dQ/dV) peak
                      positions and heights (phase-transition fingerprints),
                      voltage at 50% SOC, plateau flatness score
2. Physics prior scores  : voltage-window overlap probabilities per class
   (domain knowledge → each chemistry operates in a known voltage range)
3. Models
   - Random Forest  (data features only)
   - Gradient Boosting (data features only)
   - XGBoost        (data features only)
   - Physics-Hybrid RF  (data + physics priors)
   - Physics-Hybrid XGB (data + physics priors)
4. 70 / 30 stratified battery-level split

Outputs (saved to ./model_output/)
------
  all_features.csv, train_cells.csv, test_cells.csv
  model_*.pkl  (joblib)
  label_encoder.pkl
  confusion_matrix_*.png
  feature_importance.png
  class_distribution.png
  model_results.csv
"""

import os
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import signal
from scipy.signal import find_peaks
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import (RandomForestClassifier,
                               GradientBoostingClassifier,
                               ExtraTreesClassifier)
from sklearn.metrics import (classification_report, confusion_matrix,
                              accuracy_score, f1_score)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import joblib
from tqdm import tqdm

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("XGBoost not found – XGB models will be skipped.")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(r"C:\Users\Home\Desktop\Battery Data\data_compressed\data\batterylife")
TAGS_FILE  = BASE_DIR / "dataset_chemistry_tags.xlsx"
OUTPUT_DIR = BASE_DIR / "model_output"
OUTPUT_DIR.mkdir(exist_ok=True)

TRAIN_RATIO      = 0.70
RANDOM_SEED      = 42
N_CYCLES_FEATS   = 5     # use first N cycles for statistical features
N_ICA_PEAKS      = 3     # number of ICA peaks to extract

# ─────────────────────────────────────────────────────────────────────────────
# PHYSICS DOMAIN KNOWLEDGE
# Each chemistry has a characteristic operating voltage window and a typical
# discharge plateau / midpoint voltage.  These are used to build "physics
# prior" probability scores that supplement the learned features.
# ─────────────────────────────────────────────────────────────────────────────
VOLTAGE_PRIORS = {
    "LFP":         (2.00, 3.70),
    "NMC":         (2.50, 4.25),
    "NMC111":      (2.50, 4.25),
    "NMC532":      (2.50, 4.25),
    "NMC523":      (2.50, 4.25),
    "LCO":         (2.75, 4.35),
    "LCO+NMC":     (2.50, 4.30),
    "LFP+NCA+NMC": (2.00, 4.20),
    "NCA+NMC":     (2.50, 4.25),
    "Na-ion":      (1.50, 4.00),
    "Zn-MnO2":     (0.70, 2.00),
}

PLATEAU_PRIORS = {
    "LFP":         3.20,  # very flat plateau
    "NMC":         3.70,
    "NMC111":      3.65,
    "NMC532":      3.70,
    "NMC523":      3.70,
    "LCO":         3.90,
    "LCO+NMC":     3.75,
    "LFP+NCA+NMC": 3.40,
    "NCA+NMC":     3.65,
    "Na-ion":      3.10,
    "Zn-MnO2":     1.40,
}


def compute_physics_prior_scores(v_max, v_min, classes):
    """
    Physics-based prior probability for each chemistry class.
    Score = voltage-window overlap ratio × Gaussian midpoint similarity.
    Returned as a normalised probability vector (sums to 1).
    """
    scores = {}
    if np.isnan(v_max) or np.isnan(v_min):
        return {c: 1.0 / len(classes) for c in classes}

    v_mid = (v_max + v_min) / 2.0
    for chem in classes:
        lo, hi = VOLTAGE_PRIORS.get(chem, (2.0, 4.5))
        overlap      = max(0.0, min(v_max, hi) - max(v_min, lo))
        ref_window   = hi - lo
        overlap_frac = overlap / ref_window if ref_window > 0 else 0.0
        ref_mid      = (hi + lo) / 2.0
        mid_score    = np.exp(-2.0 * ((v_mid - ref_mid) ** 2))
        scores[chem] = overlap_frac * mid_score

    total = sum(scores.values())
    if total > 0:
        scores = {k: v / total for k, v in scores.items()}
    return scores


# ─────────────────────────────────────────────────────────────────────────────
# PHYSICS FEATURE: Incremental Capacity Analysis (ICA / dQ/dV)
# Each electrode chemistry undergoes specific phase transitions during
# charge/discharge, producing characteristic peaks in the dQ/dV curve.
# Peak positions and heights are chemistry fingerprints.
# ─────────────────────────────────────────────────────────────────────────────
def extract_ica_features(voltage_arr, capacity_arr, n_peaks=3):
    """
    Compute dQ/dV from a single-cycle discharge trace and return the
    positions and heights of the dominant peaks.

    Parameters
    ----------
    voltage_arr  : 1-D array of cell voltage (V)
    capacity_arr : 1-D array of cumulative discharge capacity (Ah)
    n_peaks      : number of peaks to return (padded with NaN)

    Returns
    -------
    list of length 2*n_peaks: [v_peak1, h_peak1, v_peak2, h_peak2, ...]
    """
    features = [np.nan] * (n_peaks * 2)
    try:
        v = np.asarray(voltage_arr, dtype=float)
        q = np.asarray(capacity_arr, dtype=float)
        valid = np.isfinite(v) & np.isfinite(q)
        v, q = v[valid], q[valid]
        if len(v) < 30:
            return features

        # Sort by voltage (ascending) to build V-Q curve
        idx = np.argsort(v)
        v, q = v[idx], q[idx]
        _, uniq = np.unique(v, return_index=True)
        v, q = v[uniq], q[uniq]
        if len(v) < 20:
            return features

        # Interpolate onto uniform voltage grid
        v_grid  = np.linspace(v.min(), v.max(), 300)
        q_interp = np.interp(v_grid, v, q)

        # Smooth with Savitzky-Golay filter
        wlen = min(31, (len(q_interp) // 6) * 2 + 1)
        wlen = max(wlen, 5)
        q_smooth = signal.savgol_filter(q_interp, wlen, 3)

        # Compute dQ/dV
        dv    = np.gradient(v_grid)
        dq    = np.gradient(q_smooth)
        dqdv  = np.where(np.abs(dv) > 1e-9, np.abs(dq / dv), 0.0)

        # Find peaks above the 60th percentile, minimum distance 15 samples
        threshold = np.percentile(dqdv, 60)
        peaks, _  = find_peaks(dqdv, height=threshold, distance=15)
        if len(peaks) == 0:
            return features

        # Keep top peaks by height
        heights = dqdv[peaks]
        order   = np.argsort(heights)[::-1]
        peaks   = peaks[order]
        heights = heights[order]

        for i in range(min(n_peaks, len(peaks))):
            features[i * 2]     = float(v_grid[peaks[i]])  # peak voltage
            features[i * 2 + 1] = float(heights[i])        # peak height

    except Exception:
        pass
    return features


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────
def extract_features(cell_data: dict) -> dict:
    """
    Extract a flat feature vector from one cell's pickle dict.
    Features fall into three groups:
      A. Stored metadata   (voltage limits, capacity)
      B. Statistical       (capacity, voltage, temperature, resistance stats)
      C. Physics-based     (ICA peaks, midpoint voltage, plateau flatness)
    """
    f = {}

    # ── A. Stored metadata ───────────────────────────────────────────────────
    def _float(key):
        v = cell_data.get(key)
        try:
            return float(v) if v is not None else np.nan
        except (TypeError, ValueError):
            return np.nan

    f["nominal_capacity_Ah"] = _float("nominal_capacity_in_Ah")
    f["v_max_stored"]        = _float("max_voltage_limit_in_V")
    f["v_min_stored"]        = _float("min_voltage_limit_in_V")
    f["v_window_stored"]     = (f["v_max_stored"] - f["v_min_stored"]
                                if np.isfinite(f["v_max_stored"]) and np.isfinite(f["v_min_stored"])
                                else np.nan)
    f["v_mid_stored"]        = (f["v_max_stored"] + f["v_min_stored"]) / 2.0
    f["depth_of_charge"]     = _float("depth_of_charge")
    f["depth_of_discharge"]  = _float("depth_of_discharge")

    # ── B. Statistical cycle features ────────────────────────────────────────
    cycles = cell_data.get("cycle_data", [])
    f["n_cycles"] = len(cycles)

    dis_caps, chg_caps = [], []
    dis_v_means, dis_v_stds, chg_v_means = [], [], []
    temperatures, resistances = [], []
    v_obs_maxes, v_obs_mins = [], []

    for cyc in cycles[:N_CYCLES_FEATS]:
        curr  = np.asarray(cyc.get("current_in_A",              []), dtype=float)
        volt  = np.asarray(cyc.get("voltage_in_V",              []), dtype=float)
        d_cap = np.asarray(cyc.get("discharge_capacity_in_Ah",  []), dtype=float)
        c_cap = np.asarray(cyc.get("charge_capacity_in_Ah",     []), dtype=float)
        temp  = np.asarray(cyc.get("temperature_in_C",          []), dtype=float)
        res   = np.asarray(cyc.get("internal_resistance_in_ohm",[]), dtype=float)

        # Discharge / charge capacity
        d_cap_clean = d_cap[np.isfinite(d_cap)]
        c_cap_clean = c_cap[np.isfinite(c_cap)]
        if len(d_cap_clean): dis_caps.append(float(np.max(np.abs(d_cap_clean))))
        if len(c_cap_clean): chg_caps.append(float(np.max(np.abs(c_cap_clean))))

        # Voltage statistics separated by current sign
        if len(curr) > 10 and len(volt) == len(curr):
            v_fin = volt[np.isfinite(volt) & np.isfinite(curr)]
            c_fin = curr[np.isfinite(volt) & np.isfinite(curr)]
            dis_mask = c_fin < -0.01
            chg_mask = c_fin >  0.01
            if dis_mask.sum() > 5:
                v_dis = v_fin[dis_mask]
                dis_v_means.append(float(np.mean(v_dis)))
                dis_v_stds.append(float(np.std(v_dis)))
                v_obs_maxes.append(float(v_dis.max()))
                v_obs_mins.append(float(v_dis.min()))
            if chg_mask.sum() > 5:
                chg_v_means.append(float(np.mean(v_fin[chg_mask])))

        # Temperature
        temp_clean = temp[np.isfinite(temp)]
        if len(temp_clean): temperatures.extend(temp_clean.tolist())

        # Internal resistance
        res_clean = res[np.isfinite(res) & (res > 0)]
        if len(res_clean): resistances.extend(res_clean.tolist())

    f["initial_discharge_cap_Ah"]    = dis_caps[0]          if dis_caps         else np.nan
    f["initial_charge_cap_Ah"]       = chg_caps[0]          if chg_caps         else np.nan
    f["mean_discharge_cap_Ah"]       = float(np.mean(dis_caps)) if dis_caps      else np.nan
    f["mean_charge_cap_Ah"]          = float(np.mean(chg_caps)) if chg_caps      else np.nan

    if dis_caps and chg_caps and chg_caps[0] > 0:
        f["coulombic_eff_initial"]   = dis_caps[0] / chg_caps[0]
        f["mean_coulombic_eff"]      = float(np.mean(
            [d / c for d, c in zip(dis_caps, chg_caps) if c > 0]))
    else:
        f["coulombic_eff_initial"]   = np.nan
        f["mean_coulombic_eff"]      = np.nan

    f["mean_discharge_voltage"]      = float(np.mean(dis_v_means)) if dis_v_means else np.nan
    f["std_discharge_voltage"]       = float(np.mean(dis_v_stds))  if dis_v_stds  else np.nan
    f["mean_charge_voltage"]         = float(np.mean(chg_v_means)) if chg_v_means else np.nan

    # Observed voltage window from actual data (robust for unknown cells)
    f["v_max_observed"]              = float(np.mean(v_obs_maxes)) if v_obs_maxes else np.nan
    f["v_min_observed"]              = float(np.mean(v_obs_mins))  if v_obs_mins  else np.nan
    f["v_window_observed"]           = (f["v_max_observed"] - f["v_min_observed"]
                                        if np.isfinite(f["v_max_observed"]) and np.isfinite(f["v_min_observed"])
                                        else np.nan)

    f["mean_temperature_C"]          = float(np.mean(temperatures))  if temperatures  else np.nan
    f["mean_resistance_ohm"]         = float(np.mean(resistances))   if resistances   else np.nan
    f["std_resistance_ohm"]          = float(np.std(resistances))    if len(resistances) > 1 else np.nan

    # ── C. Physics-based features (ICA from cycle-1 discharge) ──────────────
    # Initialise with NaN
    for i in range(N_ICA_PEAKS):
        f[f"ica_peak{i+1}_voltage"] = np.nan
        f[f"ica_peak{i+1}_height"]  = np.nan
    f["v_at_50pct_discharge"] = np.nan
    f["plateau_score"]        = np.nan   # high → flat plateau (LFP signature)
    f["discharge_v_iqr"]      = np.nan   # interquartile range of discharge V

    if cycles:
        c0    = cycles[0]
        curr  = np.asarray(c0.get("current_in_A",             []), dtype=float)
        volt  = np.asarray(c0.get("voltage_in_V",             []), dtype=float)
        d_cap = np.asarray(c0.get("discharge_capacity_in_Ah", []), dtype=float)

        if len(curr) > 20 and len(volt) == len(curr):
            dis_mask = curr < -0.01
            if dis_mask.sum() > 20:
                v_dis = volt[dis_mask]
                q_dis = (d_cap[dis_mask]
                         if len(d_cap) == len(curr)
                         else np.cumsum(np.abs(curr[dis_mask])))

                # ICA peaks
                ica = extract_ica_features(v_dis, q_dis, N_ICA_PEAKS)
                for i, val in enumerate(ica):
                    f[f"ica_peak{i//2+1}_{'voltage' if i%2==0 else 'height'}"] = val

                # Voltage at 50% discharge capacity (midpoint voltage)
                q_abs = np.abs(q_dis)
                q_max = np.nanmax(q_abs)
                if q_max > 0:
                    half_idx = np.argmin(np.abs(q_abs - 0.5 * q_max))
                    f["v_at_50pct_discharge"] = float(v_dis[half_idx])

                # Plateau score: fraction of discharge where V is within
                # ±50 mV of the median voltage (high for LFP)
                v_median = np.nanmedian(v_dis)
                f["plateau_score"] = float(np.mean(np.abs(v_dis - v_median) < 0.05))

                # IQR of discharge voltage
                f["discharge_v_iqr"] = float(np.percentile(v_dis, 75)
                                              - np.percentile(v_dis, 25))

    return f


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────
def load_all_data() -> pd.DataFrame:
    tags = pd.read_excel(TAGS_FILE)
    folder_to_chem = dict(zip(tags["dataset_folder"].str.strip(),
                              tags["chemistry_short"].str.strip()))

    records = []
    print("Extracting features …")
    for folder, chem in folder_to_chem.items():
        folder_path = BASE_DIR / folder
        if not folder_path.exists():
            print(f"  [SKIP] {folder} not found")
            continue
        pkl_files = sorted(folder_path.glob("*.pkl"))
        for pkl in tqdm(pkl_files, desc=f"  {folder} ({chem})", leave=False):
            try:
                with open(pkl, "rb") as fh:
                    cell = pickle.load(fh)
                feats = extract_features(cell)
                feats["cell_id"]   = pkl.stem
                feats["dataset"]   = folder
                feats["chemistry"] = chem
                records.append(feats)
            except Exception as e:
                print(f"    [ERROR] {pkl.name}: {e}")

    df = pd.DataFrame(records)
    print(f"\nTotal cells: {len(df)}")
    print("\nClass distribution:")
    print(df["chemistry"].value_counts().to_string())
    return df


# ─────────────────────────────────────────────────────────────────────────────
# TRAIN / TEST SPLIT (stratified at battery level)
# ─────────────────────────────────────────────────────────────────────────────
def stratified_battery_split(df: pd.DataFrame,
                              train_ratio: float = 0.70,
                              seed: int = 42):
    """
    For each chemistry class independently, shuffle batteries and allocate
    the first 70% to train, remainder to test.  This preserves class balance
    while keeping whole batteries together (no data leakage).
    """
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for chem, grp in df.groupby("chemistry"):
        idx = grp.index.tolist()
        rng.shuffle(idx)
        n_train = max(1, int(len(idx) * train_ratio))
        train_idx.extend(idx[:n_train])
        test_idx.extend(idx[n_train:])

    train_df = df.loc[train_idx].reset_index(drop=True)
    test_df  = df.loc[test_idx].reset_index(drop=True)

    print(f"\nTrain: {len(train_df)} batteries  |  Test: {len(test_df)} batteries")
    print("\nTrain class counts:")
    print(train_df["chemistry"].value_counts().to_string())
    print("\nTest class counts:")
    print(test_df["chemistry"].value_counts().to_string())
    return train_df, test_df


# ─────────────────────────────────────────────────────────────────────────────
# PHYSICS PRIOR FEATURE MATRIX
# ─────────────────────────────────────────────────────────────────────────────
def physics_prior_matrix(df: pd.DataFrame, classes: list) -> np.ndarray:
    """
    For each battery in df, compute voltage-window physics prior scores
    for each class.  Returns an (n_cells × n_classes) array.
    """
    rows = []
    for _, row in df.iterrows():
        scores = compute_physics_prior_scores(
            row.get("v_max_stored", np.nan),
            row.get("v_min_stored", np.nan),
            classes,
        )
        rows.append([scores[c] for c in classes])
    return np.array(rows, dtype=float)


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION HELPERS
# ─────────────────────────────────────────────────────────────────────────────
META_COLS = {"cell_id", "dataset", "chemistry"}

def feature_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c not in META_COLS]


def evaluate(name: str, model, X_test, y_test,
             le: LabelEncoder, out_dir: Path) -> dict:
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, average="weighted")

    print(f"\n{'='*65}")
    print(f"Model : {name}")
    print(f"  Accuracy        : {acc:.4f}")
    print(f"  Weighted F1     : {f1:.4f}")
    print()
    print(classification_report(y_test, y_pred, target_names=le.classes_,
                                 zero_division=0))

    # Confusion matrix plot
    cm   = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(len(le.classes_)))
    ax.set_yticks(range(len(le.classes_)))
    ax.set_xticklabels(le.classes_, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(le.classes_, fontsize=9)
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("True",      fontsize=11)
    ax.set_title(f"{name}\nAccuracy={acc:.3f}  Weighted-F1={f1:.3f}", fontsize=12)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] > 0:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        fontsize=8,
                        color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    safe = name.replace(" ", "_").replace("/", "_").replace("-", "_")
    fig.savefig(out_dir / f"confusion_matrix_{safe}.png", dpi=150)
    plt.close(fig)

    return {"model": name, "accuracy": acc, "f1_weighted": f1}


def make_pipeline(clf) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("clf",     clf),
    ])


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    warnings.filterwarnings("ignore")

    # ── 1. Load & save features ──────────────────────────────────────────────
    df = load_all_data()
    df.to_csv(OUTPUT_DIR / "all_features.csv", index=False)

    # ── 2. Train / test split ────────────────────────────────────────────────
    train_df, test_df = stratified_battery_split(df, TRAIN_RATIO, RANDOM_SEED)
    train_df.to_csv(OUTPUT_DIR / "train_cells.csv", index=False)
    test_df.to_csv(OUTPUT_DIR  / "test_cells.csv",  index=False)

    # ── 3. Label encoding ────────────────────────────────────────────────────
    le = LabelEncoder()
    le.fit(df["chemistry"])
    y_train = le.transform(train_df["chemistry"])
    y_test  = le.transform(test_df["chemistry"])
    classes = list(le.classes_)
    joblib.dump(le, OUTPUT_DIR / "label_encoder.pkl")
    print(f"\nClasses ({len(classes)}): {classes}")

    # ── 4. Feature matrices ──────────────────────────────────────────────────
    feat_cols   = feature_columns(df)
    X_train_raw = train_df[feat_cols].values.astype(float)
    X_test_raw  = test_df[feat_cols].values.astype(float)

    # Physics prior scores (voltage-window overlap probabilities)
    P_train = physics_prior_matrix(train_df, classes)
    P_test  = physics_prior_matrix(test_df,  classes)

    # Hybrid feature matrices = raw features + physics priors
    X_train_hyb = np.hstack([X_train_raw, P_train])
    X_test_hyb  = np.hstack([X_test_raw,  P_test])

    prior_cols  = [f"prior_{c}" for c in classes]
    all_feat_names = feat_cols + prior_cols

    # ── 5. Train & evaluate models ───────────────────────────────────────────
    results = []

    # ── 5a. Random Forest (data only) ────────────────────────────────────────
    print("\n[Training Random Forest …]")
    rf = make_pipeline(RandomForestClassifier(
        n_estimators=400, max_depth=None, min_samples_leaf=2,
        class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1))
    rf.fit(X_train_raw, y_train)
    results.append(evaluate("Random Forest", rf, X_test_raw, y_test, le, OUTPUT_DIR))
    joblib.dump(rf, OUTPUT_DIR / "model_random_forest.pkl")

    # ── 5b. Extra Trees (data only) ──────────────────────────────────────────
    print("\n[Training Extra Trees …]")
    et = make_pipeline(ExtraTreesClassifier(
        n_estimators=400, max_depth=None, min_samples_leaf=2,
        class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1))
    et.fit(X_train_raw, y_train)
    results.append(evaluate("Extra Trees", et, X_test_raw, y_test, le, OUTPUT_DIR))
    joblib.dump(et, OUTPUT_DIR / "model_extra_trees.pkl")

    # ── 5c. Gradient Boosting (data only) ────────────────────────────────────
    print("\n[Training Gradient Boosting …]")
    gb = make_pipeline(GradientBoostingClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.8,
        min_samples_leaf=2, random_state=RANDOM_SEED))
    gb.fit(X_train_raw, y_train)
    results.append(evaluate("Gradient Boosting", gb, X_test_raw, y_test, le, OUTPUT_DIR))
    joblib.dump(gb, OUTPUT_DIR / "model_gradient_boosting.pkl")

    # ── 5d. XGBoost (data only) ──────────────────────────────────────────────
    if HAS_XGB:
        print("\n[Training XGBoost …]")
        xgb = make_pipeline(XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.08,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="mlogloss", verbosity=0,
            random_state=RANDOM_SEED, n_jobs=-1))
        xgb.fit(X_train_raw, y_train)
        results.append(evaluate("XGBoost", xgb, X_test_raw, y_test, le, OUTPUT_DIR))
        joblib.dump(xgb, OUTPUT_DIR / "model_xgboost.pkl")

    # ── 5e. Physics-Hybrid RF ────────────────────────────────────────────────
    # Combines learned electrochemical features with physics voltage-window
    # prior scores (derived from electrochemistry domain knowledge).
    print("\n[Training Physics-Hybrid Random Forest …]")
    hyb_rf = make_pipeline(RandomForestClassifier(
        n_estimators=400, max_depth=None, min_samples_leaf=2,
        class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1))
    hyb_rf.fit(X_train_hyb, y_train)
    results.append(evaluate("Physics-Hybrid RF", hyb_rf, X_test_hyb, y_test, le, OUTPUT_DIR))
    joblib.dump(hyb_rf, OUTPUT_DIR / "model_physics_hybrid_rf.pkl")

    # ── 5f. Physics-Hybrid XGBoost ───────────────────────────────────────────
    if HAS_XGB:
        print("\n[Training Physics-Hybrid XGBoost …]")
        hyb_xgb = make_pipeline(XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.08,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="mlogloss", verbosity=0,
            random_state=RANDOM_SEED, n_jobs=-1))
        hyb_xgb.fit(X_train_hyb, y_train)
        results.append(evaluate("Physics-Hybrid XGBoost", hyb_xgb, X_test_hyb, y_test, le, OUTPUT_DIR))
        joblib.dump(hyb_xgb, OUTPUT_DIR / "model_physics_hybrid_xgboost.pkl")

    # ── 6. Feature importance ────────────────────────────────────────────────
    # Use Physics-Hybrid RF so we can see which physics prior scores matter
    imp   = hyb_rf.named_steps["clf"].feature_importances_
    top_n = 25
    fi_df = (pd.DataFrame({"feature": all_feat_names, "importance": imp})
               .sort_values("importance", ascending=False)
               .head(top_n))

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ["#2196F3" if not f.startswith("prior_") else "#FF9800"
              for f in fi_df["feature"].iloc[::-1]]
    ax.barh(fi_df["feature"].iloc[::-1], fi_df["importance"].iloc[::-1],
            color=colors)
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor="#2196F3", label="Electrochemical feature"),
                       Patch(facecolor="#FF9800", label="Physics prior score")]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=9)
    ax.set_xlabel("Feature Importance (Gini)", fontsize=11)
    ax.set_title(f"Top {top_n} Feature Importances – Physics-Hybrid RF", fontsize=12)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)

    # ── 7. Class distribution ────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    for ax, (label, split) in zip(axes, [("Train", train_df), ("Test", test_df)]):
        counts = split["chemistry"].value_counts()
        counts.plot(kind="bar", ax=ax, color="steelblue", edgecolor="black")
        ax.set_title(f"{label} Set  ({len(split)} cells)", fontsize=12)
        ax.set_xlabel("Chemistry")
        ax.set_ylabel("Cell count")
        ax.tick_params(axis="x", rotation=45)
        for bar in ax.patches:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.5,
                    str(int(bar.get_height())),
                    ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "class_distribution.png", dpi=150)
    plt.close(fig)

    # ── 8. Comparison bar chart ──────────────────────────────────────────────
    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_DIR / "model_results.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(results_df))
    w = 0.35
    bars1 = ax.bar(x - w/2, results_df["accuracy"],    w, label="Accuracy",    color="#2196F3")
    bars2 = ax.bar(x + w/2, results_df["f1_weighted"], w, label="Weighted F1", color="#4CAF50")
    for bar in list(bars1) + list(bars2):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.005,
                f"{bar.get_height():.3f}",
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(results_df["model"], rotation=30, ha="right", fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison – Battery Chemistry Classification")
    ax.legend()
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)

    # ── 9. Summary ───────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("FINAL RESULTS SUMMARY")
    print("=" * 65)
    print(results_df.to_string(index=False))
    print(f"\nAll outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
