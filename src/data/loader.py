"""
Dataset Loaders for Cybersecurity Datasets
==========================================
Unified loading interface for CICIDS2017, UNSW-NB15, and NSL-KDD.

Each loader reads the raw files, standardizes column names, and returns
a DataFrame with a consistent 'label' column and a 'attack_type' column.

Binary labels:  0 = benign, 1 = attack
Multi-class:    each attack type as a separate category
"""

import os
import pandas as pd
import numpy as np
import logging
import yaml

logger = logging.getLogger(__name__)


def load_config(config_path="config/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# =========================================================================
# CICIDS2017
# =========================================================================
# Source: Canadian Institute for Cybersecurity
# Files: Multiple CSVs, one per day of capture (Monday-Friday)
# 78 network flow features extracted with CICFlowMeter
# Label column: " Label" (note leading space in some versions)
# Attack types: BENIGN, DoS Hulk, DoS GoldenEye, DoS Slowloris,
#   DoS Slowhttptest, Heartbleed, FTP-Patator, SSH-Patator,
#   Web Attack - Brute Force, Web Attack - XSS, Web Attack - SQL Injection,
#   Infiltration, Bot, PortScan, DDoS
# Known issues: Contains Inf values in some flow features,
#   some files have inconsistent column naming (leading spaces)
# =========================================================================

def load_cicids2017(data_dir="data/raw/cicids2017"):
    """
    Load all CICIDS2017 CSV files and concatenate them.

    Expected files in data_dir:
        - Monday-WorkingHours.pcap_ISCX.csv
        - Tuesday-WorkingHours.pcap_ISCX.csv
        - Wednesday-WorkingHours.pcap_ISCX.csv
        - Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
        - Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv
        - Friday-WorkingHours-Morning.pcap_ISCX.csv
        - Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
        - Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv

    Returns
    -------
    pd.DataFrame with columns: all features + 'label' (binary) + 'attack_type'
    """
    csv_files = sorted([f for f in os.listdir(data_dir) if f.endswith(".csv")])
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {data_dir}. "
            "Download CICIDS2017 from: https://www.unb.ca/cic/datasets/ids-2017.html"
        )

    logger.info(f"Loading CICIDS2017: found {len(csv_files)} CSV files")
    dfs = []
    for filename in csv_files:
        filepath = os.path.join(data_dir, filename)
        df = pd.read_csv(filepath, low_memory=False)
        logger.info(f"  {filename}: {len(df)} rows")
        dfs.append(df)

    df = pd.concat(dfs, ignore_index=True)

    # Fix column names: strip whitespace (CICIDS2017 has leading spaces)
    df.columns = df.columns.str.strip()

    # Standardize label column
    label_col = "Label"
    if label_col not in df.columns:
        # Try common variations
        for candidate in ["label", " Label", "label "]:
            if candidate in df.columns:
                label_col = candidate
                break

    df[label_col] = df[label_col].str.strip()

    # Create attack_type (original labels) and binary label
    df["attack_type"] = df[label_col]
    df["label"] = (df[label_col] != "BENIGN").astype(int)

    # Drop the original label column if it's not already 'label'
    if label_col != "label":
        df.drop(columns=[label_col], inplace=True)

    # Drop columns not useful for ML (identifiers, timestamps)
    cols_to_drop = []
    for col in ["Flow ID", "Source IP", "Destination IP", "Timestamp",
                 "Src IP", "Dst IP", "Src Port"]:
        if col in df.columns:
            cols_to_drop.append(col)
    if cols_to_drop:
        df.drop(columns=cols_to_drop, inplace=True)

    logger.info(
        f"CICIDS2017 loaded: {len(df)} total flows, "
        f"{(df['label'] == 0).sum()} benign, {(df['label'] == 1).sum()} attacks"
    )
    logger.info(f"Attack types: {df['attack_type'].value_counts().to_dict()}")

    return df


# =========================================================================
# UNSW-NB15
# =========================================================================
# Source: University of New South Wales
# Files: UNSW-NB15_1.csv through UNSW-NB15_4.csv (raw),
#        or UNSW_NB15_training-set.csv and UNSW_NB15_testing-set.csv
# 49 features including flow-based and content-based features
# Label column: "label" (0=normal, 1=attack)
# Attack categories column: "attack_cat"
# Categories: Normal, Fuzzers, Analysis, Backdoors, DoS, Exploits,
#   Generic, Reconnaissance, Shellcode, Worms
# Known issues: Some NaN values in attack_cat for normal traffic
# =========================================================================

# Column names for the raw CSV files (they have no header)
UNSW_NB15_COLUMNS = [
    "srcip", "sport", "dstip", "dsport", "proto", "state", "dur", "sbytes",
    "dbytes", "sttl", "dttl", "sloss", "dloss", "service", "Sload", "Dload",
    "Spkts", "Dpkts", "swin", "dwin", "stcpb", "dtcpb", "smeansz", "dmeansz",
    "trans_depth", "res_bdy_len", "Sjit", "Djit", "Stime", "Ltime", "Sintpkt",
    "Dintpkt", "tcprtt", "synack", "ackdat", "is_sm_ips_ports", "ct_state_ttl",
    "ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd", "ct_srv_src",
    "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm", "ct_src_dport_ltm",
    "ct_dst_sport_ltm", "ct_dst_src_ltm", "attack_cat", "label"
]


def load_unsw_nb15(data_dir="data/raw/unsw_nb15"):
    """
    Load UNSW-NB15 dataset.

    Supports two directory layouts:
    1. Pre-split: UNSW_NB15_training-set.csv + UNSW_NB15_testing-set.csv
    2. Raw: UNSW-NB15_1.csv through UNSW-NB15_4.csv (no headers)

    Returns
    -------
    pd.DataFrame with columns: all features + 'label' (binary) + 'attack_type'
    """
    # Try pre-split files first (they have headers)
    train_file = os.path.join(data_dir, "UNSW_NB15_training-set.csv")
    test_file = os.path.join(data_dir, "UNSW_NB15_testing-set.csv")

    if os.path.exists(train_file) and os.path.exists(test_file):
        logger.info("Loading UNSW-NB15 from pre-split train/test files")
        df_train = pd.read_csv(train_file)
        df_test = pd.read_csv(test_file)
        df = pd.concat([df_train, df_test], ignore_index=True)
    else:
        # Load raw files (no headers)
        raw_files = sorted([
            f for f in os.listdir(data_dir)
            if f.startswith("UNSW-NB15_") and f.endswith(".csv")
        ])
        if not raw_files:
            raise FileNotFoundError(
                f"No UNSW-NB15 files found in {data_dir}. "
                "Download from: https://research.unsw.edu.au/projects/unsw-nb15-dataset"
            )
        logger.info(f"Loading UNSW-NB15 from {len(raw_files)} raw files")
        dfs = []
        for filename in raw_files:
            filepath = os.path.join(data_dir, filename)
            chunk = pd.read_csv(filepath, header=None, names=UNSW_NB15_COLUMNS,
                                low_memory=False)
            logger.info(f"  {filename}: {len(chunk)} rows")
            dfs.append(chunk)
        df = pd.concat(dfs, ignore_index=True)

    # Standardize columns
    df.columns = df.columns.str.strip()

    # Handle attack_cat column
    if "attack_cat" in df.columns:
        df["attack_cat"] = df["attack_cat"].fillna("Normal").str.strip()
        df["attack_type"] = df["attack_cat"].replace({"Normal": "Normal", "": "Normal"})
        df.drop(columns=["attack_cat"], inplace=True)
    else:
        df["attack_type"] = np.where(df["label"] == 0, "Normal", "Attack")

    # Ensure binary label exists
    if "label" not in df.columns:
        df["label"] = (df["attack_type"] != "Normal").astype(int)
    else:
        df["label"] = df["label"].astype(int)

    # Drop identifier columns
    cols_to_drop = []
    for col in ["id", "srcip", "dstip", "sport", "dsport", "Stime", "Ltime"]:
        if col in df.columns:
            cols_to_drop.append(col)
    if cols_to_drop:
        df.drop(columns=cols_to_drop, inplace=True)

    logger.info(
        f"UNSW-NB15 loaded: {len(df)} total flows, "
        f"{(df['label'] == 0).sum()} benign, {(df['label'] == 1).sum()} attacks"
    )
    logger.info(f"Attack types: {df['attack_type'].value_counts().to_dict()}")

    return df


# =========================================================================
# NSL-KDD
# =========================================================================
# Source: Improved version of KDD Cup 99
# Files: KDDTrain+.txt, KDDTest+.txt (tab-separated, no header)
# 41 features + label + difficulty level
# Label: specific attack name (e.g., "neptune", "smurf", "normal")
# Categories: DoS, Probe, R2L, U2R
# Known issues: Very old dataset (1999 traffic patterns), but good baseline
# =========================================================================

NSL_KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty_level"
]

# Mapping of specific attack names to their categories
NSL_KDD_ATTACK_MAP = {
    "normal": "Normal",
    # DoS attacks
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "apache2": "DoS", "udpstorm": "DoS",
    "processtable": "DoS", "mailbomb": "DoS",
    # Probe attacks
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe",
    "satan": "Probe", "mscan": "Probe", "saint": "Probe",
    # R2L (Remote to Local) attacks
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L",
    "multihop": "R2L", "phf": "R2L", "spy": "R2L", "warezclient": "R2L",
    "warezmaster": "R2L", "sendmail": "R2L", "named": "R2L",
    "snmpgetattack": "R2L", "snmpguess": "R2L", "xlock": "R2L",
    "xsnoop": "R2L", "worm": "R2L", "httptunnel": "R2L",
    # U2R (User to Root) attacks
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R",
    "rootkit": "U2R", "xterm": "U2R", "ps": "U2R",
    "sqlattack": "U2R",
}


def load_nsl_kdd(data_dir="data/raw/nsl_kdd"):
    """
    Load NSL-KDD dataset from KDDTrain+.txt and KDDTest+.txt.

    These files are tab/comma-separated with no header row.
    The last column is a 'difficulty level' score (not a feature).

    Returns
    -------
    pd.DataFrame with columns: all features + 'label' (binary) + 'attack_type'
    """
    train_file = os.path.join(data_dir, "KDDTrain+.txt")
    test_file = os.path.join(data_dir, "KDDTest+.txt")

    dfs = []
    for filepath, name in [(train_file, "Train"), (test_file, "Test")]:
        if not os.path.exists(filepath):
            # Also try .csv extension
            filepath_csv = filepath.replace(".txt", ".csv")
            if os.path.exists(filepath_csv):
                filepath = filepath_csv
            else:
                raise FileNotFoundError(
                    f"{filepath} not found. "
                    "Download NSL-KDD from: https://www.unb.ca/cic/datasets/nsl.html"
                )
        df = pd.read_csv(filepath, header=None, names=NSL_KDD_COLUMNS)
        logger.info(f"  NSL-KDD {name}: {len(df)} rows")
        dfs.append(df)

    df = pd.concat(dfs, ignore_index=True)

    # Drop difficulty level (not a network feature, it's a dataset metadata field)
    df.drop(columns=["difficulty_level"], inplace=True)

    # Map specific attack names to categories (DoS, Probe, R2L, U2R)
    df["attack_type"] = df["label"].map(NSL_KDD_ATTACK_MAP).fillna("Unknown")

    # Binary label: 0 = normal, 1 = attack
    df["label"] = (df["label"] != "normal").astype(int)

    logger.info(
        f"NSL-KDD loaded: {len(df)} total flows, "
        f"{(df['label'] == 0).sum()} benign, {(df['label'] == 1).sum()} attacks"
    )
    logger.info(f"Attack categories: {df['attack_type'].value_counts().to_dict()}")

    return df


# =========================================================================
# Unified Loader Interface
# =========================================================================

DATASET_LOADERS = {
    "cicids2017": load_cicids2017,
    "unsw_nb15": load_unsw_nb15,
    "nsl_kdd": load_nsl_kdd,
}


def load_dataset(name, data_dir=None):
    """
    Load a dataset by name.

    Parameters
    ----------
    name : str
        One of: 'cicids2017', 'unsw_nb15', 'nsl_kdd'
    data_dir : str, optional
        Override the default data directory

    Returns
    -------
    pd.DataFrame with standardized 'label' (binary) and 'attack_type' columns
    """
    if name not in DATASET_LOADERS:
        raise ValueError(
            f"Unknown dataset '{name}'. Available: {list(DATASET_LOADERS.keys())}"
        )

    config = load_config()
    if data_dir is None:
        data_dir = config["datasets"][name]["raw_dir"]

    logger.info(f"Loading dataset: {name} from {data_dir}")
    df = DATASET_LOADERS[name](data_dir)

    logger.info(f"Dataset '{name}' shape: {df.shape}")
    logger.info(f"Class distribution:\n{df['attack_type'].value_counts()}")
    return df


def get_dataset_info(name):
    """Return metadata about a dataset (from config)."""
    config = load_config()
    return config["datasets"].get(name, {})
