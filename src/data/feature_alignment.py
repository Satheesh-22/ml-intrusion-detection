"""
Feature Alignment Across Datasets
==================================
CICIDS2017, UNSW-NB15, and NSL-KDD have different feature sets.
To perform cross-dataset experiments (train on one, test on another),
we need to map them to a common feature space.

Strategy:
    1. Identify semantically equivalent features across datasets
    2. Map them to a standardized schema with consistent names
    3. Features unique to one dataset are dropped in cross-dataset mode

The common features capture fundamental network flow properties:
- Duration, bytes transferred, packet counts
- Protocol and service information
- Connection flags and states
- Rate-based features (error rates, service counts)

This is a simplification — some information is lost — but it enables
meaningful cross-dataset comparison, which is a key contribution.
"""

import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

# =========================================================================
# Feature mapping: dataset-specific column -> standardized name
# Only features with clear semantic equivalents are mapped.
# =========================================================================

# Standardized feature names and their descriptions
COMMON_FEATURES = {
    "duration": "Flow duration in seconds",
    "src_bytes": "Bytes sent from source to destination",
    "dst_bytes": "Bytes sent from destination to source",
    "protocol_type": "Network protocol (TCP/UDP/ICMP)",
    "service": "Destination service type",
    "src_packets": "Packets sent from source",
    "dst_packets": "Packets sent from destination",
    "total_fwd_packets": "Forward packet count",
    "total_bwd_packets": "Backward packet count",
    "fwd_packet_length_mean": "Mean forward packet length",
    "bwd_packet_length_mean": "Mean backward packet length",
    "flow_bytes_per_sec": "Flow bytes per second",
    "flow_packets_per_sec": "Flow packets per second",
    "src_ttl": "Source time-to-live",
    "dst_ttl": "Destination time-to-live",
}

# Mapping from CICIDS2017 columns to standardized names
CICIDS2017_MAPPING = {
    "Flow Duration": "duration",
    "Total Fwd Packets": "total_fwd_packets",
    "Total Backward Packets": "total_bwd_packets",
    "Total Length of Fwd Packets": "src_bytes",
    "Total Length of Bwd Packets": "dst_bytes",
    "Fwd Packet Length Mean": "fwd_packet_length_mean",
    "Bwd Packet Length Mean": "bwd_packet_length_mean",
    "Flow Bytes/s": "flow_bytes_per_sec",
    "Flow Packets/s": "flow_packets_per_sec",
    "Fwd Packets/s": "fwd_packets_per_sec",
    "Bwd Packets/s": "bwd_packets_per_sec",
    "Fwd Header Length": "fwd_header_length",
    "Bwd Header Length": "bwd_header_length",
    "Packet Length Mean": "packet_length_mean",
    "Packet Length Std": "packet_length_std",
    "FIN Flag Count": "fin_flag_count",
    "SYN Flag Count": "syn_flag_count",
    "RST Flag Count": "rst_flag_count",
    "PSH Flag Count": "psh_flag_count",
    "ACK Flag Count": "ack_flag_count",
    "URG Flag Count": "urg_flag_count",
    "Down/Up Ratio": "down_up_ratio",
    "Average Packet Size": "avg_packet_size",
    "Init_Win_bytes_forward": "init_win_fwd",
    "Init_Win_bytes_backward": "init_win_bwd",
    "Active Mean": "active_mean",
    "Idle Mean": "idle_mean",
    "Destination Port": "dst_port",
}

# Mapping from UNSW-NB15 columns to standardized names
UNSW_NB15_MAPPING = {
    "dur": "duration",
    "sbytes": "src_bytes",
    "dbytes": "dst_bytes",
    "proto": "protocol_type",
    "service": "service",
    "Spkts": "total_fwd_packets",
    "Dpkts": "total_bwd_packets",
    "sttl": "src_ttl",
    "dttl": "dst_ttl",
    "sloss": "src_loss",
    "dloss": "dst_loss",
    "Sload": "src_load",
    "Dload": "dst_load",
    "smeansz": "fwd_packet_length_mean",
    "dmeansz": "bwd_packet_length_mean",
    "Sjit": "src_jitter",
    "Djit": "dst_jitter",
    "Sintpkt": "src_inter_packet_time",
    "Dintpkt": "dst_inter_packet_time",
    "tcprtt": "tcp_rtt",
    "synack": "syn_ack_time",
    "ackdat": "ack_data_time",
    "ct_state_ttl": "ct_state_ttl",
    "ct_srv_src": "ct_srv_src",
    "ct_srv_dst": "ct_srv_dst",
    "ct_dst_ltm": "ct_dst_ltm",
    "ct_src_ltm": "ct_src_ltm",
    "state": "state",
    "trans_depth": "trans_depth",
    "res_bdy_len": "response_body_len",
    "is_sm_ips_ports": "is_same_ip_port",
    "is_ftp_login": "is_ftp_login",
}

# Mapping from NSL-KDD columns to standardized names
NSL_KDD_MAPPING = {
    "duration": "duration",
    "src_bytes": "src_bytes",
    "dst_bytes": "dst_bytes",
    "protocol_type": "protocol_type",
    "service": "service",
    "flag": "state",
    "land": "is_same_ip_port",
    "wrong_fragment": "wrong_fragment",
    "urgent": "urgent",
    "hot": "hot_indicators",
    "num_failed_logins": "num_failed_logins",
    "logged_in": "logged_in",
    "num_compromised": "num_compromised",
    "root_shell": "root_shell",
    "su_attempted": "su_attempted",
    "num_root": "num_root",
    "num_file_creations": "num_file_creations",
    "num_shells": "num_shells",
    "count": "connection_count",
    "srv_count": "srv_count",
    "serror_rate": "serror_rate",
    "srv_serror_rate": "srv_serror_rate",
    "rerror_rate": "rerror_rate",
    "srv_rerror_rate": "srv_rerror_rate",
    "same_srv_rate": "same_srv_rate",
    "diff_srv_rate": "diff_srv_rate",
    "dst_host_count": "dst_host_count",
    "dst_host_srv_count": "dst_host_srv_count",
    "dst_host_same_srv_rate": "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate": "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate": "dst_host_same_src_port_rate",
    "dst_host_serror_rate": "dst_host_serror_rate",
    "dst_host_srv_serror_rate": "dst_host_srv_serror_rate",
    "dst_host_rerror_rate": "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate": "dst_host_srv_rerror_rate",
}

DATASET_MAPPINGS = {
    "cicids2017": CICIDS2017_MAPPING,
    "unsw_nb15": UNSW_NB15_MAPPING,
    "nsl_kdd": NSL_KDD_MAPPING,
}


def align_features(df, dataset_name, target_features=None):
    """
    Rename dataset-specific columns to standardized names.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset (must include 'label' and 'attack_type' columns)
    dataset_name : str
        One of: 'cicids2017', 'unsw_nb15', 'nsl_kdd'
    target_features : list of str, optional
        If provided, only keep these standardized features.
        If None, keep all mapped features.

    Returns
    -------
    pd.DataFrame with standardized column names + 'label' + 'attack_type'
    """
    if dataset_name not in DATASET_MAPPINGS:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    mapping = DATASET_MAPPINGS[dataset_name]

    # Only rename columns that actually exist in the dataframe
    available_mapping = {k: v for k, v in mapping.items() if k in df.columns}
    df_aligned = df.rename(columns=available_mapping)

    # Keep only mapped features + label columns
    mapped_features = list(available_mapping.values())
    keep_cols = mapped_features + ["label", "attack_type"]
    keep_cols = [c for c in keep_cols if c in df_aligned.columns]
    df_aligned = df_aligned[keep_cols]

    # If target_features specified, only keep those (+ labels)
    if target_features is not None:
        keep = [f for f in target_features if f in df_aligned.columns]
        missing = [f for f in target_features if f not in df_aligned.columns]
        if missing:
            logger.warning(
                f"Dataset '{dataset_name}' missing features: {missing}. "
                "These will be filled with 0."
            )
            for feat in missing:
                df_aligned[feat] = 0
        keep_cols = keep + ["label", "attack_type"]
        df_aligned = df_aligned[keep_cols]

    logger.info(
        f"Aligned {dataset_name}: {len(available_mapping)} features mapped, "
        f"{df_aligned.shape[1] - 2} features retained"
    )
    return df_aligned


def find_common_features(dataset_names=None):
    """
    Find features that exist across all specified datasets.

    Returns the intersection of standardized feature names — these are
    features we can reliably use for cross-dataset experiments.
    """
    if dataset_names is None:
        dataset_names = list(DATASET_MAPPINGS.keys())

    feature_sets = []
    for name in dataset_names:
        mapped_values = set(DATASET_MAPPINGS[name].values())
        feature_sets.append(mapped_values)

    common = feature_sets[0]
    for fs in feature_sets[1:]:
        common = common.intersection(fs)

    common = sorted(common)
    logger.info(
        f"Common features across {dataset_names}: {len(common)} features"
    )
    return common


def prepare_cross_dataset(datasets, dataset_names):
    """
    Prepare multiple datasets for cross-dataset evaluation by aligning
    them to a common feature space.

    Parameters
    ----------
    datasets : dict
        {dataset_name: pd.DataFrame} — raw loaded datasets
    dataset_names : list of str
        Names of datasets to align

    Returns
    -------
    dict : {dataset_name: aligned_pd.DataFrame} using only common features
    """
    common_features = find_common_features(dataset_names)
    logger.info(f"Using {len(common_features)} common features for cross-dataset evaluation")

    aligned = {}
    for name in dataset_names:
        df = datasets[name]
        aligned[name] = align_features(df, name, target_features=common_features)
        logger.info(f"  {name}: {aligned[name].shape}")

    return aligned, common_features
