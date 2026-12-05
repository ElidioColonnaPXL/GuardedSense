"""GS-0002: network anomaly detection on NSL-KDD (random forest, 5 classes).

Follows the HTB Academy "Applications of AI in InfoSec" network anomaly lesson: one-hot
protocol_type and service, 34 numeric connection features, attacks grouped into DoS, Probe,
Privilege (U2R) and Access (R2L), split 56/24/20 into train/validation/test.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from guardedsense import Split, TrainResult
from guardedsense.data import require

LABELS = ["Normal", "DoS", "Probe", "Privilege", "Access"]

COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login",
    "count", "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "attack", "level",
]
NUMERIC = [
    "duration", "src_bytes", "dst_bytes", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "num_compromised", "root_shell", "su_attempted",
    "num_root", "num_file_creations", "num_shells", "num_access_files",
    "num_outbound_cmds", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]
FAMILIES = {
    1: ["apache2", "back", "land", "neptune", "mailbomb", "pod", "processtable", "smurf", "teardrop", "udpstorm", "worm"],
    2: ["ipsweep", "mscan", "nmap", "portsweep", "saint", "satan"],
    3: ["buffer_overflow", "loadmodule", "perl", "ps", "rootkit", "sqlattack", "xterm"],
    4: ["ftp_write", "guess_passwd", "httptunnel", "imap", "multihop", "named", "phf", "sendmail",
        "snmpgetattack", "snmpguess", "spy", "warezclient", "warezmaster", "xlock", "xsnoop"],
}
ATTACK_TO_CLASS = {a: cls for cls, attacks in FAMILIES.items() for a in attacks}


def load(data_dir: Path) -> pd.DataFrame:
    folder = require("nsl-kdd", data_dir)
    parts = [pd.read_csv(folder / f, names=COLUMNS) for f in ("KDDTrain+.txt", "KDDTest+.txt")]
    return pd.concat(parts, ignore_index=True)


def features(df: pd.DataFrame) -> pd.DataFrame:
    return pd.get_dummies(df[["protocol_type", "service"]]).join(df[NUMERIC])


def train(data_dir: Path, seed: int | None = None) -> TrainResult:
    seed = 1337 if seed is None else seed
    df = load(data_dir)
    X = features(df)
    y = df["attack"].map(ATTACK_TO_CLASS).fillna(0).astype(int)
    unmapped = sorted(set(df["attack"]) - set(ATTACK_TO_CLASS) - {"normal"})

    X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=0.3, random_state=seed)

    model = RandomForestClassifier(random_state=seed, n_jobs=-1)
    model.fit(X_train, y_train)

    importance = dict(zip(X.columns, (round(float(v), 4) for v in model.feature_importances_)))
    counts = y.value_counts().sort_index()
    return TrainResult(
        estimator=model,
        labels=LABELS,
        splits={
            "validation": Split(y_val, model.predict(X_val), model.predict_proba(X_val)),
            "test": Split(y_test, model.predict(X_test), model.predict_proba(X_test)),
        },
        params={
            "random_state": seed,
            "estimator": "RandomForestClassifier (scikit-learn defaults, 100 trees)",
            "split": "80/20 train+val/test, then 70/30 train/val (56/24/20 overall)",
            "features": X.shape[1],
        },
        feature_importance=importance,
        data_summary={
            "connections": len(df),
            **{f"class {LABELS[i]}": int(counts.get(i, 0)) for i in range(len(LABELS))},
            "train / validation / test": f"{len(X_train):,} / {len(X_val):,} / {len(X_test):,}",
        },
        notes=[
            "The HTB lesson's mapping lists 'http_tunnel' and 'xclock', but the dataset spells them 'httptunnel' and 'xlock', "
            "so in the lesson those 142 attack connections (133 + 9, both remote-to-local) were silently labelled Normal. "
            "They are mapped to Access here, which is why the Normal count is 77,054 instead of the lesson's 77,196.",
            *([f"Attack names with no family, counted as Normal: {', '.join(unmapped)}."] if unmapped else []),
            "Train, validation and test are random splits of the combined KDDTrain+ and KDDTest+ files. "
            "NSL-KDD's official KDDTest+ holds attack types missing from training; scoring on it instead is the harder, more realistic test.",
        ],
    )
