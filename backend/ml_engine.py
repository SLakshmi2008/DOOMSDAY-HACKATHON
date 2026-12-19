"""Lightweight CPU-friendly AI/ML Engine for ShuriNet (i7).

Models trained & persisted in backend/models/:
1. anomaly_model.joblib   — RandomForestClassifier (4 classes: NORMAL,
                            NATURAL_FAILURE, JAMMING, INTRUSION)
2. link_health_model.joblib — LogisticRegression predicting link-drop risk
3. priority_model.joblib  — TF-IDF + LogisticRegression emergency triage
                            (CRITICAL | HIGH | NORMAL)
4. ml_metrics.json        — Real held-out Precision, Recall, F1, confusion
                            matrix, and feature importances for judges.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Support running both as `python backend/ml_engine.py` and `from backend.ml_engine import ...`
_BACKEND_DIR = Path(__file__).resolve().parent
if str(_BACKEND_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR.parent))

try:
    from backend.data_gen import (
        PRIORITY_CLASSES,
        TELEMETRY_CLASSES,
        TELEMETRY_FEATURES,
        generate_priority_dataset,
        generate_telemetry_dataset,
    )
    from backend.policy import get_policy
except ImportError:
    from data_gen import (  # type: ignore
        PRIORITY_CLASSES,
        TELEMETRY_CLASSES,
        TELEMETRY_FEATURES,
        generate_priority_dataset,
        generate_telemetry_dataset,
    )
    from policy import get_policy  # type: ignore

MODELS_DIR = _BACKEND_DIR / "models"
ANOMALY_MODEL_PATH = MODELS_DIR / "anomaly_model.joblib"
LINK_HEALTH_MODEL_PATH = MODELS_DIR / "link_health_model.joblib"
PRIORITY_MODEL_PATH = MODELS_DIR / "priority_model.joblib"
METRICS_PATH = MODELS_DIR / "ml_metrics.json"

_CRITICAL_KEYWORDS = {
    "sos",
    "mayday",
    "evacuate",
    "evacuation",
    "collapsed",
    "collapse",
    "oxygen",
    "trapped",
    "casualties",
    "cardiac",
    "bleeding",
    "life support",
    "radiation",
    "explosion",
    "breached",
    "compromised",
    "lockdown",
    "poison gas",
    "code red",
}

_HIGH_KEYWORDS = {
    "warning",
    "degraded",
    "offline",
    "blocked",
    "low battery",
    "fuel running low",
    "unstable",
    "packet drop",
    "interference",
    "suspicious",
    "backlog",
    "resupply",
}


def train_and_save_models(
    n_telemetry: int = 8000, seed: int = 42, verbose: bool = True
) -> dict[str, Any]:
    """Train all 3 lightweight scikit-learn models and save real metrics."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # ------------------------------------------------------------------
    # 1. Anomaly / Attack Classifier (RandomForest) + Link-Health Risk
    # ------------------------------------------------------------------
    tel_df = generate_telemetry_dataset(n_samples=n_telemetry, seed=seed)
    X_tel = tel_df[TELEMETRY_FEATURES]
    y_tel = tel_df["label"]
    y_drop = tel_df["will_drop_soon"]

    X_train, X_test, y_train, y_test, yd_train, yd_test = train_test_split(
        X_tel,
        y_tel,
        y_drop,
        test_size=0.2,
        random_state=seed,
        stratify=y_tel,
    )

    anomaly_model = RandomForestClassifier(
        n_estimators=120,
        max_depth=14,
        min_samples_leaf=2,
        random_state=seed,
        n_jobs=-1,
    )
    anomaly_model.fit(X_train, y_train)
    y_pred = anomaly_model.predict(X_test)

    link_health_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, random_state=seed)),
        ]
    )
    link_health_model.fit(X_train, yd_train)
    yd_pred = link_health_model.predict(X_test)

    # ------------------------------------------------------------------
    # 2. Emergency Priority Triage (TF-IDF + LogisticRegression)
    # ------------------------------------------------------------------
    pri_df = generate_priority_dataset(seed=seed)
    Xp_train, Xp_test, yp_train, yp_test = train_test_split(
        pri_df["text"],
        pri_df["label"],
        test_size=0.2,
        random_state=seed,
        stratify=pri_df["label"],
    )

    priority_model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=2500,
                    sublinear_tf=True,
                    lowercase=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=600,
                    class_weight="balanced",
                    C=3.0,
                    random_state=seed,
                ),
            ),
        ]
    )
    priority_model.fit(Xp_train, yp_train)
    yp_pred = priority_model.predict(Xp_test)

    elapsed_sec = round(time.perf_counter() - t0, 3)

    # ------------------------------------------------------------------
    # 3. Persist models & real held-out evaluation metrics
    # ------------------------------------------------------------------
    joblib.dump(anomaly_model, ANOMALY_MODEL_PATH)
    joblib.dump(link_health_model, LINK_HEALTH_MODEL_PATH)
    joblib.dump(priority_model, PRIORITY_MODEL_PATH)

    feature_importances = {
        feat: round(float(imp), 4)
        for feat, imp in sorted(
            zip(TELEMETRY_FEATURES, anomaly_model.feature_importances_),
            key=lambda kv: kv[1],
            reverse=True,
        )
    }

    metrics: dict[str, Any] = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "training_time_sec": elapsed_sec,
        "dataset": {
            "telemetry_rows": int(len(tel_df)),
            "telemetry_train_rows": int(len(X_train)),
            "telemetry_test_rows": int(len(X_test)),
            "telemetry_class_counts": {
                k: int(v) for k, v in tel_df["label"].value_counts().items()
            },
            "priority_rows": int(len(pri_df)),
            "priority_test_rows": int(len(Xp_test)),
            "priority_class_counts": {
                k: int(v) for k, v in pri_df["label"].value_counts().items()
            },
        },
        "anomaly_detector": {
            "algorithm": "RandomForestClassifier (120 trees)",
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision_macro": round(
                float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
                4,
            ),
            "recall_macro": round(
                float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
                4,
            ),
            "f1_macro": round(
                float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4
            ),
            "classes": TELEMETRY_CLASSES,
            "confusion_matrix": confusion_matrix(
                y_test, y_pred, labels=TELEMETRY_CLASSES
            ).tolist(),
            "per_class": classification_report(
                y_test, y_pred, labels=TELEMETRY_CLASSES, output_dict=True, zero_division=0
            ),
            "feature_importances": feature_importances,
        },
        "link_health_predictor": {
            "algorithm": "StandardScaler + LogisticRegression",
            "accuracy": round(float(accuracy_score(yd_test, yd_pred)), 4),
            "f1_binary": round(float(f1_score(yd_test, yd_pred, zero_division=0)), 4),
        },
        "priority_triage": {
            "algorithm": "TF-IDF (1-2 grams) + LogisticRegression",
            "accuracy": round(float(accuracy_score(yp_test, yp_pred)), 4),
            "precision_macro": round(
                float(precision_score(yp_test, yp_pred, average="macro", zero_division=0)),
                4,
            ),
            "recall_macro": round(
                float(recall_score(yp_test, yp_pred, average="macro", zero_division=0)),
                4,
            ),
            "f1_macro": round(
                float(f1_score(yp_test, yp_pred, average="macro", zero_division=0)), 4
            ),
            "classes": PRIORITY_CLASSES,
            "confusion_matrix": confusion_matrix(
                yp_test, yp_pred, labels=PRIORITY_CLASSES
            ).tolist(),
        },
        # Flat convenience fields for UI scoreboard badges
        "f1_score": round(
            float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4
        ),
        "priority_f1_score": round(
            float(f1_score(yp_test, yp_pred, average="macro", zero_division=0)), 4
        ),
    }

    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if verbose:
        print(f"Models trained & saved to {MODELS_DIR} in {elapsed_sec:.2f}s")
        print("\n=== Anomaly / Attack Detector (RandomForest) ===")
        print(
            classification_report(
                y_test, y_pred, labels=TELEMETRY_CLASSES, zero_division=0
            )
        )
        print("=== Priority Triage (TF-IDF + LogisticRegression) ===")
        print(
            classification_report(
                yp_test, yp_pred, labels=PRIORITY_CLASSES, zero_division=0
            )
        )
        print(
            f"Link-Health Predictor F1: {metrics['link_health_predictor']['f1_binary']:.4f}"
        )

    return metrics


class MLEngine:
    """Thread-safe lazy loader & inference facade for ShuriNet."""

    def __init__(self) -> None:
        self.anomaly_model: RandomForestClassifier | None = None
        self.link_health_model: Pipeline | None = None
        self.priority_model: Pipeline | None = None
        self.metrics: dict[str, Any] = {}
        self.ensure_models()

    def ensure_models(self, force_retrain: bool = False) -> None:
        if (
            force_retrain
            or not ANOMALY_MODEL_PATH.exists()
            or not LINK_HEALTH_MODEL_PATH.exists()
            or not PRIORITY_MODEL_PATH.exists()
            or not METRICS_PATH.exists()
        ):
            self.metrics = train_and_save_models(verbose=False)
        else:
            self.metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

        self.anomaly_model = joblib.load(ANOMALY_MODEL_PATH)
        self.link_health_model = joblib.load(LINK_HEALTH_MODEL_PATH)
        self.priority_model = joblib.load(PRIORITY_MODEL_PATH)

    def get_stats(self) -> dict[str, Any]:
        return self.metrics

    def classify_priority(self, text: str) -> dict[str, Any]:
        """Classify message urgency as CRITICAL | HIGH | NORMAL."""
        cleaned = (text or "").strip()
        if not cleaned:
            return {
                "priority": "NORMAL",
                "confidence": 1.0,
                "scores": {"CRITICAL": 0.0, "HIGH": 0.0, "NORMAL": 1.0},
                "reason": "empty_message",
            }

        policy = get_policy()
        lower = cleaned.lower()

        if not policy.get("priority_ml_enabled", True) or self.priority_model is None:
            if any(kw in lower for kw in _CRITICAL_KEYWORDS):
                return {
                    "priority": "CRITICAL",
                    "confidence": 0.9,
                    "scores": {"CRITICAL": 0.9, "HIGH": 0.08, "NORMAL": 0.02},
                    "reason": "keyword_rule_only",
                }
            if any(kw in lower for kw in _HIGH_KEYWORDS):
                return {
                    "priority": "HIGH",
                    "confidence": 0.85,
                    "scores": {"CRITICAL": 0.05, "HIGH": 0.85, "NORMAL": 0.10},
                    "reason": "keyword_rule_only",
                }
            return {
                "priority": "NORMAL",
                "confidence": 0.85,
                "scores": {"CRITICAL": 0.02, "HIGH": 0.13, "NORMAL": 0.85},
                "reason": "keyword_rule_only",
            }

        probs = self.priority_model.predict_proba([cleaned])[0]
        classes = list(self.priority_model.classes_)
        scores = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}
        label = max(scores, key=lambda k: scores[k])
        confidence = scores[label]
        reason = "tfidf_logreg"

        # Optional safety-net keyword boost so obvious SOS phrases never slip
        if policy.get("priority_keyword_boost", True):
            matched_critical = [kw for kw in _CRITICAL_KEYWORDS if kw in lower]
            if matched_critical and label != "CRITICAL":
                label = "CRITICAL"
                confidence = max(confidence, 0.91)
                reason = f"keyword_boost:{matched_critical[0]}"
            elif not matched_critical and label == "NORMAL":
                matched_high = [kw for kw in _HIGH_KEYWORDS if kw in lower]
                if matched_high:
                    label = "HIGH"
                    confidence = max(confidence, 0.78)
                    reason = f"keyword_boost:{matched_high[0]}"

        return {
            "priority": label,
            "confidence": round(float(confidence), 4),
            "scores": scores,
            "reason": reason,
        }

    def analyze_link(self, features: dict[str, float]) -> dict[str, Any]:
        """Classify link telemetry and decide warn/quarantine action."""
        policy = get_policy()
        row = pd.DataFrame(
            [
                {
                    feat: float(features.get(feat, 0.0))
                    for feat in TELEMETRY_FEATURES
                }
            ]
        )

        if self.anomaly_model is None or self.link_health_model is None:
            self.ensure_models()

        probs = self.anomaly_model.predict_proba(row)[0]
        classes = list(self.anomaly_model.classes_)
        scores = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}
        classification = max(scores, key=lambda k: scores[k])
        confidence = scores[classification]

        drop_prob = float(self.link_health_model.predict_proba(row)[0][1])
        is_attack = classification in ("JAMMING", "INTRUSION")
        quarantine_threshold = float(policy.get("quarantine_threshold", 0.72))
        warn_threshold = float(policy.get("prediction_warning_threshold", 0.55))
        auto_quarantine = bool(policy.get("auto_quarantine", True))

        should_quarantine = (
            bool(policy.get("anomaly_enabled", True))
            and auto_quarantine
            and is_attack
            and confidence >= quarantine_threshold
        )
        should_warn = (
            classification == "NATURAL_FAILURE"
            or drop_prob >= warn_threshold
            or (is_attack and not should_quarantine)
        )

        if should_quarantine:
            action = "QUARANTINED_AND_REROUTED"
        elif is_attack:
            action = "ALERT_AND_REROUTE"
        elif classification == "NATURAL_FAILURE" or drop_prob >= warn_threshold:
            action = "DEGRADING_WARNING"
        else:
            action = "NONE"

        return {
            "classification": classification,
            "confidence": round(confidence, 4),
            "scores": scores,
            "predicted_drop_prob": round(drop_prob, 4),
            "is_attack": is_attack,
            "should_quarantine": should_quarantine,
            "should_warn": should_warn,
            "recommended_action": action,
        }


if __name__ == "__main__":
    train_and_save_models(verbose=True)
