"""Upgraded CPU-friendly AI/ML Engine for ShuriNet (i7).

Models trained & persisted (zlib-compressed) in backend/models/:
1. anomaly_model.joblib     — RandomForestClassifier (200 trees) trained on
                              20,000 noisy telemetry rows with early-stage
                              jamming & stealthy intrusion cases.
2. isoforest_model.joblib   — IsolationForest trained ONLY on NORMAL traffic
                              to flag unseen / zero-day anomalies during the
                              2:00 PM twist.
3. link_health_model.joblib — GradientBoostingClassifier predicting nonlinear
                              link-drop probability.
4. priority_model.joblib    — Word + Character n-gram TF-IDF + LogisticRegression
                              for typo-resilient emergency triage (CRITICAL |
                              HIGH | NORMAL), incl. hard negatives.
5. ml_metrics.json          — Real held-out test metrics, 5-fold CV macro F1,
                              macro ROC-AUC, confusion matrices, feature
                              importances, and unseen stress-test results.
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
from sklearn.ensemble import (
    GradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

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
ISOFOREST_MODEL_PATH = MODELS_DIR / "isoforest_model.joblib"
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

# Brand-new sentences NEVER seen during training (proves real generalization!)
UNSEEN_PRIORITY_STRESS_TEST: list[tuple[str, str]] = [
    ("Someone fell unconscious and isnt breathing in the stairwell", "CRITICAL"),
    ("We are stuck under concrete please send rescue dogs", "CRITICAL"),
    ("Hackers stole the master signing key shut down node 3 now", "CRITICAL"),
    ("ICU backup power just died two patients on ventilators", "CRITICAL"),
    ("oxygn tank empty pls hlep asap", "CRITICAL"),
    ("Heavy smoke pouring out of the basement exit doors", "CRITICAL"),
    ("Diesel tank for generator will run out in 3 hours", "HIGH"),
    ("Relay tower link keeps flapping every few seconds", "HIGH"),
    ("Storm knocked our dish sideways bandwidth dropped", "HIGH"),
    ("Lots of weird failed auth attempts from unknown peer", "HIGH"),
    ("East highway closed until morning reroute the water truck", "HIGH"),
    ("Got the updated roster thanks for sending", "NORMAL"),
    ("Is anyone bringing snacks to the control room", "NORMAL"),
    ("We finished the fire safety drill and signed the log", "NORMAL"),
    ("Good evening all metrics steady on my side", "NORMAL"),
    ("False alarm earlier just a loose cable check", "NORMAL"),
    ("Just testing if this chat works hello", "NORMAL"),
    ("Reminder to charge your phone before the meeting", "NORMAL"),
]


def train_and_save_models(
    n_telemetry: int = 20000, seed: int = 42, verbose: bool = True
) -> dict[str, Any]:
    """Train all 4 CPU-friendly models, cross-validate, stress-test & save."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # ------------------------------------------------------------------
    # 1. Telemetry Models: RandomForest + IsolationForest + GradBoost
    # ------------------------------------------------------------------
    tel_df = generate_telemetry_dataset(n_samples=n_telemetry, seed=seed)
    X_tel = tel_df[TELEMETRY_FEATURES]
    y_tel = tel_df["label"]
    y_drop = tel_df["will_drop_soon"]

    X_train, X_test, y_train, y_test, yd_train, yd_test = train_test_split(
        X_tel, y_tel, y_drop, test_size=0.2, random_state=seed, stratify=y_tel
    )

    anomaly_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=18,
        min_samples_leaf=2,
        random_state=seed,
        n_jobs=-1,
    )
    anomaly_model.fit(X_train, y_train)
    y_pred = anomaly_model.predict(X_test)
    y_proba = anomaly_model.predict_proba(X_test)

    # Multi-class ROC-AUC (One-vs-Rest macro)
    roc_auc = float(
        roc_auc_score(
            y_test, y_proba, multi_class="ovr", average="macro", labels=anomaly_model.classes_
        )
    )

    # 5-fold stratified CV on a fast subsample (10k rows) so training stays quick
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_sample = tel_df.sample(n=min(10000, len(tel_df)), random_state=seed)
    cv_rf = RandomForestClassifier(
        n_estimators=100, max_depth=16, min_samples_leaf=2, random_state=seed, n_jobs=-1
    )
    cv_f1_scores = cross_val_score(
        cv_rf,
        cv_sample[TELEMETRY_FEATURES],
        cv_sample["label"],
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
    )

    # Unsupervised IsolationForest trained ONLY on NORMAL baseline traffic
    X_normal_train = X_train[y_train == "NORMAL"]
    isoforest_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "iso",
                IsolationForest(
                    n_estimators=150,
                    contamination=0.04,
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    isoforest_model.fit(X_normal_train)
    # Test zero-day detection rate: NORMAL vs ANY abnormal class
    iso_pred_binary = (isoforest_model.predict(X_test) == -1).astype(int)
    y_abnormal_binary = (y_test != "NORMAL").astype(int)
    iso_f1 = float(f1_score(y_abnormal_binary, iso_pred_binary, zero_division=0))

    # Nonlinear link-drop predictor (GradientBoosting)
    link_health_model = GradientBoostingClassifier(
        n_estimators=140,
        learning_rate=0.08,
        max_depth=4,
        random_state=seed,
    )
    link_health_model.fit(X_train, yd_train)
    yd_pred = link_health_model.predict(X_test)
    yd_proba = link_health_model.predict_proba(X_test)[:, 1]
    link_auc = float(roc_auc_score(yd_test, yd_proba))

    # ------------------------------------------------------------------
    # 2. Priority Triage (Word + Char TF-IDF + LogisticRegression)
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
                "features",
                FeatureUnion(
                    [
                        (
                            "word",
                            TfidfVectorizer(
                                ngram_range=(1, 2),
                                max_features=4000,
                                sublinear_tf=True,
                                lowercase=True,
                            ),
                        ),
                        (
                            "char",
                            TfidfVectorizer(
                                analyzer="char_wb",
                                ngram_range=(3, 5),
                                max_features=5000,
                                sublinear_tf=True,
                                lowercase=True,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=800,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )
    priority_model.fit(Xp_train, yp_train)
    yp_pred = priority_model.predict(Xp_test)

    # 5-fold CV for priority triage
    pri_cv_scores = cross_val_score(
        priority_model, pri_df["text"], pri_df["label"], cv=cv, scoring="f1_macro", n_jobs=-1
    )

    # Unseen real-world stress test
    stress_texts = [t for t, _ in UNSEEN_PRIORITY_STRESS_TEST]
    stress_true = [y for _, y in UNSEEN_PRIORITY_STRESS_TEST]
    stress_pred = list(priority_model.predict(stress_texts))
    stress_correct = sum(p == t for p, t in zip(stress_pred, stress_true))
    stress_acc = round(stress_correct / len(stress_true), 4)
    stress_misses = [
        {"text": txt, "expected": exp, "predicted": pred}
        for txt, exp, pred in zip(stress_texts, stress_true, stress_pred)
        if exp != pred
    ]

    elapsed_sec = round(time.perf_counter() - t0, 3)

    # ------------------------------------------------------------------
    # 3. Persist compressed models & real metrics
    # ------------------------------------------------------------------
    joblib.dump(anomaly_model, ANOMALY_MODEL_PATH, compress=3)
    joblib.dump(isoforest_model, ISOFOREST_MODEL_PATH, compress=3)
    joblib.dump(link_health_model, LINK_HEALTH_MODEL_PATH, compress=3)
    joblib.dump(priority_model, PRIORITY_MODEL_PATH, compress=3)

    feature_importances = {
        feat: round(float(imp), 4)
        for feat, imp in sorted(
            zip(TELEMETRY_FEATURES, anomaly_model.feature_importances_),
            key=lambda kv: kv[1],
            reverse=True,
        )
    }

    f1_macro = round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4)
    pri_f1_macro = round(
        float(f1_score(yp_test, yp_pred, average="macro", zero_division=0)), 4
    )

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
            "algorithm": "RandomForestClassifier (200 trees, depth=18)",
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision_macro": round(
                float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4
            ),
            "recall_macro": round(
                float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4
            ),
            "f1_macro": f1_macro,
            "cv_5fold_f1_mean": round(float(np.mean(cv_f1_scores)), 4),
            "cv_5fold_f1_std": round(float(np.std(cv_f1_scores)), 4),
            "roc_auc_macro_ovr": round(roc_auc, 4),
            "classes": TELEMETRY_CLASSES,
            "confusion_matrix": confusion_matrix(
                y_test, y_pred, labels=TELEMETRY_CLASSES
            ).tolist(),
            "per_class": classification_report(
                y_test, y_pred, labels=TELEMETRY_CLASSES, output_dict=True, zero_division=0
            ),
            "feature_importances": feature_importances,
        },
        "zero_day_detector": {
            "algorithm": "IsolationForest (150 trees, trained on NORMAL only)",
            "binary_f1": round(iso_f1, 4),
        },
        "link_health_predictor": {
            "algorithm": "GradientBoostingClassifier (140 trees, depth=4)",
            "accuracy": round(float(accuracy_score(yd_test, yd_pred)), 4),
            "f1_binary": round(float(f1_score(yd_test, yd_pred, zero_division=0)), 4),
            "roc_auc": round(link_auc, 4),
        },
        "priority_triage": {
            "algorithm": "Word(1-2) + CharWB(3-5) TF-IDF + LogisticRegression",
            "accuracy": round(float(accuracy_score(yp_test, yp_pred)), 4),
            "precision_macro": round(
                float(precision_score(yp_test, yp_pred, average="macro", zero_division=0)), 4
            ),
            "recall_macro": round(
                float(recall_score(yp_test, yp_pred, average="macro", zero_division=0)), 4
            ),
            "f1_macro": pri_f1_macro,
            "cv_5fold_f1_mean": round(float(np.mean(pri_cv_scores)), 4),
            "unseen_stress_accuracy": stress_acc,
            "unseen_stress_total": len(stress_true),
            "unseen_stress_correct": stress_correct,
            "unseen_stress_misses": stress_misses,
            "classes": PRIORITY_CLASSES,
            "confusion_matrix": confusion_matrix(
                yp_test, yp_pred, labels=PRIORITY_CLASSES
            ).tolist(),
        },
        # Flat convenience fields for UI scoreboard badges
        "f1_score": f1_macro,
        "priority_f1_score": pri_f1_macro,
    }

    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if verbose:
        print(f"Models trained & saved (compressed) to {MODELS_DIR} in {elapsed_sec:.2f}s")
        print("\n=== 1. Anomaly / Attack Detector (RandomForest, 20k rows) ===")
        print(classification_report(y_test, y_pred, labels=TELEMETRY_CLASSES, zero_division=0))
        print(
            f"5-fold CV Macro F1: {np.mean(cv_f1_scores):.4f} ± {np.std(cv_f1_scores):.4f} "
            f"| Macro ROC-AUC: {roc_auc:.4f}"
        )
        print(f"IsolationForest (unsupervised zero-day) binary F1: {iso_f1:.4f}")
        print(
            f"GradientBoosting Link-Health F1: {metrics['link_health_predictor']['f1_binary']:.4f} "
            f"| ROC-AUC: {link_auc:.4f}"
        )
        print("\n=== 2. Priority Triage (Word+Char TF-IDF + LogReg) ===")
        print(classification_report(yp_test, yp_pred, labels=PRIORITY_CLASSES, zero_division=0))
        print(f"5-fold CV Macro F1: {np.mean(pri_cv_scores):.4f}")
        print(f"UNSEEN Stress Test: {stress_correct}/{len(stress_true)} ({stress_acc:.1%})")
        if stress_misses:
            print("Misses:", stress_misses)

    return metrics


class MLEngine:
    """Thread-safe lazy loader & inference facade for ShuriNet."""

    def __init__(self) -> None:
        self.anomaly_model: RandomForestClassifier | None = None
        self.isoforest_model: Pipeline | None = None
        self.link_health_model: GradientBoostingClassifier | None = None
        self.priority_model: Pipeline | None = None
        self.metrics: dict[str, Any] = {}
        self.ensure_models()

    def ensure_models(self, force_retrain: bool = False) -> None:
        if (
            force_retrain
            or not ANOMALY_MODEL_PATH.exists()
            or not ISOFOREST_MODEL_PATH.exists()
            or not LINK_HEALTH_MODEL_PATH.exists()
            or not PRIORITY_MODEL_PATH.exists()
            or not METRICS_PATH.exists()
        ):
            self.metrics = train_and_save_models(verbose=False)
        else:
            self.metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

        self.anomaly_model = joblib.load(ANOMALY_MODEL_PATH)
        self.isoforest_model = joblib.load(ISOFOREST_MODEL_PATH)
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
        reason = "tfidf_word_char_logreg"

        # Safety-net boost only for unambiguous SOS phrases (respects hard negatives)
        harmless_context = any(
            phrase in lower for phrase in ("drill", "false alarm", "movie", "documentary", "handbook", "no emergency")
        )
        if policy.get("priority_keyword_boost", True) and not harmless_context:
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
        """Classify link telemetry + IsolationForest novelty score."""
        policy = get_policy()
        row = pd.DataFrame(
            [{feat: float(features.get(feat, 0.0)) for feat in TELEMETRY_FEATURES}]
        )

        if self.anomaly_model is None or self.link_health_model is None:
            self.ensure_models()

        probs = self.anomaly_model.predict_proba(row)[0]
        classes = list(self.anomaly_model.classes_)
        scores = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}
        classification = max(scores, key=lambda k: scores[k])
        confidence = scores[classification]

        drop_prob = float(self.link_health_model.predict_proba(row)[0][1])

        zero_day_anomaly = False
        anomaly_score = 0.0
        if self.isoforest_model is not None:
            zero_day_anomaly = bool(self.isoforest_model.predict(row)[0] == -1)
            anomaly_score = round(float(-self.isoforest_model.decision_function(row)[0]), 4)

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
            or (zero_day_anomaly and classification == "NORMAL")
            or (is_attack and not should_quarantine)
        )

        if should_quarantine:
            action = "QUARANTINED_AND_REROUTED"
        elif is_attack:
            action = "ALERT_AND_REROUTE"
        elif classification == "NATURAL_FAILURE" or drop_prob >= warn_threshold or zero_day_anomaly:
            action = "DEGRADING_WARNING"
        else:
            action = "NONE"

        return {
            "classification": classification,
            "confidence": round(confidence, 4),
            "scores": scores,
            "predicted_drop_prob": round(drop_prob, 4),
            "zero_day_anomaly": zero_day_anomaly,
            "anomaly_score": anomaly_score,
            "is_attack": is_attack,
            "should_quarantine": should_quarantine,
            "should_warn": should_warn,
            "recommended_action": action,
        }


if __name__ == "__main__":
    train_and_save_models(verbose=True)
