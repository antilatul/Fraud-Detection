import os, json, warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, classification_report, confusion_matrix
from sklearn.utils import resample

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data_generator import generate_transactions
from src.feature_engineering import engineer_features, FEATURE_COLS

warnings.filterwarnings('ignore')
RANDOM_STATE = 42


def oversample_minority(X_train, y_train):
    df = X_train.copy()
    df['__target__'] = y_train.values
    majority = df[df['__target__'] == 0]
    minority = df[df['__target__'] == 1]
    minority_up = resample(minority, replace=True,
                           n_samples=len(majority), random_state=RANDOM_STATE)
    balanced = pd.concat([majority, minority_up]).sample(frac=1, random_state=RANDOM_STATE)
    return balanced.drop('__target__', axis=1), balanced['__target__']


def get_models():
    return {
        'Logistic Regression': LogisticRegression(
            max_iter=1000, class_weight='balanced', C=0.1, random_state=RANDOM_STATE),
        'Random Forest': RandomForestClassifier(
            n_estimators=200, max_depth=10, class_weight='balanced',
            n_jobs=-1, random_state=RANDOM_STATE),
        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=150, max_depth=5, learning_rate=0.1, random_state=RANDOM_STATE),
    }


def train_and_evaluate(X_train, y_train, X_test, y_test):
    trained, results = {}, {}
    for name, model in get_models().items():
        print(f"\n  ▶ Training: {name}")
        model.fit(X_train, y_train)
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        report  = classification_report(y_test, y_pred, output_dict=True)
        results[name] = {
            'roc_auc':         round(roc_auc_score(y_test, y_proba), 4),
            'avg_precision':   round(average_precision_score(y_test, y_proba), 4),
            'precision':       round(report['1']['precision'], 4),
            'recall':          round(report['1']['recall'], 4),
            'f1':              round(report['1']['f1-score'], 4),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
        }
        trained[name] = model
        print(f"    ROC-AUC: {results[name]['roc_auc']}  F1: {results[name]['f1']}")
    return trained, results


def run_pipeline():
    print("=" * 55)
    print("   FraudGuard — ML Training Pipeline")
    print("=" * 55)

    print("\n[1/5] Generating dataset...")
    df = generate_transactions(10_000, save=True)

    print("\n[2/5] Engineering features...")
    df = engineer_features(df)
    X, y = df[FEATURE_COLS], df['is_fraud']

    print("\n[3/5] Train/test split (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

    print("\n[4/5] Oversampling minority class...")
    X_bal, y_bal = oversample_minority(X_train, y_train)

    print("\n[5/5] Scaling & training models...")
    scaler = StandardScaler()
    X_bal_sc  = scaler.fit_transform(X_bal)
    X_test_sc = scaler.transform(X_test)

    trained, results = train_and_evaluate(X_bal_sc, y_bal, X_test_sc, y_test)

    best_name = max(results, key=lambda k: results[k]['roc_auc'])

    print("\n" + "=" * 55)
    print(f"  {'Model':<25} {'AUC':>7} {'F1':>7}")
    print("-" * 55)
    for name, m in results.items():
        tag = " ◀ BEST" if name == best_name else ""
        print(f"  {name:<25} {m['roc_auc']:>7.4f} {m['f1']:>7.4f}{tag}")
    print("=" * 55)

    os.makedirs('models', exist_ok=True)
    joblib.dump(trained[best_name], 'models/best_model.pkl')
    joblib.dump(scaler,             'models/scaler.pkl')
    joblib.dump(trained,            'models/all_models.pkl')

    fi = {}
    if hasattr(trained[best_name], 'feature_importances_'):
        fi = dict(zip(FEATURE_COLS,
                      [round(v, 5) for v in trained[best_name].feature_importances_]))
        fi = dict(sorted(fi.items(), key=lambda x: x[1], reverse=True))

    payload = {
        'best_model':         best_name,
        'model_results':      results,
        'feature_importance': fi,
        'dataset_stats': {
            'total':      len(df),
            'fraud':      int(y.sum()),
            'legit':      int((y == 0).sum()),
            'fraud_rate': round(float(y.mean()) * 100, 2),
        }
    }
    with open('models/results.json', 'w') as f:
        json.dump(payload, f, indent=2)

    print(f"\n✓ Saved → models/best_model.pkl")
    print(f"✓ Best  : {best_name}  (AUC: {results[best_name]['roc_auc']})")


if __name__ == '__main__':
    run_pipeline()