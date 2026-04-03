import os, joblib
import numpy as np

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.feature_engineering import extract_single_transaction

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
_model = _scaler = None


def _load():
    global _model, _scaler
    if _model is None:
        p = os.path.join(MODEL_DIR, 'best_model.pkl')
        if not os.path.exists(p):
            raise FileNotFoundError("Run: python src/train.py  first")
        _model  = joblib.load(p)
        _scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
    return _model, _scaler


def predict_single(transaction):
    model, scaler = _load()
    features = extract_single_transaction(transaction)
    scaled   = scaler.transform([features])
    prob     = float(model.predict_proba(scaled)[0][1])
    label    = 'FRAUD' if prob >= 0.5 else 'LEGITIMATE'
    risk     = 'HIGH' if prob > 0.75 else ('MEDIUM' if prob > 0.40 else 'LOW')
    return {
        'transaction_id':    transaction.get('transaction_id', 'N/A'),
        'fraud_probability': round(prob, 4),
        'prediction':        label,
        'risk_level':        risk,
        'flags': {
            'is_night':     bool(features[4]),
            'is_foreign':   bool(transaction.get('is_foreign', 0)),
            'rapid_txn':    bool(features[8]),
            'large_amount': bool(features[2]),
            'far_location': bool(features[11]),
            'new_card':     bool(features[13]),
        }
    }


def predict_batch(transactions):
    model, scaler = _load()
    matrix = [extract_single_transaction(t) for t in transactions]
    scaled = scaler.transform(matrix)
    probs  = model.predict_proba(scaled)[:, 1]
    return [{
        'transaction_id':    t.get('transaction_id', 'N/A'),
        'fraud_probability': round(float(p), 4),
        'prediction':        'FRAUD' if p >= 0.5 else 'LEGITIMATE',
        'risk_level':        'HIGH' if p > 0.75 else ('MEDIUM' if p > 0.40 else 'LOW'),
    } for t, p in zip(transactions, probs)]