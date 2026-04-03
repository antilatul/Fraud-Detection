import numpy as np
import pandas as pd

MERCHANT_RISK_MAP = {
    'atm': 3, 'online': 2, 'travel': 2,
    'gas': 1, 'dining': 1, 'retail': 1, 'grocery': 0,
}

FEATURE_COLS = [
    'amount_log', 'amt_vs_avg_ratio', 'is_large_txn', 'is_round_amount',
    'is_night', 'is_weekend', 'hour_sin', 'hour_cos',
    'rapid_succession', 'gap_log', 'dist_log', 'is_far_txn',
    'card_age_log', 'new_card', 'merchant_risk', 'is_foreign', 'risk_score'
]


def engineer_features(df):
    df = df.copy()

    # Amount
    df['amount_log']       = np.log1p(df['amount'])
    df['amt_vs_avg_ratio'] = df['amount'] / (df['user_avg_amt'] + 1e-6)
    df['is_large_txn']     = (df['amount'] > df['user_avg_amt'] * 3).astype(int)
    df['is_round_amount']  = (df['amount'] % 50 < 1.0).astype(int)

    # Time
    df['is_night']   = df['hour'].apply(lambda h: 1 if (h < 6 or h >= 22) else 0)
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['hour_sin']   = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos']   = np.cos(2 * np.pi * df['hour'] / 24)

    # Velocity
    df['rapid_succession'] = (df['prev_txn_gap'] < 5).astype(int)
    df['gap_log']          = np.log1p(df['prev_txn_gap'])

    # Location
    df['dist_log']   = np.log1p(df['distance_km'])
    df['is_far_txn'] = (df['distance_km'] > 100).astype(int)

    # Card
    df['card_age_log'] = np.log1p(df['card_age_days'])
    df['new_card']     = (df['card_age_days'] < 30).astype(int)

    # Merchant
    df['merchant_risk'] = df['merchant_cat'].map(MERCHANT_RISK_MAP).fillna(1).astype(int)

    # Composite risk score
    df['risk_score'] = (
        df['is_night']         * 2 +
        df['is_foreign']       * 3 +
        df['is_large_txn']     * 2 +
        df['rapid_succession'] * 3 +
        df['is_far_txn']       * 2 +
        df['merchant_risk']        +
        df['new_card']         * 2
    )
    return df


def extract_single_transaction(data):
    amount    = float(data.get('amount', 0))
    user_avg  = float(data.get('user_avg_amt', 80))
    hour      = int(data.get('hour', 12))
    dow       = int(data.get('day_of_week', 1))
    distance  = float(data.get('distance_km', 10))
    gap       = float(data.get('prev_txn_gap', 60))
    card_age  = int(data.get('card_age_days', 365))
    is_foreign= int(data.get('is_foreign', 0))
    merchant  = data.get('merchant_cat', 'retail')

    amount_log       = np.log1p(amount)
    amt_vs_avg_ratio = amount / (user_avg + 1e-6)
    is_large_txn     = int(amount > user_avg * 3)
    is_round_amount  = int(amount % 50 < 1.0)
    is_night         = int(hour < 6 or hour >= 22)
    is_weekend       = int(dow >= 5)
    hour_sin         = np.sin(2 * np.pi * hour / 24)
    hour_cos         = np.cos(2 * np.pi * hour / 24)
    rapid_succession = int(gap < 5)
    gap_log          = np.log1p(gap)
    dist_log         = np.log1p(distance)
    is_far_txn       = int(distance > 100)
    card_age_log     = np.log1p(card_age)
    new_card         = int(card_age < 30)
    merchant_risk    = MERCHANT_RISK_MAP.get(merchant, 1)

    risk_score = (
        is_night * 2 + is_foreign * 3 + is_large_txn * 2 +
        rapid_succession * 3 + is_far_txn * 2 + merchant_risk + new_card * 2
    )

    return [
        amount_log, amt_vs_avg_ratio, is_large_txn, is_round_amount,
        is_night, is_weekend, hour_sin, hour_cos,
        rapid_succession, gap_log, dist_log, is_far_txn,
        card_age_log, new_card, merchant_risk, is_foreign, risk_score
    ]