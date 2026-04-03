import numpy as np
import pandas as pd
import os

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


def generate_transactions(n=10_000, save=True):
    n_fraud = int(n * 0.02)
    n_legit = n - n_fraud

    legit_df = _make_legitimate(n_legit)
    fraud_df = _make_fraudulent(n_fraud)

    df = pd.concat([legit_df, fraud_df], ignore_index=True)
    df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    df['transaction_id'] = [f'TXN{str(i).zfill(6)}' for i in range(len(df))]
    df['timestamp'] = pd.date_range('2024-01-01', periods=len(df), freq='2min')

    if save:
        os.makedirs('data', exist_ok=True)
        df.to_csv('data/transactions.csv', index=False)
        print(f"✓ Dataset saved → data/transactions.csv")
        print(f"  Total: {len(df):,} | Fraud: {n_fraud:,} | Legit: {n_legit:,}")
    return df


def _make_legitimate(size):
    hw = np.array([1,1,1,1,1,1,2,3,5,5,5,5,6,6,6,6,5,5,5,5,3,2,1,1], dtype=float)
    hw /= hw.sum()
    hours = np.random.choice(np.arange(24), p=hw, size=size)
    return pd.DataFrame({
        'amount':        np.abs(np.random.lognormal(3.5, 1.2, size)),
        'hour':          hours,
        'day_of_week':   np.random.randint(0, 7, size),
        'merchant_cat':  np.random.choice(
                            ['grocery','retail','dining','gas','travel','online','atm'],
                            p=[0.25,0.20,0.18,0.12,0.08,0.12,0.05], size=size),
        'distance_km':   np.abs(np.random.exponential(15, size)),
        'prev_txn_gap':  np.abs(np.random.exponential(240, size)),
        'user_avg_amt':  np.abs(np.random.normal(80, 40, size)),
        'card_age_days': np.random.randint(30, 3650, size),
        'is_foreign':    np.random.binomial(1, 0.05, size),
        'is_fraud':      np.zeros(size, dtype=int),
    })


def _make_fraudulent(size):
    hw = np.array([4,4,4,4,4,4,3,3,2,2,2,2,2,2,2,2,2,2,2,2,3,3,4,4], dtype=float)
    hw /= hw.sum()
    hours = np.random.choice(np.arange(24), p=hw, size=size)
    return pd.DataFrame({
        'amount':        np.abs(np.random.lognormal(5.0, 1.8, size)),
        'hour':          hours,
        'day_of_week':   np.random.randint(0, 7, size),
        'merchant_cat':  np.random.choice(
                            ['grocery','retail','dining','gas','travel','online','atm'],
                            p=[0.05,0.10,0.05,0.05,0.15,0.40,0.20], size=size),
        'distance_km':   np.abs(np.random.exponential(80, size)),
        'prev_txn_gap':  np.abs(np.random.exponential(30, size)),
        'user_avg_amt':  np.abs(np.random.normal(80, 40, size)),
        'card_age_days': np.random.randint(1, 365, size),
        'is_foreign':    np.random.binomial(1, 0.45, size),
        'is_fraud':      np.ones(size, dtype=int),
    })


if __name__ == '__main__':
    df = generate_transactions(10_000)
    print(df['is_fraud'].value_counts())