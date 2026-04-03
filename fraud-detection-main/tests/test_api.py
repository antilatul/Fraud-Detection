import sys, json
try:
    import requests
except ImportError:
    print("pip install requests"); sys.exit(1)

BASE = "http://localhost:5000"

HIGH = {"transaction_id":"TEST_HIGH","amount":4500,"hour":2,"day_of_week":6,
        "merchant_cat":"online","distance_km":600,"prev_txn_gap":2,
        "user_avg_amt":75,"card_age_days":10,"is_foreign":1}

LOW  = {"transaction_id":"TEST_LOW","amount":45,"hour":14,"day_of_week":2,
        "merchant_cat":"grocery","distance_km":3,"prev_txn_gap":500,
        "user_avg_amt":80,"card_age_days":1200,"is_foreign":0}

def test(name, fn):
    try:
        fn(); print(f"  ✓ {name}")
    except requests.exceptions.ConnectionError:
        print(f"  ✗ {name} — Server not running. Start: python dashboard/app.py"); sys.exit(1)
    except AssertionError as e:
        print(f"  ✗ {name} — {e}")

def check_health():
    r = requests.get(f"{BASE}/health")
    assert r.status_code == 200
    print(f"    model_ready={r.json()['model_ready']}")

def check_high_risk():
    r = requests.post(f"{BASE}/predict", json=HIGH)
    assert r.status_code == 200
    d = r.json()
    print(f"    {d['prediction']}  prob={d['fraud_probability']}  risk={d['risk_level']}")
    assert d['fraud_probability'] > 0.5

def check_low_risk():
    r = requests.post(f"{BASE}/predict", json=LOW)
    assert r.status_code == 200
    d = r.json()
    print(f"    {d['prediction']}  prob={d['fraud_probability']}")
    assert d['fraud_probability'] < 0.5

def check_batch():
    r = requests.post(f"{BASE}/batch", json={"transactions":[HIGH, LOW]})
    assert r.status_code == 200
    d = r.json()
    print(f"    total={d['total']}  fraud_found={d['fraud_found']}")
    assert d['total'] == 2

def check_bad_body():
    r = requests.post(f"{BASE}/predict", data="", headers={"Content-Type":"application/json"})
    assert r.status_code == 400

if __name__ == '__main__':
    print("\n=== FraudGuard API Tests ===")
    test("Health check",       check_health)
    test("High-risk fraud",    check_high_risk)
    test("Low-risk legitimate",check_low_risk)
    test("Batch prediction",   check_batch)
    test("Bad body → 400",     check_bad_body)
    print("===========================\n")