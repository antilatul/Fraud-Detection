import os, sys, json, datetime
from flask import Flask, request, jsonify, render_template

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.predict import predict_single, predict_batch

app = Flask(__name__)

RESULTS_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                             'models', 'results.json')
_feed = []


def load_results():
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH) as f:
            return json.load(f)
    return {}


@app.route('/')
def index():
    return render_template('index.html', results=load_results())


@app.route('/predict', methods=['POST'])
def predict_endpoint():
    data = request.get_json()
    if not data:
        return jsonify({'error': 'No JSON body'}), 400
    try:
        result = predict_single(data)
        _feed.append({
            'id':          result['transaction_id'],
            'timestamp':   datetime.datetime.now().strftime('%H:%M:%S'),
            'amount':      data.get('amount', 0),
            'merchant':    data.get('merchant_cat', '?'),
            'probability': result['fraud_probability'],
            'prediction':  result['prediction'],
            'risk':        result['risk_level'],
        })
        return jsonify(result), 200
    except FileNotFoundError as e:
        return jsonify({'error': str(e)}), 503
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/batch', methods=['POST'])
def batch_endpoint():
    data = request.get_json()
    txns = data.get('transactions', []) if data else []
    if not txns:
        return jsonify({'error': 'No transactions provided'}), 400
    try:
        results     = predict_batch(txns)
        fraud_count = sum(1 for r in results if r['prediction'] == 'FRAUD')
        return jsonify({
            'results':     results,
            'total':       len(results),
            'fraud_found': fraud_count,
            'fraud_rate':  round(fraud_count / len(results) * 100, 2),
        }), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/health')
def health():
    ready = os.path.exists(
        os.path.join(os.path.dirname(os.path.dirname(__file__)),
                     'models', 'best_model.pkl'))
    return jsonify({'status': 'ok' if ready else 'model_missing',
                    'model_ready': ready, 'version': '1.0.0'})


@app.route('/stats')
def stats():
    r = load_results()
    return jsonify(r) if r else jsonify({'error': 'Run train.py first'}), 404


@app.route('/api/feed')
def api_feed():
    return jsonify({'transactions': _feed[-50:], 'total_seen': len(_feed)})


if __name__ == '__main__':
    print("\n  FraudGuard →  http://localhost:5000\n")
    app.run(debug=True, port=5000)