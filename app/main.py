from flask import Flask, request, jsonify
import yfinance as yf
from prometheus_flask_exporter import PrometheusMetrics
from prometheus_client import Gauge
from model import LSTMModel
import os

app = Flask(__name__)
metrics = PrometheusMetrics(app)


price_gauge = Gauge('model_predicted_price', 'Preço previsto pelo modelo', ['symbol'])

# Inicializa Modelo
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(BASE_DIR, 'artifacts')
predictor = LSTMModel(base_path=ARTIFACTS_DIR)

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})


@app.route('/model-info', methods=['GET'])
def model_info():
    """Retorna informações sobre o treinamento do modelo"""
    return jsonify(predictor.get_metadata())

@app.route('/predict', methods=['POST'])
@metrics.summary('predict_latency', 'Latencia da predicao')
def predict():
    data = request.get_json()
    symbol = data.get('symbol', 'WEGE3.SA')
    
    try:
        df = yf.download(symbol, period='6mo', progress=False, auto_adjust=False)
        
        if len(df) < 60:
            return jsonify({'error': 'Dados insuficientes'}), 400
            
        last_60_days = df['Close'].values[-60:]
        prediction = predictor.predict_next_day(last_60_days)
        

        # Registra o preço previsto na métrica do Prometheus
        price_gauge.labels(symbol=symbol).set(prediction)
        
        return jsonify({
            'symbol': symbol,
            'predicted_next_close': prediction,
            'model_version': predictor.get_metadata().get('version')
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)