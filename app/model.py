import numpy as np
import joblib
import json
from tensorflow.keras.models import load_model
import os

class LSTMModel:
    def __init__(self, base_path='artifacts'):

        if not os.path.exists(base_path):
             # Fallback para execução local fora do docker
             base_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'artifacts')

        self.model_path = os.path.join(base_path, 'lstm_model.keras')
        self.scaler_path = os.path.join(base_path, 'scaler.pkl')
        self.meta_path = os.path.join(base_path, 'metadata.json')
        
        self.model = None
        self.scaler = None
        self.metadata = {}
        
        self._load_artifacts()

    def _load_artifacts(self):
        try:
            self.model = load_model(self.model_path)
            self.scaler = joblib.load(self.scaler_path)
            
            # Carrega metadados se existir
            if os.path.exists(self.meta_path):
                with open(self.meta_path, 'r') as f:
                    self.metadata = json.load(f)
            
            print(f"Modelo carregado. Versão: {self.metadata.get('version', 'unknown')}")
        except Exception as e:
            print(f"Erro ao carregar artefatos: {e}")

    def get_metadata(self):
        return self.metadata

    def predict_next_day(self, last_60_days_data):
        if self.model is None:
            raise Exception("Modelo não carregado.")
            
        scaled_data = self.scaler.transform(last_60_days_data.reshape(-1, 1))
        X_input = np.reshape(scaled_data, (1, 60, 1))
        predicted_scaled = self.model.predict(X_input)
        predicted_price = self.scaler.inverse_transform(predicted_scaled)
        return float(predicted_price[0][0])