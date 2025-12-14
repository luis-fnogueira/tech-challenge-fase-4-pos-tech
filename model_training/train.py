import yfinance as yf
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
import os
import json
from datetime import datetime

def train_model():
    SYMBOL = 'WEGE3.SA'
    START_DATE = '2020-01-01'
    END_DATE = '2024-12-01'
    LOOKBACK = 60

    print(f"Baixando dados para {SYMBOL}...")
    df = yf.download(SYMBOL, start=START_DATE, end=END_DATE, auto_adjust=False)
    dataset = df[['Close']].values
    
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(dataset)
    
    train_size = int(len(scaled_data) * 0.8)
    train_data = scaled_data[:train_size]
    test_data = scaled_data[train_size - LOOKBACK:]
    
    X_train, y_train = create_sequences(train_data, LOOKBACK)
    X_test, y_test = create_sequences(test_data, LOOKBACK)
    
    X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))
    X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

    # Modelo
    model = Sequential()
    model.add(Input(shape=(X_train.shape[1], 1))) 
    model.add(LSTM(units=50, return_sequences=True))
    model.add(LSTM(units=50))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mean_squared_error')
    
    print("Iniciando treinamento...")
    model.fit(X_train, y_train, epochs=20, batch_size=32, verbose=1)
    
    # Avaliação
    predictions = model.predict(X_test)
    predictions = scaler.inverse_transform(predictions)
    y_test_real = scaler.inverse_transform(y_test)
    
    mae = mean_absolute_error(y_test_real, predictions)
    rmse = np.sqrt(mean_squared_error(y_test_real, predictions))
    
    print(f"Avaliação -> MAE: {mae:.2f}, RMSE: {rmse:.2f}")
    
    # Salvar artefatos
    base_dir = os.path.dirname(os.path.abspath(__file__))
    artifacts_dir = os.path.join(base_dir, '..', 'app', 'artifacts')
    os.makedirs(artifacts_dir, exist_ok=True)
    

    model.save(os.path.join(artifacts_dir, 'lstm_model.keras'))
    joblib.dump(scaler, os.path.join(artifacts_dir, 'scaler.pkl'))
    
    # Salvar metadados
    metadata = {
        "train_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "symbol": SYMBOL,
        "metrics": {
            "mae": float(mae),
            "rmse": float(rmse)
        },
        "parameters": {
            "lookback": LOOKBACK,
            "epochs": 20
        },
        "version": "v1.0.0"
    }
    
    with open(os.path.join(artifacts_dir, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=4)
        
    print("Artefatos e metadados salvos com sucesso!")


if __name__ == "__main__":
    def get_data(): 
        return yf.download('WEGE3.SA', start='2020-01-01', end='2024-12-01', auto_adjust=False)[['Close']]
    def create_sequences(data, lookback):
        X, y = [], []
        for i in range(len(data) - lookback):
            X.append(data[i:i+lookback])
            y.append(data[i+lookback])
        return np.array(X), np.array(y)
    train_model()