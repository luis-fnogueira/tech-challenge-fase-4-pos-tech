import numpy as np
import warnings
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input


def test_model_structure():
    """Testa se o modelo tem o formato de saída correto"""
    model = Sequential()
    
    model.add(Input(shape=(60, 1)))
    model.add(LSTM(units=50))
    model.add(Dense(1))
    
    dummy_input = np.random.random((1, 60, 1))
    
    prediction = model.predict(dummy_input)
    
    # A saída deve ser 1 valor (preço)
    assert prediction.shape == (1, 1)

def test_data_shape():
    """Testa se a criação de sequências funciona"""
    data = np.arange(100)
    lookback = 10
    
    X = []
    for i in range(len(data) - lookback):
        X.append(data[i:i+lookback])
    X = np.array(X)
    
    # Se temos 100 dados e lookback 10, teremos 90 sequências de treino
    assert X.shape == (90, 10)