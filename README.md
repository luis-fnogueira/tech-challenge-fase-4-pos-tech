# Tech Challenge Fase 4 - Machine Learning Engineering

Projeto de Machine Learning Engineering focado na previsão de preços de ações (WEG S.A.) utilizando redes neurais LSTM, containerização e monitoramento contínuo.

## Sobre o Projeto

Este projeto implementa uma pipeline completa de MLOps para atender aos requisitos do Tech Challenge da Fase 4. O sistema é composto por:

1.  **Coleta de Dados:** Integração automática com Yahoo Finance (`yfinance`).
2.  **Modelagem:** Rede Neural Recorrente (LSTM) construída com TensorFlow/Keras para séries temporais.
3.  **Deploy:** API RESTful desenvolvida com Flask.
4.  **Containerização:** Docker e Docker Compose para orquestração e fácil replicação.
5.  **Observabilidade:** Monitoramento de métricas de sistema (latência, tráfego) e de negócio (valor predito) via Prometheus e Grafana.

## Arquitetura

O projeto é modularizado em três serviços principais orquestrados via Docker Compose:

* **API (Flask):** Expõe o modelo preditivo e seus metadados.
* **Prometheus:** Coleta métricas da API a cada 5 segundos.
* **Grafana:** Visualiza a saúde do sistema e o valor predito em tempo real (Dashboards provisionados via código).

## Como Executar

### Pré-requisitos
* Docker e Docker Compose instalados.
* Python 3.9+ (apenas se desejar executar o treinamento fora do Docker).

### Passo 1: Treinamento do Modelo
Antes de subir a API, é necessário gerar o modelo (`.keras`) e os artefatos de escala, além do arquivo de metadados.

```bash
# 1. Crie um ambiente virtual (opcional) e instale as dependências
pip install -r model_training/requirements.txt

# 2. Execute o script de treinamento
python model_training/train.py
````

O que isso faz: 
Baixa os dados históricos da WEGE3, treina a LSTM, avalia o erro (MAE/RMSE) e salva os arquivos na pasta `app/artifacts`.

Passo 2: Subir a Aplicação

Com os artefatos gerados, inicie os containers:
```bash
docker-compose up --build
```

Uso da API
A API estará disponível em http://localhost:5001.

### 1. Verificar Saúde (GET /health)

Verifica se a API está online.

```bash
curl http://localhost:5001/health
```
### 2. Informações do Modelo (GET /model-info)

Retorna a versão do modelo, data de treinamento e métricas de performance (MAE/RMSE) obtidas durante o treino.

```bash
curl http://localhost:5001/model-info
```
### 3. Fazer Previsão (POST /predict)

Recebe o ticker da ação e retorna a previsão para o próximo dia útil, baseada nos últimos 60 dias de fechamento.

```bash
curl -X POST http://localhost:5001/predict \
     -H "Content-Type: application/json" \
     -d '{"symbol": "WEGE3.SA"}'
````
Monitoramento (Grafana)
O dashboard é provisionado automaticamente (Infrastructure as Code).

### 4. Visualizar gráficos

Acesse: `http://localhost:3000`

* Login: admin / Senha: admin

* Vá em Dashboards > Tech Challenge Dashboard
 
* Métricas Disponíveis:
 
* Throughput: Quantidade de requisições por segundo.
 
* Latência: Tempo médio de resposta da API.
 
* Valor Predito (R$): Métrica de negócio indicando o preço de saída do modelo em tempo real.

### 5. Testes Unitários
Para garantir a qualidade do código e a estrutura correta dos dados de entrada/saída:

```bash
pip install pytest tensorflow
pytest tests/
```

### Estrutura de Pastas e fluxograma 

![fluxograma](fluxograma.png)


```
├── app/                  # Código da API e Wrapper do Modelo
│   ├── artifacts/        # Onde o modelo .keras e .json são salvos
│   ├── main.py           # Rotas da API Flask
│   ├── model.py          # Classe Wrapper para carregar a LSTM
│   └── requirements.txt  # Deps da API
├── model_training/       # Scripts de ML
│   ├── train.py          # Script de coleta e treinamento
│   └── requirements.txt  # Deps de treinamento
├── grafana/              # Configurações de Provisionamento (IaC)
├── tests/                # Testes Unitários com Pytest
├── docker-compose.yml    # Orquestração dos containers
└── README.md             # Documentação
```
