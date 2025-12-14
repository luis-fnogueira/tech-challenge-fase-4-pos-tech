# Usamos python 3.9 ou 3.10 que são estáveis para TF
FROM python:3.9-slim

# Evita que o python faça buffer de log (bom para ver logs no docker)
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Instala as dependências
COPY app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copia o código
COPY app/ .

# Expõe a porta
EXPOSE 5000

CMD ["python", "main.py"]