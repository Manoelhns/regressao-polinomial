from pathlib import Path

from fastapi import FastAPI
import uvicorn
from pydantic import BaseModel, Field
import joblib
import pandas as pd

# Criar uma instância no FastAPI
app = FastAPI(
    title='API - Previsão de Salário',
    description='Prevê o salário a partir do tempo de casa e do nível na empresa (Regressão Polinomial de grau 4)'
)

# Criar uma classe com os dados de entrada que virão no request body com os tipos esperados
# Os limites (ge = maior ou igual, le = menor ou igual) restringem a entrada à faixa dos dados
# de treino: fora dela, o polinômio extrapola (ex.: 200 meses -> R$ 132 mil)
class request_body(BaseModel):
    tempo_na_empresa: int = Field(ge=1, le=120, description='Tempo de casa em meses (1 a 120)')
    nivel_na_empresa: int = Field(ge=1, le=10, description='Nível na empresa (1 a 10)')

# Carregar modelo para realizar a predição
# Caminho relativo à pasta deste arquivo, e não à pasta de onde o uvicorn foi executado
modelo_poly = joblib.load(Path(__file__).parent / 'modelo_salario.pkl')

# Rota raiz: evita o 404 ao abrir http://127.0.0.1:8000/ e indica onde testar
@app.get('/')
def raiz():
    return {'mensagem': 'API de previsão de salário. Acesse /docs para testar.'}

@app.post('/predict')
def predict(data: request_body):

    input_features = {
        'tempo_na_empresa': data.tempo_na_empresa,
        'nivel_na_empresa': data.nivel_na_empresa
    }

    pred_df = pd.DataFrame(input_features, index=[1])

    y_pred = modelo_poly.predict(pred_df)[0].astype(float)

    return {'salario_em_reais': round(y_pred.tolist(), 2)}

# Permite rodar com "python api_modelo_salario.py", além de "uvicorn api_modelo_salario:app"
if __name__ == '__main__':
    uvicorn.run(app, host='127.0.0.1', port=8000)
