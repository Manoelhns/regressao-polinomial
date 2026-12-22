import streamlit as st
import requests


# Titulo da Aplicação
st.title("Modelo de Predição de Salário")

# Inputs do Usuário (limitados à faixa dos dados de treino, os mesmos limites da API)
st.write("Quantos meses o profissional está na empresa?")
tempo_na_empresa = st.slider("Meses", min_value=1, max_value=120, value=60, step=1)

st.write("Qual o nível do profissional na empresa?")
nivel_na_empresa = st.slider("Nivel", min_value=1, max_value=10, value=5, step=1)

# Preparar dados para API
input_features = {'tempo_na_empresa': tempo_na_empresa,
                  'nivel_na_empresa': nivel_na_empresa}

# Criar um botão e capturar um evento deste botão para disparar a API
if st.button("Estimar Salário"):
    try:
        # json= converte o dicionário e envia o cabeçalho Content-Type: application/json
        res = requests.post(url="http://127.0.0.1:8000/predict", json=input_features, timeout=10)
    except requests.exceptions.ConnectionError:
        st.error("Não foi possível conectar à API. Verifique se ela está rodando (uvicorn).")
    else:
        if res.status_code == 200:
            salario_em_reais = res.json()['salario_em_reais']
            # Formato brasileiro: ponto no milhar e vírgula nos centavos (ex.: R$ 5.973,28)
            salario_formatado = f'{salario_em_reais:,.2f}'.replace(',', 'X').replace('.', ',').replace('X', '.')
            st.subheader(f'O salário estimado é de R$ {salario_formatado}')
        else:
            st.error(f"Erro na API ({res.status_code}): {res.json()['detail']}")
