# 💼 Regressão Polinomial — Previsão de Salário

Modelo de **Regressão Polinomial** que prevê o **salário** de um profissional a partir do **tempo de casa** e do **nível na empresa**. O projeto cobre todo o processo: análise exploratória, **validação cruzada (K-Fold)**, comparação entre regressão linear e polinomial com controle de **overfitting**, análise de resíduos e entrega do modelo por uma **API (FastAPI)** consumida por um **app web (Streamlit)**.

## 🏆 Resultado

> **O modelo polinomial de grau 4 prevê o salário com erro médio de R$ 54,71 e explica 99,985% da variação salarial (R² = 0,99985)**: um erro **34 vezes menor** que o da regressão linear (R$ 1.886), medido por validação cruzada em 5 pastas.

| Métrica (média das 5 pastas de teste) | Regressão linear | **Polinomial grau 4** | O que significa |
|---|---|---|---|
| **RMSE** | R$ 1.886,45 | **R$ 54,71** | Erro típico da previsão: ~1,7% do salário mediano (R$ 3.238) |
| **R²** | 0,826 | **0,99985** | O modelo explica praticamente toda a variação dos salários |
| **Diferença treino × teste** | 0,19% | **2,58%** | Sem overfitting: o modelo se comporta igual em dados que não viu |
| **Salários previstos negativos** | 139 (14%) | **0** | A reta chegava a prever −R$ 2.499 para funcionários novos |

![Regressão linear × polinomial sobre os dados reais](images/linear_vs_polinomial.png)

## 💡 Contexto

A área de RH de uma empresa tem dados de **tempo de casa** e **nível profissional** dos funcionários e quer entender **se esses fatores influenciam o salário atual**. A partir deles, o modelo deve **prever o salário** de um profissional.

## 🔍 Principais descobertas

**1. O salário cresce cada vez mais rápido com o tempo de casa.** Agrupando o tempo em faixas de 10 meses, o salário mediano sobe de R$ 919 (1–10 meses) para R$ 16.145 (111–120 meses), mas o **aumento entre faixas** cresce de +R$ 222 para +R$ 4.036. Em uma relação linear, esses degraus seriam iguais. A correlação confirma: Spearman de **0,996** (relação quase perfeitamente crescente) contra Pearson de **0,908** (que mede só o ajuste a uma reta). É por isso que o modelo precisa de termos polinomiais (tempo², tempo³, tempo⁴).

**2. O nível influencia o salário, mas o efeito estava escondido.** Isoladamente, a correlação entre nível e salário é **−0,01**, como se não houvesse relação. Mas, mantendo o tempo de casa fixo, **cada nível a mais soma cerca de R$ 47 ao salário**. O efeito é pequeno perto do tempo de casa (que move o salário em milhares de reais), por isso não aparecia na correlação.

| Tempo de casa | Nível 1 | Nível 5 | Nível 10 |
|---|---|---|---|
| 80 meses | R$ 5.549 | R$ 5.746 | R$ 5.973 |

**Resposta à pergunta do RH:** os dois fatores influenciam o salário. O **tempo de casa** é o fator dominante e tem efeito **acelerado** (quase como juros compostos, +20% a +37% a cada 10 meses). O **nível** tem efeito real, porém pequeno: cerca de +R$ 424 entre o nível 1 e o 10.

> ⚠️ Essas conclusões valem **para este dataset**, que tem características de dados sintéticos (um R² de 0,9998 é raro em dados reais de salário).

## 📊 Dataset

Arquivo: [`datasets/dataset_salario.csv`](datasets/dataset_salario.csv) — 1.000 profissionais, sem valores ausentes.

| Coluna | Tipo | Valores |
|---|---|---|
| `tempo_na_empresa` | Numérica | 1 a 120 meses |
| `nivel_na_empresa` | Numérica ordinal | 1 a 10 |
| `salario_em_reais` | Numérica (**alvo**) | R$ 538 a R$ 18.923 |

## 🧠 Etapas do projeto

```
Carregar dados → EDA → Validação cruzada → Treinar (linear × polinomial) → Validar (métricas, overfitting, resíduos) → Salvar → API (FastAPI) → App (Streamlit)
```

### 1. Análise exploratória
- **Outliers mantidos por conhecimento de domínio:** o boxplot (critério IQR) marca 33 salários acima de R$ 16.285, mas todos são de profissionais com 116 a 120 meses de casa, os mais antigos da empresa. Não são erros, e removê-los impediria o modelo de aprender o fim da curva.
- **Relação não linear:** o scatterplot mostra uma curva convexa entre tempo e salário; o **bucketing** (faixas de 10 meses) mede os degraus crescentes e mostra que a dispersão do salário também cresce com o tempo (IQR de R$ 290 para R$ 2.477).
- **Sem multicolinearidade:** tempo e nível são independentes (correlação de −0,08).

### 2. Validação cruzada e modelo linear (baseline)
- **K-Fold com 5 pastas** (`shuffle=True`, `random_state=51`): cada profissional é testado exatamente uma vez, e as métricas são a média das 5 rodadas. Um único split treino/teste variaria o RMSE em até R$ 300 só pela sorte do sorteio.
- **Pipeline do scikit-learn:** `StandardScaler` → `LinearRegression`, ajustado dentro de cada pasta para evitar vazamento de dados.
- **Diagnóstico: underfitting.** Treino e teste erram igual (sem overfitting), mas o erro é alto: a reta não acompanha a curva. Os resíduos formam um **"U"** e os 4 testes de normalidade rejeitam H₀ (Shapiro-Wilk p = 7 × 10⁻²⁶).

### 3. Regressão polinomial e escolha do grau
- **Pipeline:** `StandardScaler` → `PolynomialFeatures` → `LinearRegression`. O scaler vem antes das potências para evitar multicolinearidade entre tempo, tempo² e tempo³ (correlação de 0,97 sem centralizar, ~0 com).
- **Graus de 1 a 10 testados no K-Fold**, comparando o RMSE de treino e de teste:

![RMSE de treino e teste por grau do polinômio](images/rmse_por_grau.png)

| Grau | Features | RMSE treino | RMSE teste | Dif. % | Diagnóstico |
|---|---|---|---|---|---|
| 1 | 2 | 1.882,83 | 1.886,45 | 0,19% | Underfitting |
| 3 | 9 | 128,95 | 131,96 | 2,33% | Underfitting |
| **4** | **14** | **53,33** | **54,71** | **2,58%** | **Escolhido** |
| 5 | 20 | 48,47 | 49,88 | 2,92% | Ganho pequeno |
| 6 | 27 | 47,93 | 49,71 | 3,72% | Menor erro de teste |
| 10 | 65 | 46,60 | 51,53 | 10,58% | Overfitting |

- **Grau 4 escolhido por parcimônia:** é o "cotovelo" da curva, o último grau com ganho expressivo no erro de teste. Os graus 5 e 6 reduzem o erro em menos de R$ 5 com 6 a 13 features a mais; a partir do grau 7, o erro de treino continua caindo enquanto o de teste sobe (overfitting).

### 4. Validação dos resíduos (grau 4)

| Premissa | Verificação | Modelo linear | Polinomial grau 4 |
|---|---|---|---|
| **Linearidade** | Resíduos × previstos | ❌ Padrão em "U" | ✅ Nuvem aleatória em torno do zero |
| **Normalidade** | QQ plot, Shapiro-Wilk, KS, Lilliefors, Anderson-Darling | ❌ Os 4 testes rejeitam | ✅ Nenhum rejeita (Shapiro p = 0,685; KS p = 0,991) |
| **Homocedasticidade** | Goldfeld-Quandt | ❌ Erro cresce até 9 vezes | ⚠️ Leve: F = 1,23, p = 0,0095 |

**Interpretação:** os erros do modelo de grau 4 são aleatórios, sem viés e normais. A variância do erro é ~23% maior para salários altos (desvio de ~R$ 61 contra R$ 46 a R$ 57 nas demais faixas), uma heterocedasticidade leve e coerente com a EDA.

### 5. Modelo final, API e app
- O modelo de grau 4 foi **retreinado com os 1.000 registros** (o K-Fold serviu para avaliar e escolher o grau) e o **Pipeline completo** foi salvo em [`modelo_salario.pkl`](modelo_salario.pkl) com `joblib`.
- **API em FastAPI** ([`api_modelo_salario.py`](api_modelo_salario.py)): endpoint `POST /predict` que recebe tempo e nível e devolve o salário previsto. O **Pydantic valida as entradas** (tempo de 1 a 120 meses, nível de 1 a 10): fora da faixa de treino o polinômio extrapola sem controle (200 meses → R$ 132.880), então a API recusa a requisição com erro 422.
- **App em Streamlit** ([`app_streamlit_salario.py`](app_streamlit_salario.py)): sliders para tempo e nível, que chamam a API e exibem o salário estimado, com mensagens de erro claras se a API estiver fora do ar.

## 🔮 Próximos passos

- **Transformação log do salário:** o salário cresce de forma quase percentual com o tempo. Uma regressão sobre `log(salário)` poderia capturar a curva com menos features, extrapolar de forma mais estável e tratar a heterocedasticidade leve.
- **Conjunto de teste separado:** reservar uma parte dos dados que não participe da escolha do grau, para uma estimativa final totalmente independente.
- **Refatorar o treino em uma função** `treinar_avaliar(grau)`, eliminando a duplicação entre o experimento e o modelo final.
- **Testes automatizados da API** (pytest + `TestClient`) para os casos válidos e os limites de entrada.
- **Deploy:** publicar a API (ex.: Render) e o app (ex.: Streamlit Community Cloud), com Docker.

## 🛠️ Tecnologias

| Finalidade | Bibliotecas |
|---|---|
| Manipulação de dados | Pandas, NumPy |
| Visualização | Matplotlib, Seaborn |
| Modelagem | Scikit-learn (Pipeline, ColumnTransformer, PolynomialFeatures, LinearRegression, KFold) |
| Estatística | SciPy, Statsmodels, Pingouin |
| API | FastAPI, Pydantic, Uvicorn |
| App | Streamlit, Requests |
| Persistência do modelo | Joblib |
| Ambiente | Jupyter, Pipenv |

## 🚀 Como executar

Pré-requisitos: Python 3.13 e [pipenv](https://pipenv.pypa.io/).

```bash
git clone https://github.com/Manoelhns/regressao-polinomial.git
cd regressao-polinomial
pipenv install
```

- **Análise e treino:** abra [`modelo_salario.ipynb`](modelo_salario.ipynb) no VS Code ou no Jupyter e selecione o kernel do ambiente pipenv.
- **API:** em um terminal, rode o comando abaixo. A documentação interativa (Swagger) fica em `http://127.0.0.1:8000/docs`.
  ```bash
  pipenv run uvicorn api_modelo_salario:app --reload
  ```
- **App:** com a API rodando, abra **outro** terminal e rode o comando abaixo. O app abre em `http://localhost:8501`.
  ```bash
  pipenv run streamlit run app_streamlit_salario.py
  ```

Exemplo de chamada à API:

```bash
curl -X POST http://127.0.0.1:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"tempo_na_empresa": 80, "nivel_na_empresa": 10}'
# {"salario_em_reais": 5973.28}
```

Exemplo de uso do modelo salvo em Python:

```python
import joblib
import pandas as pd

modelo = joblib.load('modelo_salario.pkl')
profissional = pd.DataFrame([{'tempo_na_empresa': 80, 'nivel_na_empresa': 10}])
modelo.predict(profissional)   # array([5973.28])
```

## 📁 Estrutura

```
.
├── datasets/
│   └── dataset_salario.csv      # dados dos profissionais
├── images/                      # gráficos usados neste README
├── modelo_salario.ipynb         # EDA, validação cruzada, treino, escolha do grau e resíduos
├── modelo_salario.pkl           # Pipeline treinado (scaler + features polinomiais + regressão)
├── api_modelo_salario.py        # API FastAPI (POST /predict)
├── app_streamlit_salario.py     # interface Streamlit que consome a API
├── Pipfile
├── Pipfile.lock
├── LICENSE
└── README.md
```

## 📄 Licença

Distribuído sob a licença MIT. Veja [LICENSE](LICENSE).
