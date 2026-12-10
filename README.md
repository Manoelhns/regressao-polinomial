# 💼 Regressão Polinomial — Previsão de Salário

> 🚧 **Projeto em andamento.** Este README será atualizado com os resultados ao final do projeto.

Modelo de **Regressão Polinomial** que prevê o **salário** de um profissional a partir do **tempo de casa** e do **nível na empresa**. O projeto cobre todo o processo: análise exploratória, **validação cruzada**, comparação entre regressão linear e polinomial com controle de **overfitting**, análise de resíduos e entrega do modelo por uma **API (FastAPI)** consumida por um **app (Streamlit)**.

## 💡 Contexto

A área de RH de uma empresa tem dados de **tempo de casa** e **nível profissional** dos funcionários e quer entender **se esses fatores influenciam o salário atual**. A partir deles, o modelo deve **prever o salário** de um profissional.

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

## 🛠️ Tecnologias

| Finalidade | Bibliotecas |
|---|---|
| Manipulação de dados | Pandas, NumPy |
| Visualização | Matplotlib, Seaborn |
| Modelagem | Scikit-learn (PolynomialFeatures, LinearRegression, KFold) |
| Estatística | SciPy, Pingouin |
| API | FastAPI, Pydantic, Uvicorn |
| App | Streamlit, Requests |
| Ambiente | Jupyter, Pipenv |

## 🚀 Como executar

Pré-requisitos: Python 3.13 e [pipenv](https://pipenv.pypa.io/).

```bash
git clone https://github.com/Manoelhns/regressao-polinomial.git
cd regressao-polinomial
pipenv install
```

Abra [`modelo_salario.ipynb`](modelo_salario.ipynb) no VS Code ou no Jupyter e selecione o kernel do ambiente pipenv.

## 📄 Licença

Distribuído sob a licença MIT. Veja [LICENSE](LICENSE).
