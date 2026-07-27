# Projeto de Credit Score — Árvore de Decisão (Módulo 21)

Projeto desenvolvido como parte do curso **Profissão: Cientista de Dados (EBAC)**, dando continuidade ao projeto de classificação de score de crédito iniciado no Módulo 17 (tratamento dos dados) e no Módulo 20 (Naive Bayes). Neste módulo, o objetivo é aplicar o algoritmo de **Árvore de Decisão** à mesma base e comparar os resultados com o modelo anterior.

## 🎯 Objetivo

Classificar o **Credit Score** de clientes (baixo, médio ou alto) a partir de variáveis demográficas e financeiras, utilizando um modelo de Árvore de Decisão, e avaliar seu desempenho em comparação ao Naive Bayes aplicado anteriormente.

## 🗂️ Dados

O projeto utiliza as bases já tratadas no Módulo 17 (dados nulos tratados, variáveis categóricas codificadas e classes balanceadas com SMOTE no treino):

| Arquivo | Descrição |
|---|---|
| `X_train.csv` | Variáveis explicativas de treino (balanceadas via SMOTE) |
| `y_train.csv` | Variável alvo de treino (`Credit Score`) |
| `X_test.csv` | Variáveis explicativas de teste (distribuição original, não balanceada) |
| `y_test.csv` | Variável alvo de teste |

**Variáveis explicativas:** Income, Age, Gender, Education, Marital Status, Number of Children, Home Ownership.

## 🛠️ Etapas do projeto

1. **Carregamento e validação das bases** — conferência de shape, colunas e distribuição das classes (treino balanceado vs. teste não balanceado).
2. **Aplicação da Árvore de Decisão** (critério Gini, `random_state=0`) na base de treino completa.
3. **Avaliação no teste** — acurácia, classification report e matriz de confusão.
4. **Visualização da árvore** — plotagem da estrutura, profundidade e regras de decisão.
5. **Análise de importância das features** — identificação das variáveis mais relevantes para o modelo.
6. **Modelo reduzido** — nova árvore treinada apenas com as 2 features mais importantes.
7. **Comparação com Naive Bayes** (Módulo 20) — análise de qual modelo se ajustou melhor aos dados.

## 📊 Principais resultados

- O modelo de Árvore de Decisão atingiu **100% de acurácia** tanto no treino quanto no teste, sem sinais de overfitting.
- A árvore resultante tem **profundidade 5** e **6 folhas**.
- As variáveis **Income** (~60%) e **Age** (~40%) concentram **100% da importância** do modelo — as demais variáveis (Gender, Education, Marital Status, Number of Children, Home Ownership) tiveram importância zero.
- Um modelo treinado apenas com **Income e Age** manteve exatamente o mesmo desempenho do modelo completo, sendo preferível por ser mais simples, interpretável e barato computacionalmente.
- Comparado ao **Naive Bayes** (que teve queda de ~99,6% para ~97% de acurácia entre treino e teste), a Árvore de Decisão se ajustou melhor à base, provavelmente por capturar de forma mais direta os cortes não lineares em Income e Age que definem as classes de score.

## 🧰 Tecnologias utilizadas

- Python
- Pandas / NumPy
- Scikit-learn (`DecisionTreeClassifier`, `GaussianNB`, métricas de avaliação)
- Matplotlib / Seaborn

## 📁 Estrutura do repositório

```
├── Profissao_Cientista_de_Dados_M21_Pratique.ipynb   # Notebook com o desenvolvimento completo
├── X_train.csv
├── X_test.csv
├── y_train.csv
├── y_test.csv
└── README.md
```

## 👤 Autor

Projeto desenvolvido por Yu como parte do curso Profissão: Cientista de Dados — EBAC.
