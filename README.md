# Classificação de Credit Score com Árvore de Decisão

Projeto de Machine Learning que classifica o **Credit Score** de clientes (baixo, médio ou alto) a partir de variáveis demográficas e financeiras, usando uma **Árvore de Decisão**, e compara o resultado com um modelo **Naive Bayes** treinado sobre a mesma base.

## Destaques

- Pipeline completo: validação de dados → EDA → modelagem → avaliação → interpretação → validação de robustez → comparação de modelos.
- **100% de acurácia** no teste, confirmada por **validação cruzada estratificada (5-fold)** e por uma busca de hiperparâmetros (`GridSearchCV`) — não é só o resultado de um split favorável.
- Análise de importância de features mostrando que **Income (~60%)** e **Age (~40%)** concentram 100% do poder preditivo do modelo; um modelo simplificado com apenas essas duas variáveis mantém o mesmo desempenho.
- Discussão explícita de limitações (base pequena, possivelmente sintética) e de próximos passos para validar o modelo em produção — não apenas os números "bonitos".
- Comparação lado a lado com Naive Bayes, com interpretação de por que a árvore se ajustou melhor.

## Dados

Bases já pré-processadas (nulos tratados, variáveis categóricas codificadas, classes balanceadas com SMOTE no treino):

| Arquivo | Descrição |
|---|---|
| `X_train.csv` | 270 registros — variáveis explicativas de treino (balanceadas via SMOTE) |
| `y_train.csv` | Variável alvo de treino (`Credit Score`) |
| `X_test.csv` | 33 registros — variáveis explicativas de teste (distribuição original) |
| `y_test.csv` | Variável alvo de teste |

**Variáveis explicativas:** Income, Age, Gender, Education, Marital Status, Number of Children, Home Ownership.

## Estrutura do notebook

1. Carregamento e validação dos dados
2. Análise exploratória (correlação, boxplots por classe)
3. Modelagem — Árvore de Decisão (baseline)
4. Avaliação no conjunto de teste (acurácia, classification report, matriz de confusão)
5. Visualização da árvore e regras de decisão
6. Importância das features
7. Validação de robustez — cross-validation e `GridSearchCV`
8. Modelo simplificado (Income + Age)
9. Comparação com Naive Bayes
10. Conclusões, limitações e próximos passos

## Principais resultados

- Árvore de Decisão: **100%** de acurácia em treino e teste; validação cruzada de 5 folds em **98,9% ± 0,9%**.
- Naive Bayes: 99,6% de acurácia no treino caindo para **96,97%** no teste.
- Árvore de profundidade 5 e 6 folhas, com regras interpretáveis (ex.: `Income ≤ 38.750` → score baixo).
- Modelo reduzido (apenas Income e Age) mantém 100% de acurácia — recomendado por ser mais simples, barato e interpretável.

## Como executar

```bash
pip install -r requirements.txt
jupyter notebook Credit_Score_Decision_Tree.ipynb
```

## Tecnologias utilizadas

- Python, Pandas, NumPy
- Scikit-learn (`DecisionTreeClassifier`, `GaussianNB`, `GridSearchCV`, `StratifiedKFold`, métricas de avaliação)
- Matplotlib, Seaborn

## Estrutura do repositório

```
├── Credit_Score_Decision_Tree.ipynb   # Notebook com o desenvolvimento completo
├── X_train.csv
├── X_test.csv
├── y_train.csv
├── y_test.csv
├── requirements.txt
└── README.md
```

## Autor

Desenvolvido por **Talita Luci** — [GitHub](https://github.com/TalitaLuci)
