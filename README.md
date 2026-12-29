# Detecção de Anomalias em Transações

Projeto do módulo 7 do bootcamp **Santander Dados com Python e IA** (DIO): detecção de fraude em transações de cartão de crédito com notebook Python.

## O problema
A base real `creditcard.csv` tem 284.807 transações e só 492 fraudes (**0,17%**). Com esse desbalanceamento, acurácia engana — prever "normal" sempre acerta 99,8% e não encontra fraude nenhuma. Por isso a avaliação é pela classe de fraude: **recall** (fraudes reais encontradas), **precisão** (marcadas que eram fraude) e **F1**.

## Preparação
- Dataset lido pelo link oficial (não incluído no repositório): https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
- `Amount` transformado com `log1p`; padronização com `StandardScaler`
- Separação treino/teste 80/20 com `stratify` (98 fraudes no teste)

## Modelos e resultados (classe fraude, teste)
| Modelo | Precisão | Recall | F1 | ROC-AUC | AP |
|---|---|---|---|---|---|
| Regressão Logística | 0,06 | 0,92 | 0,11 | 0,971 | 0,711 |
| Random Forest (`class_weight='balanced'`) | 0,91 | 0,79 | 0,84 | 0,957 | 0,863 |
| XGBoost (`scale_pos_weight`) | 0,87 | 0,83 | 0,85 | 0,973 | 0,879 |

A regressão logística encontra quase toda fraude, mas com precisão de 6% (alarme falso demais). Random Forest e XGBoost equilibram melhor; o XGBoost tem o melhor F1 e a melhor curva precisão-recall.

## Limiar e explicabilidade
No Pipeline (padronização + Random Forest), baixar o limiar de 0,5 para **0,3** sobe o recall de 0,796 para 0,847 e derruba a precisão de 0,897 para 0,830 — troca consciente: menos fraude escapando, mais falso positivo para revisar. `GridSearchCV` pelo recall escolheu `max_depth=10, n_estimators=100` (recall CV 0,810).
Importância das variáveis e SHAP apontam **V14, V10, V4, V12 e V17** como as que mais pesam na decisão (variáveis anonimizadas por PCA).

## O que mudei em relação ao caminho da Expert
Mesmo pipeline do enunciado, com ajustes práticos: Random Forest com 100 árvores e busca de hiperparâmetros enxuta (2 folds) para o notebook rodar inteiro em máquina modesta, e comparação explícita dos três modelos na mesma tabela de métricas da classe de fraude.

## Como rodar
Abrir `deteccao-anomalias-transacoes.ipynb` (Jupyter/Colab) e executar do início ao fim. Dependências: pandas, numpy, matplotlib, scikit-learn, xgboost, shap.
