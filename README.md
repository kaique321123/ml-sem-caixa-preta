# 📉 Previsão de Churn com Machine Learning do Zero

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Matemática-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Dados-150458?style=for-the-badge&logo=pandas&logoColor=white)
![License](https://img.shields.io/badge/Licença-MIT-green?style=for-the-badge)

> **4 algoritmos clássicos de Machine Learning construídos linha por linha apenas com NumPy**, aplicados à previsão de cancelamento de clientes (*churn*) de uma operadora de telecomunicações.

Nenhuma biblioteca pronta de ML (`scikit-learn`, `PyTorch`, `TensorFlow`, `XGBoost`) foi usada nos modelos, no pré-processamento, no balanceamento ou nas métricas. O objetivo é abrir a "caixa-preta" da IA.

## 🧭 Por onde começar?

| Eu quero... | Vá para |
|---|---|
| **Entender tudo do zero, sem saber nada** | 👉 [Guia para Iniciantes](docs/GUIA_PARA_INICIANTES.md) |
| Ver como cada algoritmo "pensa" (analogias) | [Explicação dos Algoritmos](docs/EXPLICACAO_ALGORITMOS.md) |
| Ver os números e gráficos | [Resultados](#-resultados) |
| Rodar no meu computador | [Início Rápido](#-início-rápido) |
| Mexer no código | [Estrutura do Projeto](#-estrutura-do-projeto) |

## ⚡ Resumo em 30 segundos

- **Problema:** dos 7.043 clientes (*Telco Customer Churn*, Kaggle), ~26,5% cancelaram. Quem vai sair a seguir?
- **Modelos:** Regressão Logística, Árvore de Decisão, SVM e Rede Neural (MLP), todos feitos à mão.
- **Resultado:** os 4 ficam em ~80% de acurácia e AUC 0,825–0,842, mas só pegam ~53% dos cancelamentos.
- **Descoberta:** balancear o treino (SMOTE/Oversampling) leva o **recall de ~53% para até 85%**, trocando por mais alarmes falsos.
- **Fatores-chave:** tempo de casa (`tenure`), contrato de longo prazo (protege) e fibra óptica (aumenta risco).

## 🎯 O que é Churn?

**Churn** é quando um cliente cancela o serviço. Conquistar um cliente novo costuma custar bem mais do que manter um atual, então a pergunta prática é:

> **Quais clientes têm maior risco de cancelar nos próximos meses?**

## 🔄 Pipeline

```mermaid
flowchart LR
    A["📄 CSV Bruto<br/>(7.043 clientes)"] --> B["🧹 Limpeza<br/>TotalCharges + One-Hot"]
    B --> C["✂️ Divisão 80/20<br/>Treino e Teste"]
    C --> D["⚖️ Padronização<br/>z-score"]
    D --> E["🤖 4 Modelos do Zero<br/>LogReg • Árvore • SVM • MLP"]
    E --> F["📊 Avaliação<br/>Acurácia, Recall, F1, AUC"]
```

| Etapa | Onde | O que faz |
|---|---|---|
| Limpeza | `data.py` | Preenche `TotalCharges` vazio com 0 (11 clientes novos), remove `customerID` e aplica *one-hot encoding*. |
| Divisão | `preprocessing.py` | 80% treino / 20% teste, estratificado (`random_state=42`). |
| Padronização | `preprocessing.py` | `StandardScaler` ajustado só no treino (evita vazamento de dados). |
| Balanceamento (opcional) | `balancing.py` | Oversampling e SMOTE, só no treino. |
| Avaliação | `metrics.py` | Acurácia, Precisão, Recall, F1, ROC/AUC. |

## 🧠 Os 4 modelos

| Modelo | Arquivo | Em uma frase |
|---|---|---|
| Regressão Logística | `logistic_regression.py` | Soma pesos de prós e contras e espreme o resultado numa probabilidade (sigmoide). Aprende por gradiente descendente. |
| Árvore de Decisão | `decision_tree.py` | Jogo de perguntas sim/não, escolhendo cada pergunta pela menor impureza de Gini. |
| SVM | `svm.py` | Traça a "rua mais larga" entre os grupos. Versões linear (rápida) e kernel RBF via SMO (lenta). |
| Rede Neural (MLP) | `neural_network.py` | 16 neurônios ReLU + saída sigmoide, treinados por backpropagation. |

Detalhes e analogias em [docs/EXPLICACAO_ALGORITMOS.md](docs/EXPLICACAO_ALGORITMOS.md).

## 📏 Métricas

Só olhar a **acurácia engana**: ~73,5% dos clientes não cancelam, então "ninguém cancela" já acertaria 73,5%.

| Métrica | Pergunta que responde |
|---|---|
| **Acurácia** | De todas as previsões, quantas acertei? |
| **Precisão** | Dos que alertei como "vai sair", quantos saíram? (importa se agir custa caro) |
| **Recall** | De quem realmente saiu, quantos peguei? (importa se perder cliente custa caro) |
| **F1-Score** | Equilíbrio entre Precisão e Recall. |
| **AUC-ROC** | Capacidade de ordenar quem é mais arriscado (0,5 = chute; 1,0 = perfeito). |

---
## 📊 Resultados

Todos os resultados abaixo foram gerados diretamente pelos scripts do repositório (salvos nos arquivos `resultados_*.json`).

### 1. Comparação Principal dos 4 Modelos (`resultados_comparacao.json`)

| Modelo | Acurácia | Precisão | Recall | F1-Score | AUC-ROC |
|---|---|---|---|---|---|
| **Regressão Logística** | **79,9%** | **64,9%** | 52,9% | 58,3% | **0,842** |
| **Árvore de Decisão** | **79,9%** | 63,7% | **56,7%** | **60,0%** | 0,825 |
| **Rede Neural (MLP)** | 79,6% | 63,7% | 53,5% | 58,1% | 0,837 |
| **SVM Linear** | 79,5% | 63,6% | 53,2% | 57,9% | 0,832 |

> 💡 **Insight:** Os quatro modelos alcançaram desempenho muito próximo (~80% de acurácia e AUC entre 0,825 e 0,842). A **Regressão Logística** teve a melhor ordenação geral (AUC 0,842) e precisão, enquanto a **Árvore de Decisão** capturou mais cancelamentos (Recall 56,7% e F1 60,0%).

| Curvas ROC (4 Modelos) | Comparação de Métricas |
|---|---|
| ![Curvas ROC](results/fig_roc.png) | ![Comparação de Métricas](results/fig_metricas.png) |

**Como ler esses gráficos:**
- **Curvas ROC (esquerda):** quanto mais a curva se aproxima do **canto superior esquerdo**, melhor o modelo consegue separar quem vai cancelar de quem vai ficar (a linha cinza pontilhada representa um chute aleatório). As quatro curvas ficam bem próximas, com leve vantagem para a Regressão Logística.
- **Comparação de Métricas (direita):** mostra lado a lado Acurácia, Precisão, Recall e F1-Score. Note como o **Recall** é a barra mais baixa (~53% a 57%) — isso acontece porque a maioria dos clientes da base não cancela, deixando o modelo conservador (veja como resolvemos isso na seção de Balanceamento abaixo).

---

### 2. O que mais influencia o cancelamento? (`resultados_analise.json`)

Analisando os pesos aprendidos pela Regressão Logística e a importância das variáveis na Árvore de Decisão:

| Fatores que **AUMENTAM** o risco de Churn 📈 | Fatores que **REDUZEM** o risco (Fidelizam) 📉 |
|---|---|
| `TotalCharges` (+0,52) | `tenure` — Tempo como cliente (-1,29) |
| `InternetService_Fiber optic` (+0,42) | `Contract_Two year` — Contrato de 2 anos (-0,65) |
| `PaperlessBilling_Yes` — Fatura digital (+0,18) | `Contract_One year` — Contrato de 1 ano (-0,26) |
| `PaymentMethod_Electronic check` (+0,13) | `TechSupport_Yes` — Suporte técnico (-0,16) |
| `MultipleLines_Yes` (+0,13) | `OnlineSecurity_Yes` — Segurança online (-0,16) |

Na Árvore de Decisão, duas variáveis concentraram **77,1%** de toda a importância das decisões: **`tenure` (44,4%)** e **`InternetService_Fiber optic` (32,7%)**.

---

### 3. O Efeito do Balanceamento: Oversampling vs. SMOTE (`resultados_balanceamento.json`)

Como apenas ~26,5% dos clientes da base cancelaram, testamos duas técnicas implementadas em `balancing.py` (aplicadas **somente no treino**):
- **Oversampling aleatório**: duplica exemplos de clientes que cancelaram até igualar as classes.
- **SMOTE**: cria clientes sintéticos misturando características de clientes parecidos que cancelaram.

| Cenário | Modelo | Acurácia | Precisão | Recall | F1-Score | AUC |
|---|---|---|---|---|---|---|
| **Sem balanceamento** | Regressão Logística | 79,9% | 64,9% | 52,9% | 58,3% | 0,842 |
| **Oversampling** | Regressão Logística | 73,3% | 49,8% | **82,1%** | **62,0%** | 0,842 |
| **SMOTE** | Regressão Logística | 73,7% | 50,3% | **80,5%** | **61,9%** | **0,843** |
| **Sem balanceamento** | Árvore de Decisão | 79,9% | 63,7% | 56,7% | 60,0% | 0,825 |
| **Oversampling** | Árvore de Decisão | 70,8% | 47,3% | **85,0%** | 60,7% | 0,827 |
| **SMOTE** | Árvore de Decisão | 75,7% | 52,9% | **75,9%** | **62,3%** | 0,828 |

> 🎯 **Lição prática:** Balancear os dados fez o **Recall disparar de ~53% para até 85%**! Ou seja, o modelo passa a detectar muito mais clientes prestes a sair, aceitando em troca mais alarmes falsos (queda na Precisão).

---

### 4. Viés vs. Variância: O perigo de "decorar" os dados (`resultados_analise.json` e `resultados_nn_depth.json`)

Quando aumentamos demais a profundidade da Árvore de Decisão:
- **Profundidade 1 (simples demais / *Underfitting*):** 73,5% no treino e 73,5% no teste.
- **Profundidade 6 (equilíbrio ideal):** 80,5% no treino e **79,9% no teste** (melhor resultado!).
- **Profundidade 20 (decorou o treino / *Overfitting*):** 91,1% no treino, mas despenca para **74,2% no teste**.

Na Rede Neural (`resultados_nn_depth.json`), variar a camada oculta de 1 até 128 neurônios manteve o teste estável entre **79,6% e 80,4%**, mostrando boa estabilidade com regularização L2.

| Viés-Variância: Árvore | Regularização L2: LogReg | Viés-Variância: Rede Neural |
|---|---|---|
| ![Viés-Variância Árvore](results/fig_bias_variance_tree.png) | ![Regularização L2](results/fig_regularizacao_logreg.png) | ![Viés-Variância Rede Neural](results/fig_bias_variance_nn.png) |

**Como ler esses gráficos:**
- **Viés-Variância na Árvore (esquerda):** a linha azul (treino) sobe sem parar até 91%, mas a linha laranja (teste) atinge o pico na **profundidade 6** e depois despenca — sinal clássico de que a árvore começou a "decorar" os dados de treino (*overfitting*).
- **Regularização L2 na Regressão Logística (centro):** mesmo aumentando bastante a penalidade $\lambda$ nos pesos, as linhas de treino e teste praticamente não mudam, mostrando que o modelo já é naturalmente estável neste problema.
- **Viés-Variância na Rede Neural (direita):** ao aumentar de 1 para 128 neurônios na camada oculta, o treino sobe um pouco, mas o teste se mantém estável (~80%), sem sofrer com *overfitting* severo.

---

### 5. SVM com Kernel RBF (`resultados_kernel_svm.json`)

Testando o custo computacional do algoritmo SMO ($O(n^2)$) em subamostras do treino e avaliando nos mesmos 1.409 clientes de teste:

| Amostra de Treino | Tempo de Treino | Acurácia | F1-Score | AUC |
|---|---|---|---|---|
| 1.000 clientes | 6,6 s | 78,6% | 56,9% | 0,810 |
| 2.000 clientes | 35,6 s | 79,8% | 57,1% | 0,803 |
| 5.634 clientes (completo) | 444,1 s (~7,4 min) | 80,1% | 57,6% | 0,800 |

---

## 📁 Estrutura do Projeto

```text
telco-churn-from-scratch/
├── 📁 src/ml_scratch/        # O "motor": algoritmos feitos à mão
│   ├── logistic_regression.py
│   ├── decision_tree.py
│   ├── svm.py                # LinearSVMScratch e KernelSVMScratch (SMO)
│   ├── neural_network.py
│   ├── balancing.py          # Oversampling e SMOTE
│   ├── preprocessing.py      # train_test_split e StandardScaler
│   ├── metrics.py            # Métricas, ROC e AUC
│   └── data.py               # Carga, limpeza e avaliação compartilhadas
├── 📁 experiments/           # Scripts que usam o motor
│   ├── exemplo_sintetico.py          # Teste rápido, sem CSV
│   ├── demo_churn.py                 # Pipeline completo no Telco Churn
│   ├── comparar_modelos.py        # Compara os 4 modelos + gráficos ROC/métricas
│   ├── analise_variaveis_overfitting.py        # Importância de variáveis, viés-variância, L2
│   ├── gerar_bias_variance_nn.py     # Tamanho da camada oculta da MLP
│   ├── experimento_balanceamento.py  # Sem balanceamento vs. Oversampling vs. SMOTE
│   ├── experimento_kernel_svm.py     # Benchmark do SVM com kernel RBF
│   └── legacy/gerar_resultados.py    # Versão inicial de 3 modelos (histórico; saída em results/legacy/)
├── 📁 tests/                 # Testes automatizados (pytest)
├── 📁 results/               # JSONs de métricas e figuras (.png); legacy/ = saídas da versão inicial
├── 📁 docs/
│   ├── GUIA_PARA_INICIANTES.md   # Passo a passo completo, sem pré-requisitos
│   └── EXPLICACAO_ALGORITMOS.md  # Analogias dos algoritmos
├── WA_Fn-UseC_-Telco-Customer-Churn.csv  # Dataset (não versionado, ver abaixo)
├── pyproject.toml · requirements.txt · .gitignore · LICENSE
```

---

## 🚀 Início Rápido

### 1. Instale
```bash
git clone https://github.com/SEU-USUARIO/telco-churn-from-scratch.git
cd telco-churn-from-scratch
pip install -r requirements.txt
```

### 2. Valide (não precisa do CSV)
```bash
pytest
python experiments/exemplo_sintetico.py
```

### 3. Dataset real
Baixe `WA_Fn-UseC_-Telco-Customer-Churn.csv` do [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) e coloque na **raiz** do projeto.

### 4. Rode os experimentos
```bash
python experiments/demo_churn.py                   # Pipeline principal no console
python experiments/comparar_modelos.py          # 4 modelos + gráficos ROC/métricas
python experiments/analise_variaveis_overfitting.py          # Variáveis, árvore e L2
python experiments/gerar_bias_variance_nn.py       # Camada oculta da MLP
python experiments/experimento_balanceamento.py    # Oversampling e SMOTE
python experiments/experimento_kernel_svm.py 1000  # SVM RBF em 1.000 clientes (99999 = todos, ~7 min)
```

---

## 📜 Licença

MIT. Veja [LICENSE](LICENSE).