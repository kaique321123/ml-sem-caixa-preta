# 📉 Previsão de Churn com Machine Learning do Zero

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Matemática-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Dados-150458?style=for-the-badge&logo=pandas&logoColor=white)
![License](https://img.shields.io/badge/Licença-MIT-green?style=for-the-badge)

> **4 algoritmos clássicos de Machine Learning construídos linha por linha apenas com NumPy**, aplicados ao problema real de **previsão de cancelamento de clientes (Churn)** em uma operadora de telecomunicações.

Nenhuma biblioteca pronta de Machine Learning (`scikit-learn`, `PyTorch`, `TensorFlow`, `XGBoost`) foi utilizada nos modelos, no pré-processamento, no balanceamento ou nas métricas. O objetivo deste projeto é abrir a "caixa-preta" da Inteligência Artificial e mostrar — de forma clara e intuitiva — como esses algoritmos realmente tomam decisões.

---

## 📌 Índice

- [O que é Churn e qual o objetivo?](#-o-que-é-churn-e-qual-o-objetivo)
- [Visão Geral do Pipeline](#-visão-geral-do-pipeline)
- [Como funcionam os algoritmos (sem matemática pesada)](#-como-funcionam-os-algoritmos-sem-matemática-pesada)
- [Entendendo as Métricas de Avaliação](#-entendendo-as-métricas-de-avaliação)
- [Resultados no Dataset Telco Churn](#-resultados-no-dataset-telco-churn)
- [Estrutura do Projeto](#-estrutura-do-projeto)
- [Como Executar no Seu Computador](#-como-executar-no-seu-computador)

---

## 🎯 O que é Churn e qual o objetivo?

No mundo dos negócios, **Churn** é quando um cliente cancela uma assinatura ou deixa de usar um serviço. Para uma empresa, conquistar um cliente novo costuma ser muito mais caro do que manter um cliente atual.

Neste projeto, analisamos dados reais de **7.043 clientes** de telefonia e internet (dataset *Telco Customer Churn* do Kaggle) — incluindo tempo de contrato, valor da fatura, tipo de internet, suporte técnico e forma de pagamento — para responder a uma pergunta prática:

> **Quais clientes têm maior risco de cancelar o serviço nos próximos meses?**

---

## 🔄 Visão Geral do Pipeline

```mermaid
flowchart LR
    A["📄 CSV Bruto\n(7.043 clientes)"] --> B["🧹 Limpeza\nTotalCharges & One-Hot"]
    B --> C["✂️ Divisão 80/20\nTreino e Teste"]
    C --> D["⚖️ Padronização\nStandardScaler (z-score)"]
    D --> E["🤖 4 Modelos do Zero\nLogReg • Árvore • SVM • MLP"]
    E --> F["📊 Avaliação\nAcurácia, Recall, F1, AUC"]
```

1. **Limpeza (`demo_churn.py`)**: Valores vazios em `TotalCharges` (11 clientes recém-chegados com `tenure = 0`) são preenchidos com `0`, e categorias de texto (ex: tipo de contrato) são convertidas em colunas numéricas `0/1` (*one-hot encoding*).
2. **Divisão Treino/Teste (`preprocessing.py`)**: 80% dos dados ficam para o modelo estudar (treino) e 20% ficam guardados para a "prova final" (teste), mantendo a mesma proporção de cancelamentos nos dois grupos (`stratify`, `random_state=42`).
3. **Padronização (`preprocessing.py`)**: Coloca todas as variáveis na mesma escala para que números grandes (como faturas de R\$ 5.000) não esmaguem variáveis pequenas (como 0 ou 1).

---

## 🧠 Como funcionam os algoritmos (sem matemática pesada)

Quer um mergulho ainda mais visual com exemplos passo a passo? Confira o **[Guia Intuitivo dos Algoritmos](docs/EXPLICACAO_ALGORITMOS.md)**.

### 1. Regressão Logística (`logistic_regression.py`) — *"A Balança de Prós e Contras"*
Imagine que cada característica do cliente ganha uma pontuação (um **peso**):
- Ter contrato de 2 anos? **Ponto negativo para o risco** (ajuda a reter).
- Usar fibra óptica ou pagar via boleto eletrônico? **Ponto positivo para o risco**.

O modelo soma todos esses pontos e passa o resultado por uma curva em formato de **"S"** (chamada *sigmoide*), que espreme qualquer número para um valor entre **0% e 100%** (a chance de cancelar). Durante o treino, o modelo olha onde errou e vai ajustando os pesos aos pouquinhos (*Gradiente Descendente*).

### 2. Árvore de Decisão (`decision_tree.py`) — *"O Jogo de Perguntas Sim/Não"*
Funciona exatamente como um fluxograma ou o jogo *"Cara a Cara"*. O algoritmo escolhe a pergunta que melhor separa quem cancela de quem fica:
- *"O cliente está na empresa há menos de X meses?"* → Se **Sim**, vai para um lado; se **Não**, vai para o outro.
- Para escolher a melhor pergunta, ela mede a **Impureza de Gini** — um jeito simples de perguntar: *"Quão misturados estão os grupos?"*. Quanto mais puro o grupo final, melhor a pergunta.

### 3. SVM — Máquina de Vetores de Suporte (`svm.py`) — *"A Rua Mais Larga Possível"*
Imagine desenhar os clientes em um gráfico: de um lado quem fica, do outro quem cancela. A SVM busca traçar uma linha (ou fronteira) separando os dois grupos, mas não qualquer linha: ela quer a fronteira que deixa a **maior faixa de segurança ("rua") possível** entre os casos mais difíceis.
- **`LinearSVMScratch`**: Usa uma fronteira reta, muito rápida para milhares de clientes.
- **`KernelSVMScratch`**: Usa um truque chamado *Kernel RBF* (via algoritmo SMO) para criar fronteiras curvas, ideal para demonstrar casos não-lineares em amostras menores.

### 4. Rede Neural MLP (`neural_network.py`) — *"Uma Equipe em Duas Etapas"*
Inspirada de forma simples em neurônios, nossa rede tem uma **camada oculta** (16 neurônios com ativação *ReLU*) e um **neurônio de saída** (*sigmoide*):
1. Os 16 neurônios intermediários funcionam como analistas júnior: cada um observa combinações diferentes dos dados (ex: *"cliente novo + fatura alta"*).
2. O neurônio final junta a opinião dos 16 analistas e dá a probabilidade final de churn.
3. Quando erra, o erro volta da saída para o início corrigindo cada conexão (*Backpropagation*).

---

## 📏 Entendendo as Métricas de Avaliação

Em problemas de churn, **só olhar a Acurácia engana!** Como cerca de 73,5% dos clientes *não* cancelam, um modelo preguiçoso que chutasse *"ninguém vai cancelar"* acertaria 73,5% das vezes, mas seria inútil para a empresa. Por isso avaliamos 5 métricas (`metrics.py`):

| Métrica | O que responde na prática? | Quando é mais importante? |
|---|---|---|
| **Acurácia** | De todas as previsões, quantas o modelo acertou no geral? | Visão geral (cuidado quando há classes desbalanceadas). |
| **Precisão** | Dos clientes que o modelo alertou que iam cancelar, quantos realmente cancelaram? | Quando ligar para o cliente ou dar desconto custa caro. |
| **Recall (Sensibilidade)** | De todos os clientes que **realmente** cancelaram, quantos conseguimos flagrar? | Quando perder um cliente custa muito mais caro do que um alarme falso. |
| **F1-Score** | Média equilibrada entre Precisão e Recall. | Quando queremos equilíbrio entre não perder clientes e não desperdiçar ações. |
| **AUC-ROC** | Capacidade do modelo de dar notas maiores para quem cancela do que para quem fica (0,5 = chute; 1,0 = perfeito). | Para comparar modelos independentemente do limiar de corte. |

---

## 📊 Resultados no Dataset Telco Churn

Todos os resultados abaixo foram gerados diretamente pelos scripts do repositório (salvos nos arquivos `resultados_*.json`).

### 1. Comparação Principal dos 4 Modelos (`resultados_v3.json`)

| Modelo | Acurácia | Precisão | Recall | F1-Score | AUC-ROC |
|---|---|---|---|---|---|
| **Regressão Logística** | **79,9%** | **64,9%** | 52,9% | 58,3% | **0,842** |
| **Árvore de Decisão** | **79,9%** | 63,7% | **56,7%** | **60,0%** | 0,825 |
| **Rede Neural (MLP)** | 79,6% | 63,7% | 53,5% | 58,1% | 0,837 |
| **SVM Linear** | 79,5% | 63,6% | 53,2% | 57,9% | 0,832 |

> 💡 **Insight:** Os quatro modelos alcançaram desempenho muito próximo (~80% de acurácia e AUC entre 0,825 e 0,842). A **Regressão Logística** teve a melhor ordenação geral (AUC 0,842) e precisão, enquanto a **Árvore de Decisão** capturou mais cancelamentos (Recall 56,7% e F1 60,0%).

| Curvas ROC (4 Modelos) | Comparação de Métricas |
|---|---|
| ![Curvas ROC](results/fig_roc_v2.png) | ![Comparação de Métricas](results/fig_metricas_v2.png) |

**Como ler esses gráficos:**
- **Curvas ROC (esquerda):** quanto mais a curva se aproxima do **canto superior esquerdo**, melhor o modelo consegue separar quem vai cancelar de quem vai ficar (a linha cinza pontilhada representa um chute aleatório). As quatro curvas ficam bem próximas, com leve vantagem para a Regressão Logística.
- **Comparação de Métricas (direita):** mostra lado a lado Acurácia, Precisão, Recall e F1-Score. Note como o **Recall** é a barra mais baixa (~53% a 57%) — isso acontece porque a maioria dos clientes da base não cancela, deixando o modelo conservador (veja como resolvemos isso na seção de Balanceamento abaixo).

---

### 2. O que mais influencia o cancelamento? (`resultados_v2.json`)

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

### 4. Viés vs. Variância: O perigo de "decorar" os dados (`resultados_v2.json` e `resultados_nn_depth.json`)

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
├── 📄 README.md                          # Documentação principal do projeto
├── 📁 docs/
│   └── 📄 EXPLICACAO_ALGORITMOS.md       # Guia visual e didático sem matemática pesada
├── 📁 src/ml_scratch/                    # Pacote com os algoritmos e utilitários do zero
│   ├── __init__.py
│   ├── logistic_regression.py            # Regressão Logística (Gradiente Descendente + L2)
│   ├── decision_tree.py                  # Árvore de Decisão CART (Impureza de Gini)
│   ├── svm.py                            # LinearSVMScratch (Hinge Loss) e KernelSVMScratch (SMO)
│   ├── neural_network.py                 # Rede Neural MLP (ReLU + Sigmoide + Backprop)
│   ├── balancing.py                      # Oversampling aleatório e SMOTE
│   ├── preprocessing.py                  # train_test_split estratificado e StandardScaler
│   ├── metrics.py                        # Acurácia, Precisão, Recall, F1, Matriz de Confusão, ROC/AUC
│   └── data.py                           # Carga, limpeza e avaliação compartilhadas
├── 📁 experiments/                       # Scripts de experimento e benchmarks
│   ├── exemplo_sintetico.py              # Teste rápido em dados sintéticos (não precisa do CSV)
│   ├── demo_churn.py                     # Pipeline completo no dataset Telco Churn
│   ├── gerar_resultados_v3.py            # Comparativo dos 4 modelos + gráficos ROC/métricas
│   ├── gerar_resultados_v2.py            # Importância de variáveis, viés-variância e L2
│   ├── gerar_bias_variance_nn.py         # Viés-variância da Rede Neural
│   ├── experimento_balanceamento.py      # Compara sem balanceamento vs. Oversampling vs. SMOTE
│   ├── experimento_kernel_svm.py         # Benchmark da SVM com kernel RBF
│   └── gerar_resultados.py               # Versão inicial (mantida por histórico)
├── 📁 tests/                             # Suíte de testes automatizados (pytest)
│   ├── test_models.py
│   ├── test_preprocessing.py
│   ├── test_balancing.py
│   └── test_metrics.py
├── 📁 results/                           # Métricas salvas pelos experimentos
│   └── resultados*.json
├── pyproject.toml                        # Configuração do pacote e do pytest
├── requirements.txt                      # Dependências (numpy, pandas, matplotlib)
├── .gitignore                            # Arquivos ignorados pelo Git
└── LICENSE                               # Licença MIT
```

---

## 🚀 Como Executar no Seu Computador

### 1. Clone o repositório e instale as dependências
```bash
git clone https://github.com/SEU-USUARIO/telco-churn-from-scratch.git
cd telco-churn-from-scratch
pip install -r requirements.txt
```

### 2. Rode os testes automatizados e o teste rápido
Para validar todos os módulos e confirmar que os algoritmos estão funcionando:
```bash
pytest
python experiments/exemplo_sintetico.py
```

### 3. Baixe o dataset real e rode os experimentos
1. Baixe o arquivo `WA_Fn-UseC_-Telco-Customer-Churn.csv` no Kaggle:
   [Telco Customer Churn Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
2. Coloque o CSV na pasta raiz do projeto.
3. Execute os scripts na ordem sugerida:
```bash
python experiments/demo_churn.py                 # Pipeline principal no console
python experiments/gerar_resultados_v3.py        # Compara os 4 modelos e gera gráficos ROC/métricas
python experiments/gerar_resultados_v2.py        # Análise de variáveis, árvore e regularização L2
python experiments/gerar_bias_variance_nn.py     # Análise de tamanho da camada oculta da Rede Neural
python experiments/experimento_balanceamento.py  # Testa Oversampling e SMOTE
python experiments/experimento_kernel_svm.py 1000  # Testa SVM RBF em 1.000 clientes (use 99999 para todos)
```

---

## 📜 Licença

Este projeto está sob a licença MIT. Veja o arquivo [LICENSE](LICENSE) para mais detalhes.
