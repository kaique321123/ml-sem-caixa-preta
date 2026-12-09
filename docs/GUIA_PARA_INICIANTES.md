# 🧸 Guia Para Iniciantes: o que foi feito neste projeto, passo a passo

> Este guia assume que você **não sabe nada** de programação ou Inteligência Artificial. Cada termo difícil é explicado na hora em que aparece. Se algo parecer óbvio demais, ótimo: era a intenção.

## Índice

1. [Qual problema estamos resolvendo?](#1-qual-problema-estamos-resolvendo)
2. [Ideia geral do projeto em 1 minuto](#2-ideia-geral-do-projeto-em-1-minuto)
3. [Mini-dicionário](#3-mini-dicionário)
4. [O mapa da pasta](#4-o-mapa-da-pasta-o-que-é-cada-arquivo)
5. [Passo 1: Os dados](#passo-1--os-dados-a-planilha)
6. [Passo 2: Limpar e traduzir os dados](#passo-2--limpar-e-traduzir-os-dados)
7. [Passo 3: Separar treino e teste](#passo-3--separar-treino-e-teste)
8. [Passo 4: Padronizar a escala](#passo-4--padronizar-a-escala)
9. [Passo 5: Os 4 "cérebros"](#passo-5--os-4-cérebros-os-modelos)
10. [Passo 6: Como saber se acertou? As métricas](#passo-6--como-saber-se-o-modelo-é-bom-as-métricas)
11. [Passo 7: O problema do desbalanceamento](#passo-7--o-problema-do-desbalanceamento)
12. [Passo 8: Os experimentos](#passo-8--os-experimentos-extras)
13. [Resultados em português claro](#resultados-em-português-claro)
14. [Como rodar no seu computador](#como-rodar-no-seu-computador)
15. [Perguntas frequentes](#perguntas-frequentes)

---

## 1. Qual problema estamos resolvendo?

Imagine que você é dono de uma empresa de **internet e telefone**. Todo mês alguns clientes **cancelam** o serviço. Isso se chama **churn** (pronuncia-se "tchórn", palavra inglesa que significa "rotatividade").

Perder cliente dói no bolso, e conquistar um novo costuma custar mais caro do que manter um atual. Então surge uma ideia:

> **E se o computador pudesse avisar _antes_ quais clientes estão prestes a ir embora?**
> Aí a empresa poderia ligar para eles, oferecer desconto etc.

É isso que este projeto faz: **ensina um computador a adivinhar quem vai cancelar.**

---

## 2. Ideia geral do projeto em 1 minuto

Pense em como você aprende a reconhecer se uma fruta está madura:

1. Você **vê muitos exemplos** (fruta verde, fruta madura).
2. Você **percebe padrões** (cor, cheiro, maciez).
3. Quando aparece uma fruta nova, você **usa os padrões** para decidir.

O computador faz igual. Isso se chama **Machine Learning** (Aprendizado de Máquina):

| Etapa humana | Etapa no computador |
|---|---|
| Ver muitos exemplos | Ler uma planilha com 7.043 clientes (quem ficou e quem saiu) |
| Perceber padrões | **Treinar** um modelo |
| Decidir sobre uma fruta nova | **Prever** se um cliente novo vai sair |
| Conferir se acertou | Calcular **métricas** |

### O diferencial deste projeto: "do zero" (*from scratch*)

Normalmente, quem faz Machine Learning usa bibliotecas prontas (como `scikit-learn`), que são como **comprar um bolo pronto**. Aqui, **cada algoritmo foi programado à mão**, usando só matemática básica (a biblioteca `NumPy`). É como **fazer o bolo misturando farinha, ovos e açúcar**: dá mais trabalho, mas você entende de verdade o que tem dentro.

```mermaid
flowchart LR
    A["📄 Planilha<br/>7.043 clientes"] --> B["🧹 Limpeza"]
    B --> C["✂️ Separar<br/>treino e teste"]
    C --> D["⚖️ Padronizar<br/>escala"]
    D --> E["🤖 Treinar<br/>4 modelos"]
    E --> F["📊 Medir<br/>o desempenho"]
```

---

## 3. Mini-dicionário

Volte aqui sempre que travar em uma palavra.

| Termo | Explicação de criança de 10 anos |
|---|---|
| **Python** | A "língua" em que o código foi escrito. |
| **Biblioteca** | Caixa de ferramentas pronta que outras pessoas fizeram. |
| **NumPy** | Biblioteca para fazer contas com muitos números de uma vez. |
| **Pandas** | Biblioteca para mexer em tabelas (como o Excel, mas por código). |
| **Matplotlib** | Biblioteca para desenhar gráficos. |
| **CSV** | Um arquivo de tabela simples, valores separados por vírgula. Abre no Excel. |
| **Dataset** | Conjunto de dados (a nossa planilha). |
| **Feature** (característica) | Uma coluna da tabela. Ex.: "tempo de contrato", "valor da fatura". |
| **Label / alvo** | A resposta que queremos adivinhar. Aqui: *cancelou? sim/não*. |
| **Modelo** | O "cérebro" que aprende com os dados e faz previsões. |
| **Treinar** | Mostrar exemplos para o modelo aprender. |
| **Prever** | O modelo dá um palpite sobre um caso novo. |
| **Peso** | Um número que diz o quanto uma característica importa. |
| **Overfitting** | O modelo **decorou** a prova em vez de **aprender** a matéria. Vai bem no treino, mal na vida real. |
| **Hiperparâmetro** | Um "botão de configuração" que você escolhe antes de treinar (ex.: profundidade da árvore). |
| **Classe** | Cada categoria possível da resposta. Aqui: 0 (ficou) e 1 (cancelou). |
| **Classe minoritária** | A categoria que tem **menos** exemplos (quem cancela, ~26%). |

---

## 4. O mapa da pasta: o que é cada arquivo

```text
telco-churn-from-scratch/
├── WA_Fn-UseC_-Telco-Customer-Churn.csv   ← A planilha com os 7.043 clientes
├── README.md                              ← Apresentação do projeto
├── requirements.txt                       ← Lista de bibliotecas a instalar
├── pyproject.toml                         ← Configuração do projeto Python
│
├── src/ml_scratch/                        ← O "motor": os algoritmos feitos à mão
│   ├── data.py                ← Carrega e prepara a planilha
│   ├── preprocessing.py       ← Divide treino/teste e padroniza escala
│   ├── logistic_regression.py ← Modelo 1: Regressão Logística
│   ├── decision_tree.py       ← Modelo 2: Árvore de Decisão
│   ├── svm.py                 ← Modelo 3: SVM (linear e com kernel)
│   ├── neural_network.py      ← Modelo 4: Rede Neural
│   ├── balancing.py           ← Técnicas para equilibrar as classes
│   └── metrics.py             ← Cálculo das notas (acurácia, recall...)
│
├── experiments/                           ← Scripts que USAM o motor para testar coisas
│   ├── demo_churn.py                  ← Demonstração simples
│   ├── comparar_modelos.py            ← Treina os 4 modelos e salva resultados + gráficos
│   ├── analise_variaveis_overfitting.py ← Fatores de churn, overfitting da árvore, regularização
│   ├── legacy/                        ← Versão inicial (histórico)
│   ├── experimento_balanceamento.py   ← Compara com/sem balanceamento
│   ├── experimento_kernel_svm.py      ← Testa o SVM mais avançado
│   ├── gerar_bias_variance_nn.py      ← Estuda o tamanho da rede neural
│   └── exemplo_sintetico.py           ← Teste com dados inventados
│
├── tests/                                 ← "Provas" automáticas para checar se o código está certo
├── results/                               ← Saídas: arquivos .json com números e imagens .png
└── docs/                                  ← Documentação (este guia está aqui)
```

**Analogia da cozinha:**
- `src/` = os utensílios e receitas (fogão, panelas).
- `experiments/` = os pratos que você cozinha usando esses utensílios.
- `results/` = as fotos e notas dos pratos prontos.
- `tests/` = o fiscal da vigilância sanitária conferindo se tudo funciona.

---

## Passo 1 · Os dados (a planilha)

**Arquivo:** `WA_Fn-UseC_-Telco-Customer-Churn.csv`

É uma tabela real, de uma operadora de telecomunicações (vinda do site Kaggle). Cada **linha é um cliente** e cada **coluna é uma informação** sobre ele.

Exemplos de colunas:

| Coluna | O que significa |
|---|---|
| `tenure` | Há quantos meses a pessoa é cliente |
| `Contract` | Tipo de contrato: mensal, 1 ano ou 2 anos |
| `MonthlyCharges` | Valor da fatura mensal |
| `TotalCharges` | Total já pago |
| `InternetService` | DSL, fibra óptica ou nenhum |
| `TechSupport` | Tem suporte técnico? |
| `PaymentMethod` | Forma de pagamento |
| `Churn` | **A resposta**: `Yes` (cancelou) ou `No` (ficou) |

Dos 7.043 clientes, cerca de **26,5% cancelaram** e **73,5% ficaram**.

---

## Passo 2 · Limpar e traduzir os dados

**Arquivo:** `src/ml_scratch/data.py`, função `load_and_preprocess`

Computadores só entendem **números**. A planilha tem palavras ("Yes", "Fiber optic"), então é preciso preparar tudo. Foram feitas 5 coisas:

### 2.1 Ler o arquivo
O Pandas abre o CSV e transforma em uma tabela dentro do Python.

### 2.2 Jogar fora o `customerID`
Esse código (tipo "7590-VHVEG") é só um nome de cliente. Não ajuda a prever nada, então é removido. (Se deixasse, o modelo poderia tentar decorar o código! Isso seria overfitting.)

### 2.3 Consertar o `TotalCharges`
Essa coluna veio como **texto** e tinha **11 células vazias**. Isso acontece com clientes recém-chegados (`tenure = 0`), que ainda não pagaram nada. Solução:
- Converter o texto em número.
- Preencher os vazios com `0` (faz sentido: eles ainda não pagaram nada).

### 2.4 Transformar a resposta em 0 e 1
- `Churn = "Yes"` → **1** (cancelou)
- `Churn = "No"` → **0** (ficou)

### 2.5 *One-hot encoding* (transformar palavras em números)
Esse é o nome chique para um truque simples. Imagine a coluna `Contract` com três opções. Em vez de escrever o texto, criamos colunas de **sim/não (1/0)**:

| Cliente | Contract (antes) | → | Contract_One year | Contract_Two year |
|---|---|---|---|---|
| Ana | Month-to-month | → | 0 | 0 |
| Beto | One year | → | 1 | 0 |
| Carla | Two year | → | 0 | 1 |

Note que **não existe** uma coluna "Month-to-month": se as outras duas são 0, já sabemos que é mensal. Isso é o `drop_first=True` do código, e evita informação repetida.

**Resultado final:** uma tabela 100% numérica `X` (as características) e uma lista `y` (as respostas 0/1).

---

## Passo 3 · Separar treino e teste

**Arquivo:** `src/ml_scratch/preprocessing.py`, função `train_test_split`

### Por quê?
Imagine um aluno que recebe **a prova com o gabarito** para estudar. Ele tira 10, mas isso não prova que aprendeu. A prova de verdade precisa ter **questões que ele nunca viu**.

Então dividimos os clientes:

- **80% (5.634 clientes) → Treino:** o modelo estuda com esses.
- **20% (1.409 clientes) → Teste:** guardados num cofre. Só abrimos no final para dar a nota.

```mermaid
pie title Divisão dos 7.043 clientes
    "Treino (80%)" : 80
    "Teste (20%)" : 20
```

### Dois detalhes importantes
- **Embaralhar:** os dados são misturados antes de dividir, para não pegar só os primeiros da lista.
- **`stratify` (estratificado):** garante que **a proporção de quem cancela seja a mesma** no treino e no teste (~26,5% nos dois). Sem isso, por azar, o teste poderia ficar com poucos cancelamentos.
- **`random_state=42`:** fixa o "sorteio" para que **todo mundo obtenha exatamente a mesma divisão** ao repetir o experimento. O número 42 é só uma convenção (piada nerd).

---

## Passo 4 · Padronizar a escala

**Arquivo:** `src/ml_scratch/preprocessing.py`, classe `StandardScaler`

### O problema
Compare duas colunas:
- `SeniorCitizen`: vale 0 ou 1.
- `TotalCharges`: vale de 0 até mais de 8.000.

Para o modelo, números enormes **parecem mais importantes** só por serem grandes, mesmo que não sejam. É como comparar "altura em metros" com "peso em gramas".

### A solução: z-score
Para cada coluna, aplicamos:

```text
valor_novo = (valor − média da coluna) / desvio-padrão da coluna
```

- **Média:** o valor "típico".
- **Desvio-padrão:** o quanto os valores costumam se afastar da média.

Depois disso, todas as colunas ficam com média ≈ 0 e "tamanho" parecido (a maioria entre −2 e +2).

### ⚠️ Regra de ouro: não colar no teste!
A média e o desvio-padrão são calculados **só com o treino** (`fit`) e depois **aplicados** ao teste (`transform`). Se calculássemos usando o teste também, estaríamos deixando o modelo **espiar a prova** (isso se chama *vazamento de dados*, ou *data leakage*).

---

## Passo 5 · Os 4 "cérebros" (os modelos)

Todos os 4 fazem a mesma coisa: recebem os dados de um cliente e devolvem **"qual a chance de ele cancelar?"**. A diferença é **como pensam**.

---

### 🧮 Modelo 1: Regressão Logística
**Arquivo:** `logistic_regression.py` · **Apelido:** *"A balança de prós e contras"*

**Ideia:** cada característica ganha um **peso** (uma nota de importância).

- Contrato de 2 anos → peso **negativo** (puxa o risco para baixo).
- Fatura alta, fibra óptica → peso **positivo** (puxa o risco para cima).

O modelo **soma tudo** e obtém um número qualquer (pode ser −50 ou +300). Para transformar isso em **porcentagem (0% a 100%)**, usa a **função sigmoide**, uma curva em formato de "S" que espreme qualquer número para dentro desse intervalo:

```text
Número muito negativo → ~0%  (provavelmente fica)
Número 0              →  50%
Número muito positivo → ~100% (provavelmente cancela)
```

**Como aprende? Gradiente Descendente.** Imagine que você está **vendado no topo de um morro e quer chegar ao vale** (o lugar onde o erro é menor). Você tateia o chão, sente para que lado desce, e dá um **passinho** nessa direção. Repete milhares de vezes.

No código (`fit`), a cada rodada:
1. Calcula a previsão atual com os pesos atuais.
2. Vê o **erro** (previsão − realidade).
3. Ajusta os pesos um pouquinho na direção que diminui o erro.

Botões configuráveis (hiperparâmetros):
- `learning_rate` (taxa de aprendizado): o **tamanho do passinho**. Grande demais = pula por cima do vale; pequeno demais = demora uma eternidade.
- `n_iter`: quantos passinhos dar (2000).
- `l2` (regularização): uma **"multa" para pesos exagerados**, que evita decorar os dados.

---

### 🌳 Modelo 2: Árvore de Decisão
**Arquivo:** `decision_tree.py` · **Apelido:** *"O jogo de perguntas sim/não"*

**Ideia:** igual ao jogo "Cara a Cara": uma sequência de perguntas até chegar a uma conclusão.

```text
O cliente tem menos de 12 meses de casa?
 ├── SIM → Usa fibra óptica?
 │          ├── SIM → ALTO risco de sair
 │          └── NÃO → risco médio
 └── NÃO → Contrato de 1 ou 2 anos?
            ├── SIM → quase nunca sai
            └── NÃO → risco baixo/médio
```

**Como escolhe a melhor pergunta?** Usando a **Impureza de Gini**. Imagine um saco com bolinhas azuis (ficaram) e vermelhas (saíram):

- Saco 50/50 → **bem misturado** → Gini alto (ruim).
- Saco só com azuis ou só com vermelhas → **puro** → Gini 0 (ótimo).

A fórmula no código: `1 − (p0² + p1²)`, onde `p0` e `p1` são as proporções de cada cor.

O algoritmo **testa muitas perguntas** (para cada característica e cada ponto de corte), e **fica com aquela que deixa os dois sacos mais puros**. Depois repete o processo dentro de cada lado, formando a árvore.

**Quando parar?** Se deixar perguntar sem limite, a árvore cria uma regra para cada cliente e **decora o treino** (overfitting). Por isso há travas:
- `max_depth=6`: no máximo 6 perguntas seguidas.
- `min_samples_split=10`: só divide grupos com pelo menos 10 clientes.

No final, cada "folha" da árvore guarda a **proporção de quem cancelou** ali, e isso vira a probabilidade.

> 💡 Bônus: a árvore calcula `feature_importances_`, ou seja, **quais perguntas mais ajudaram**. Dá para descobrir os maiores fatores de cancelamento.

---

### 🛣️ Modelo 3: SVM (Máquina de Vetores de Suporte)
**Arquivo:** `svm.py` · **Apelido:** *"A rua mais larga possível"*

**Ideia:** desenhe os clientes num mapa: os que ficam de um lado, os que saem do outro. Há **infinitas linhas** que separam os grupos. Qual escolher?

A SVM escolhe a linha que fica no **meio da rua mais larga possível** entre os dois grupos.

- **Por que rua larga?** Dá **folga**: se aparecer um cliente novo um pouco diferente, ele ainda cai do lado certo.
- **Vetores de suporte:** os clientes bem na **beirada da calçada**, os casos mais difíceis, que "seguram" a rua no lugar.

O código tem **duas versões**:

| Versão | Para que serve |
|---|---|
| `LinearSVMScratch` | Separa com uma **linha reta**. Rápida. |
| `KernelSVMScratch` | Usa o **kernel RBF**: "levanta" os pontos para uma dimensão a mais, onde um corte reto pode separar o que não dava no plano. Capaz de curvas, mas **muito mais lenta**. |

**Por que o kernel é lento?** Ele monta uma tabela `n × n` comparando **cada cliente com todos os outros**. Com 5.634 clientes, são mais de **31 milhões** de comparações, e o treino levou ~**444 segundos** (7 min). Já o linear leva segundos.

**Como a linear aprende?** Usa a **perda hinge**, que só se incomoda com clientes que estão do lado errado **ou perto demais da linha**, e também usa gradiente descendente.

---

### 🕸️ Modelo 4: Rede Neural (MLP)
**Arquivo:** `neural_network.py` · **Apelido:** *"Trabalho em equipe"*

**Ideia:** uma pequena equipe de 16 analistas (**neurônios**). Cada um recebe todos os dados do cliente, pesa do seu jeito e decide se "acende" ou não.

```mermaid
flowchart LR
    I["Dados do cliente<br/>(muitas colunas)"] --> H["16 neurônios<br/>(camada oculta, ReLU)"]
    H --> O["1 neurônio de saída<br/>(sigmoide)"]
    O --> P["Chance de cancelar<br/>0% a 100%"]
```

- **Camada oculta (ReLU):** a função ReLU é simples: *se o resultado for negativo, vira zero; se positivo, passa*. Assim cada neurônio se especializa em um padrão (ex.: "cliente novo com fatura cara").
- **Camada de saída (sigmoide):** junta o resumo da equipe e entrega a porcentagem final.

**Como aprende? Backpropagation** ("propagação para trás"):
1. **Ida (forward):** a rede faz uma previsão.
2. **Mede o erro.**
3. **Volta (backward):** descobre **quanto cada neurônio contribuiu para o erro** e corrige os pesos de cada um.

É o gradiente descendente de novo, só que "em camadas".

---

## Passo 6 · Como saber se o modelo é bom? (as métricas)

**Arquivo:** `src/ml_scratch/metrics.py`

### Primeiro, a "tabela de acertos e erros" (matriz de confusão)

Para cada cliente do teste, comparamos o palpite com a realidade:

| | Modelo disse: **FICA** | Modelo disse: **SAI** |
|---|---|---|
| **Realidade: ficou** | ✅ Acerto (VN) | ❌ Alarme falso (FP) |
| **Realidade: saiu** | ❌ Deixou escapar (FN) | ✅ Acerto (VP) |

(VN = verdadeiro negativo, FP = falso positivo, FN = falso negativo, VP = verdadeiro positivo.)

### As notas

| Métrica | Pergunta que responde | Exemplo de bolso |
|---|---|---|
| **Acurácia** | De **todos** os palpites, quantos acertei? | Acertei 80 de 100 → 80% |
| **Precisão** | Quando eu disse "vai sair", **quantas vezes estava certo?** | Alertei 10 clientes, 6 realmente saíram → 60% |
| **Recall** (sensibilidade) | De **todos que realmente saíram**, quantos eu **peguei**? | Saíram 10, avisei sobre 5 → 50% |
| **F1-score** | Uma média que só é alta se precisão **e** recall forem altos. | Equilíbrio entre os dois |
| **AUC / curva ROC** | O quão bem o modelo **ordena** clientes do mais para o menos arriscado, sem depender de um corte fixo. 0,5 = chute, 1,0 = perfeito. | 0,84 = bom |

### ⚠️ Por que acurácia sozinha engana?
Como 73,5% dos clientes **não** cancelam, um modelo "burro" que **sempre responde "ninguém cancela"** acerta **73,5%**... e **não pega nenhum cliente em risco**! Por isso olhamos também **recall** e **F1**.

### Sobre a curva ROC
Em vez de aceitar só "sim/não", o modelo dá uma **nota de risco** a cada cliente. Variamos o **ponto de corte** (a partir de qual nota consideramos "vai sair") de 100% até 0%, e a cada corte medimos quantos acertos e alarmes falsos aparecem. Desenhando isso, temos a curva. A **AUC** é a **área sob essa curva**, calculada pela regra do trapézio (feita à mão também).

---

## Passo 7 · O problema do desbalanceamento

**Arquivo:** `src/ml_scratch/balancing.py`

### O problema
Com 3 clientes fiéis para cada 1 que cancela, o modelo fica **preguiçoso**: ele percebe que "chutar que ninguém cancela" já dá uma boa nota, e acaba **deixando passar muitos clientes que realmente iam embora** (recall baixo).

### A solução: equilibrar o **treino**
Duas técnicas, usadas **somente nos dados de treino** (o teste continua intocado, senão estaríamos trapaceando):

**1. Oversampling aleatório**
Copia e cola, aleatoriamente, clientes que cancelaram, até empatar a quantidade com os fiéis. Simples, mas há risco de decorar clones.

**2. SMOTE** (*Synthetic Minority Over-sampling Technique*)
Em vez de copiar, **inventa clientes novos plausíveis**:
1. Escolhe um cliente que cancelou.
2. Acha os **5 mais parecidos** com ele (vizinhos) que também cancelaram.
3. Sorteia um desses vizinhos e cria um cliente sintético **em algum ponto no meio do caminho** entre os dois.

Fórmula no código: `novo = A + u × (B − A)`, onde `u` é um número aleatório entre 0 e 1. Se `u = 0,5`, o novo cliente fica exatamente no meio.

```text
   A ●─────── ✦ ───────● B      (✦ = cliente sintético criado)
```

---

## Passo 8 · Os experimentos extras

Além do treino básico, foram feitos estudos para **entender o comportamento** dos modelos:

| Script | O que investiga | Resultado em `results/` |
|---|---|---|
| `comparar_modelos.py` | Treina os 4 modelos e compara notas e curvas ROC | `resultados_comparacao.json`, `fig_roc.png`, `fig_metricas.png` |
| `experimento_balanceamento.py` | Sem balanceamento vs. Oversampling vs. SMOTE | `resultados_balanceamento.json` |
| `experimento_kernel_svm.py` | O SVM com kernel melhora? Quanto custa em tempo? | `resultados_kernel_svm.json` |
| `gerar_bias_variance_nn.py` | Qual o efeito de ter 1, 2, 4... 128 neurônios? | `resultados_nn_depth.json`, `fig_bias_variance_nn.png` |
| `demo_churn.py` | Demonstração simples do fluxo completo | (impresso na tela) |
| `exemplo_sintetico.py` | Dados inventados, para ver os algoritmos funcionando de forma controlada | — |

### Os testes automáticos (`tests/`)
São pequenos programas que **conferem se o código está correto**. Ex.: "a acurácia de previsões perfeitas é 1?", "o SMOTE realmente iguala as classes?". Se alguém mudar o código e quebrar algo, o teste avisa.

---

## Resultados em português claro

Tudo medido nos **1.409 clientes do teste** (que os modelos nunca viram).

### Sem balanceamento

| Modelo | Acurácia | Precisão | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Regressão Logística | 79,9% | 64,9% | 52,9% | 0,583 | **0,842** |
| Árvore de Decisão | 79,9% | 63,7% | **56,7%** | **0,600** | 0,825 |
| SVM Linear | 79,5% | 63,6% | 53,2% | 0,579 | 0,832 |
| Rede Neural | 79,6% | 63,7% | 53,5% | 0,581 | 0,837 |

**Leitura:** todos os modelos acertam cerca de **80%**, mas **só pegam pouco mais da metade dos clientes que realmente cancelam** (recall ≈ 53%). A metade restante passa despercebida.

### Com SMOTE (equilibrando o treino)

| Modelo | Acurácia | Precisão | Recall | F1 |
|---|---|---|---|---|
| Regressão Logística | 73,7% | 50,3% | **80,5%** | 0,619 |
| Árvore de Decisão | 75,7% | 52,9% | 75,9% | **0,623** |
| SVM Linear | 73,2% | 49,8% | 81,0% | 0,616 |
| Rede Neural | 74,2% | 51,0% | 75,7% | 0,609 |

**Leitura:** o **recall pulou de ~53% para ~76–81%**: o modelo passa a **pegar a maioria dos clientes em risco**. O preço: a **precisão cai** (~64% → ~50%), ou seja, aumentam os **alarmes falsos**. A acurácia também cai um pouco, mas já vimos que ela engana.

> 🎯 **Qual é melhor?** Depende do negócio. Se ligar para um cliente que não ia sair custa pouco, mas perder um cliente custa muito → **prefira alto recall (usar balanceamento)**. Se cada ligação é cara → prefira alta precisão.

### Outras descobertas
- **A AUC quase não mudou** com o balanceamento (~0,83–0,84): a capacidade de *ordenar* quem é mais arriscado já era boa; o balanceamento só **move o ponto de corte** na prática.
- **SVM com kernel RBF não compensou:** com todos os 5.634 clientes levou ~444 s e teve AUC (~0,80) **pior** que o SVM linear (0,83). Complexidade nem sempre ajuda.
- **Rede neural maior ≠ melhor:** a acurácia de teste ficou praticamente a mesma (~80%) de 1 a 128 neurônios, enquanto a de treino subia: sinal clássico de que mais complexidade só ajuda a **decorar**.
- **Um problema "fácil" para modelos simples:** a Regressão Logística, a mais simples, foi a melhor em AUC. Os dados desse dataset têm padrões em grande parte **lineares**.

---

## Como rodar no seu computador

### O que você precisa
- **Python 3.9 ou mais novo** (baixe em python.org).
- Um terminal (no Windows: PowerShell).

### Passo a passo

**1. Abra o terminal dentro da pasta do projeto**
```powershell
cd "C:\Users\Caique de Jesus\Downloads\telco-churn-from-scratch"
```

**2. (Opcional, recomendado) Crie um ambiente isolado**
Isso evita bagunçar outros projetos.
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**3. Instale as bibliotecas**
```powershell
pip install -r requirements.txt
```

**4. Rode a demonstração**
```powershell
python experiments\demo_churn.py
```

**5. Gere resultados e gráficos completos**
```powershell
python experiments\comparar_modelos.py
```
Os arquivos aparecem na pasta `results/`.

**6. Rode o experimento de balanceamento**
```powershell
python experiments\experimento_balanceamento.py
```

**7. Rode os testes automáticos** (precisa de `pip install pytest`)
```powershell
pytest
```

> ⏱️ **Aviso:** `experimento_kernel_svm.py` pode demorar **vários minutos** (é a parte lenta do projeto).

### Se algo der errado

| Erro | Provável causa | Solução |
|---|---|---|
| `python não é reconhecido` | Python não instalado ou fora do PATH | Reinstale marcando "Add to PATH" |
| `No module named numpy` | Esqueceu o passo 3 | `pip install -r requirements.txt` |
| `Activate.ps1 ... execução de scripts desabilitada` | Política do PowerShell | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |

---

## Perguntas frequentes

**Por que não usar o `scikit-learn`, que é mais rápido?**
Para **produção**, usaria. Aqui o objetivo é **aprender**: ao programar tudo à mão, você enxerga a "caixa-preta" por dentro.

**80% de acurácia é bom?**
Só um pouco acima do "modelo burro" (73,5%). O mais importante é olhar recall, precisão e AUC.

**Os modelos conseguem prever com certeza?**
Não. Eles dão **probabilidades**, não certezas. Pessoas são imprevisíveis.

**Por que `random_state=42`?**
Para que o "sorteio" seja sempre o mesmo e **os resultados sejam reproduzíveis**.

**Posso usar com meus próprios dados?**
Sim: troque o CSV e adapte `load_and_preprocess` em `data.py` (colunas e nome da resposta).

**Quero entender melhor os algoritmos.**
Leia também [EXPLICACAO_ALGORITMOS.md](EXPLICACAO_ALGORITMOS.md) e o [README](../README.md).

---

## 🏁 Resumo de tudo em 6 linhas

1. Temos uma planilha com 7.043 clientes de telefonia.
2. **Limpamos** e transformamos tudo em números.
3. **Separamos** 80% para estudar e 20% para a prova final.
4. **Padronizamos** as escalas.
5. **Ensinamos 4 modelos**, programados à mão: Regressão Logística, Árvore, SVM e Rede Neural.
6. **Medimos** com várias notas e vimos que **equilibrar as classes (SMOTE)** ajuda a encontrar mais clientes prestes a cancelar, ao custo de mais alarmes falsos.
