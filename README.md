# Percepção visual para detecção de faixas, placas e semáforos em veículos autônomos

Projeto de Iniciação Científica do **Centro Universitário FEI** (Departamento de Ciência da Computação).

| | |
|---|---|
| **Aluna** | Isabella Vieira Silva Rosseto — `unifirosseto@fei.edu.br` |
| **Orientador** | Prof. Danilo Hernani Perico — `dperico@fei.edu.br` |
| **Bolsa** | PBIC [PBIC077/25], vigência 02/2026 a 12/2026 |
| **Plataforma alvo** | RoboRacer (veículo autônomo em escala reduzida) |
| **Dataset** | BDD100K completo (70.000 treino / 10.000 validação) |
| **Artigo** | SICFEI — [versão em Markdown](docs/08-artigo-sicfei.md) · [`.docx` original](docs/artigo/ArtigoSICFEI_Final.docx) |

O projeto investiga técnicas de visão computacional para a percepção de veículos autônomos em escala reduzida. O sistema tem dois módulos que processam o mesmo quadro da câmera em paralelo:

- **Módulo geométrico** (Canny + Transformada de Hough): estima o desvio lateral do veículo em relação ao centro da faixa e envia um sinal contínuo para a direção. *Implementado; avaliação e integração são a próxima etapa.*
- **Módulo semântico** (redes YOLO): detecta placas de trânsito e semáforos, separando o semáforo por cor (vermelho, amarelo, verde e apagado), e envia um comando de parada quando vê semáforo vermelho. *Avaliado no artigo.*
- **Reconhecimento de placas** (segundo estágio, YOLO11n-cls): diz o tipo da placa detectada (pare, dê a preferência, limite de velocidade etc.); a placa pare gera parada obrigatória.

```mermaid
flowchart LR
    Q[Quadro da câmera] --> G[Módulo geométrico<br/>Canny + Hough]
    Q --> S[Módulo semântico<br/>YOLO]
    G -->|desvio lateral| C[Controlador<br/>RoboRacer]
    S -->|parada em semáforo vermelho| C
```

---

## Resultados principais

Quatro arquiteturas foram treinadas com o **mesmo protocolo** (100 épocas, batch 16, 640×640, SGD, pesos iniciais do COCO) no BDD100K completo, numa RTX 4060. Valores no conjunto de validação:

| Métrica | YOLOv8m | YOLOv10m | YOLOv11m | YOLO26 |
|---|---:|---:|---:|---:|
| mAP50 | 0,556 | 0,549 | **0,578** | 0,563 |
| mAP50-95 | 0,317 | 0,314 | **0,334** | 0,322 |
| Precision | 0,646 | **0,732** | 0,689 | 0,658 |
| Recall | 0,502 | 0,495 | **0,531** | 0,509 |
| AP50 semáforo vermelho | 0,568 | 0,561 | **0,592** | 0,575 |
| Tempo de treino | **20h34min** | 23h24min | 21h12min | 21h50min |

![Métricas globais das quatro arquiteturas](docs/artigo/figuras/fig1_metricas_globais.png)

**Conclusões:**

- **YOLOv11m** teve o melhor equilíbrio geral: maior mAP50, mAP50-95, Recall e AP50 em todas as classes. É o mais indicado para a RoboRacer.
- **YOLOv10m** teve a maior Precision (0,732), o que significa menos paradas indevidas. É preferível quando evitar falsos positivos for a prioridade.
- **YOLO26** não superou o YOLOv11m em nenhuma métrica, apesar de ter mais parâmetros (~26,0M contra ~20,1M).
- **YOLOv8m** foi o mais rápido de treinar.
- Semáforo **amarelo** e **apagado** tiveram os piores resultados. Pela contagem real do BDD100K ([estatísticas](resultados/dataset/README.md)), só o amarelo é raro (3.416 instâncias no treino, contra 46.098 do vermelho e 79.374 do verde). O apagado tem 57.145 instâncias, e seu AP baixo vem da ambiguidade visual (inclui semáforos vistos de lado ou de costas), não da falta de amostras.

Tabelas por classe (AP50, Precision e Recall), figuras e referências em [docs/08-artigo-sicfei.md](docs/08-artigo-sicfei.md).

---

## Treino feito neste repositório (CPU, versão nano)

As quatro arquiteturas em versão nano foram treinadas aqui no BDD100K real (8.000 imagens, 6 épocas, sem GPU) e avaliadas nas 10.000 imagens de validação. O YOLOv10n foi o melhor (mAP50 0,295, diferença significativa para v8n e v11n pelo Wilcoxon com Holm). Os pesos `best.pt`, as tabelas e a análise estão em [`resultados/treino_cpu_sub8000/`](resultados/deteccao/treino_cpu_nano/README.md). É um experimento complementar: não substitui o treino completo das versões "m".

| Métrica | YOLOv8n | YOLOv10n | YOLOv11n | YOLO26n |
|---|---:|---:|---:|---:|
| mAP50 | 0,282 | **0,295** | 0,268 | 0,280 |
| mAP50-95 | 0,138 | **0,148** | 0,131 | 0,142 |
| AP50 semáforo vermelho | 0,281 | **0,303** | 0,259 | 0,243 |
| AP50 semáforo amarelo | 0,068 | **0,076** | 0,059 | 0,046 |

---

## Reconhecimento do tipo de placa

O detector encontra a placa e um segundo estágio (YOLO11n-cls treinado no GTSRB + uma classe "outra" com placas reais do BDD100K) diz **qual** placa é: pare, dê a preferência, sentido proibido, limites de velocidade e outros 39 tipos. A placa **pare** gera o comando de parada e o **limite de velocidade** é enviado ao controlador. Acurácia de **97,2%** no teste oficial do GTSRB (12.630 imagens). Detalhes, verificação em placas reais e limitações em [`resultados/placas/`](resultados/placas/README.md).

| | |
|---|---|
| ![Pare](resultados/placas/deteccoes_bdd/bb437280-03a2bf81.jpg) | ![Dê a preferência](resultados/placas/deteccoes_bdd/b7a8e795-06dce576.jpg) |
| **Pare** → comando `PARAR` | **Dê a preferência** → segue |

---

## Exemplos de detecção

### Modelos treinados (figuras do artigo)

YOLOv8m (esquerda) e YOLOv10m (direita) treinados no BDD100K, no mesmo quadro e numa cena com chuva:

| YOLOv8m | YOLOv10m |
|---|---|
| ![YOLOv8m](docs/artigo/figuras/fig2_yolov8m.png) | ![YOLOv10m](docs/artigo/figuras/fig2_yolov10m.png) |
| ![YOLOv8m, chuva](docs/artigo/figuras/fig3_chuva_yolov8m.png) | ![YOLOv10m, chuva](docs/artigo/figuras/fig3_chuva_yolov10m.png) |

### Modelo treinado neste repositório: YOLOv10n no BDD100K

Saída do sistema integrado com o **YOLOv10n treinado no BDD100K** ([experimento em CPU](resultados/deteccao/treino_cpu_nano/README.md), 8.000 imagens, 6 épocas), em imagens da validação que não foram usadas no treino. O modelo prevê a cor do semáforo diretamente (13 classes em português).

| | |
|---|---|
| ![Parar: vermelho](resultados/sistema_integrado/yolov10n_bdd_cpu/compare_011_bf054de4-025bb1c3.jpg) | ![Seguir: verde](resultados/sistema_integrado/yolov10n_bdd_cpu/compare_017_c685aea9-bdeca101.jpg) |
| **Parar:** semáforos vermelhos à frente; placas detectadas | **Seguir:** semáforo verde, cena urbana movimentada |
| ![Seguir: verde](resultados/sistema_integrado/yolov10n_bdd_cpu/compare_005_b8e63e55-1b48cdef.jpg) | ![Erro: amarelo como vermelho](resultados/sistema_integrado/yolov10n_bdd_cpu/compare_002_b3599e04-6f80b3b7.jpg) |
| **Seguir:** semáforo verde | **Erro típico:** semáforo amarelo aceso classificado como vermelho (AP50 do amarelo = 0,076) |

### Sistema integrado com pesos do COCO (sem treino)

Saída do `python ic.py rodar` em imagens reais de validação do BDD100K. A faixa superior mostra o comando enviado ao controlador (seguir / reduzir / parar), o sinal de direção e o semáforo considerado relevante; as retas azul e laranja são as bordas da faixa.

> Estas imagens usam o YOLOv11m **pré-treinado no COCO** (sem treino no BDD100K), com a cor do semáforo classificada por HSV. Mostram o sistema funcionando de ponta a ponta; com o `best.pt` treinado, o mesmo comando gera as imagens do modelo final. Detalhes e as 20 imagens em [`resultados/deteccoes/`](resultados/sistema_integrado/).

| | |
|---|---|
| ![Parar: semáforo vermelho](resultados/sistema_integrado/yolo11m_coco/compare_011_bf054de4-025bb1c3.jpg) | ![Reduzir: semáforo amarelo à noite](resultados/sistema_integrado/yolo11m_coco/compare_002_b3599e04-6f80b3b7.jpg) |
| **Parar:** dois semáforos vermelhos à frente | **Reduzir:** semáforo amarelo, cena noturna |
| ![Seguir: semáforo verde](resultados/sistema_integrado/yolo11m_coco/compare_005_b8e63e55-1b48cdef.jpg) | ![Seguir: verde em avenida movimentada](resultados/sistema_integrado/yolo11m_coco/compare_017_c685aea9-bdeca101.jpg) |
| **Seguir:** semáforo verde | **Seguir:** verde, com pedestres e veículos |
| ![Faixa de dia](resultados/sistema_integrado/yolo11m_coco/compare_012_bfb97ec2-23a5c362.jpg) | ![Faixa à noite](resultados/sistema_integrado/yolo11m_coco/compare_014_c3639d96-b9928b16.jpg) |
| Faixa e desvio lateral, de dia | Faixa e desvio lateral, à noite |

---

## Situação do projeto

| Etapa | Situação |
|---|---|
| Fase preliminar: YOLOv8m vs YOLOv10m, classes simplificadas | ✅ Concluída — código em [`codigo/train.py`](codigo/train.py) |
| Classes em português, semáforo separado por cor (vermelho/amarelo/verde/apagado) | ✅ Concluída — [`percepcao/classes.py`](codigo/percepcao/dados/classes.py) |
| Treino final de YOLOv8m, YOLOv10m, YOLOv11m e YOLO26 no BDD100K completo | ✅ Concluído (artigo) |
| Artigo SICFEI | ✅ [Concluído](docs/08-artigo-sicfei.md) |
| Pipeline final no repositório (conversão, treino, avaliação, relatório) | ✅ [`codigo/ic.py`](codigo/ic.py) — [documentação](docs/09-pipeline-final.md) |
| Módulo geométrico de faixa (Canny + Hough) | ✅ Implementado e avaliado em cenas sintéticas — [resultados](docs/10-resultados-complementares.md) |
| Integração dos dois módulos no controlador | ✅ [`percepcao/sistema.py`](codigo/percepcao/sistema.py) (direção PD + parada com votação temporal) |
| Testes estatísticos entre modelos (Friedman e Wilcoxon) | ✅ Implementados em `ic.py relatorio` — ⏳ falta rodar com os `best.pt` dos treinos finais |
| Repetição com sementes distintas e balanceamento de amarelo/apagado | ✅ Implementados (`--sementes`, `data_balanceado.yaml`) — ⏳ falta treinar na RTX 4060 |
| Reconhecimento do tipo de placa (44 classes: GTSRB + "outra") | ✅ [97,2% no teste do GTSRB](resultados/placas/README.md) |
| Treino das 4 arquiteturas (nano) no BDD100K, em CPU | ✅ [Resultados e pesos](resultados/deteccao/treino_cpu_nano/README.md) |
| Custo computacional (parâmetros, GFLOPs, latência) | ✅ [Medido em CPU](docs/10-resultados-complementares.md#custo-computacional) |
| BDD100K baixado e convertido (69.863 treino / 10.000 val, 13 classes) | ✅ [Estatísticas reais](resultados/dataset/README.md) |
| Avaliação do módulo de faixa no BDD100K | ✅ [Resultados](docs/10-resultados-complementares.md#módulo-de-faixa-no-bdd100k-imagens-reais) |
| Testes na RoboRacer física | ⏳ Futuro |

**Limitações apontadas no artigo:** um único treino por arquitetura (diferenças pequenas de mAP50 podem estar dentro da variação normal entre execuções), avaliação só em software sobre o BDD100K e desbalanceamento das classes de semáforo amarelo e apagado.

---

## Navegação rápida

| Quero... | Vá para |
|---|---|
| Ler o artigo com os resultados finais | [docs/08-artigo-sicfei.md](docs/08-artigo-sicfei.md) |
| **Rodar o pipeline final (treino, avaliação, faixa, integração)** | [docs/09-pipeline-final.md](docs/09-pipeline-final.md) |
| Ver os resultados do módulo de faixa e do custo computacional | [docs/10-resultados-complementares.md](docs/10-resultados-complementares.md) |
| Entender o objetivo, o dataset e os modelos | [docs/01-visao-geral.md](docs/01-visao-geral.md) |
| Preparar o ambiente e baixar o dataset | [docs/02-instalacao.md](docs/02-instalacao.md) |
| Rodar o pipeline (comandos e todas as opções) | [docs/03-como-executar.md](docs/03-como-executar.md) |
| Entender como o código funciona por dentro | [docs/04-arquitetura-do-codigo.md](docs/04-arquitetura-do-codigo.md) |
| Ver a lista de bugs e limitações do código | [docs/05-problemas-conhecidos.md](docs/05-problemas-conhecidos.md) |
| Corrigir os bugs com ajuda de um assistente de IA | [docs/06-prompts-de-correcao.md](docs/06-prompts-de-correcao.md) |
| Entender termos como mAP, IoU, época, batch | [docs/07-glossario.md](docs/07-glossario.md) |
| Ver os registros das primeiras execuções | [resultados/README.md](resultados/README.md) |
| Ver os arquivos de código e o que cada um faz | [codigo/README.md](codigo/README.md) |

---

## Estrutura do repositório

```
IC_VeiculosAutonomos/
├── README.md                  ← você está aqui (resumo do projeto e índice)
├── .gitignore                 ← ignora dataset, pesos, runs e ambiente virtual
├── .vscode/                   ← configuração de debug/intérprete do VS Code
│
├── codigo/
│   ├── README.md              ← o que cada arquivo faz
│   ├── ic.py                  ← pipeline final: converter, treinar, avaliar, relatorio, faixa, benchmark, rodar
│   ├── percepcao/             ← pacote com os módulos (classes, dataset, treino, avaliação, faixa, sistema)
│   ├── testes/                ← testes automatizados (pytest)
│   ├── requirements.txt
│   ├── train.py               ← pipeline da fase preliminar (YOLOv8m vs YOLOv10m), mantido como registro
│   └── scripts/               ← etapas da fase preliminar, separadas
│
├── docs/                      ← documentação detalhada (leia em ordem numérica)
│   ├── 01-visao-geral.md
│   ├── 02-instalacao.md
│   ├── 03-como-executar.md
│   ├── 04-arquitetura-do-codigo.md
│   ├── 05-problemas-conhecidos.md
│   ├── 06-prompts-de-correcao.md
│   ├── 07-glossario.md
│   ├── 08-artigo-sicfei.md    ← artigo com os resultados finais
│   ├── 09-pipeline-final.md   ← como rodar o pipeline final
│   ├── 10-resultados-complementares.md ← faixa, custo computacional, validação do pipeline
│   └── artigo/
│       ├── ArtigoSICFEI_Final.docx
│       └── figuras/           ← figuras do artigo
│
└── resultados/
    ├── README.md
    ├── anteriores/            ← primeiras execuções (abril/2026, só referência)
    ├── dataset_bdd100k/       ← estatísticas reais do BDD100K convertido (instâncias por classe)
    ├── deteccoes/             ← imagens do sistema integrado (faixa + semáforos + decisão)
    ├── treino_cpu_sub8000/    ← treino das 4 arquiteturas nano no BDD100K (CPU): tabelas, pesos best.pt
    ├── placas/                ← classificador do tipo de placa (GTSRB + "outra"): avaliação, pesos, exemplos
    ├── faixa_bdd/             ← avaliação do módulo de faixa nas anotações do BDD100K
    ├── faixa_sintetico/       ← avaliação do módulo de faixa
    └── benchmark/             ← parâmetros, GFLOPs e latência das 4 arquiteturas
```

> [!NOTE]
> O pipeline final está em [`codigo/ic.py`](codigo/ic.py) e no pacote [`codigo/percepcao/`](codigo/percepcao/). O `train.py` e a pasta `scripts/` são da **fase preliminar** (YOLOv8m vs YOLOv10m, 10 classes em inglês) e foram mantidos como registro. Os registros em [`resultados/anteriores/`](resultados/anteriores/) são das primeiras execuções, com dataset incompleto, e **não** correspondem aos resultados do artigo.

---

## Início rápido

> Todas as opções em [docs/09-pipeline-final.md](docs/09-pipeline-final.md). Instalação e download do dataset em [docs/02-instalacao.md](docs/02-instalacao.md).

```bash
# 1. Clonar e criar o ambiente
git clone https://github.com/IsaRosseto/IC_VeiculosAutonomos.git
cd IC_VeiculosAutonomos
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r codigo/requirements.txt

# 2. Conferir se a GPU está visível para o PyTorch (precisa imprimir True)
python -c "import torch; print(torch.cuda.is_available())"

# 3. Baixar o BDD100K (token da API do Kaggle em ~/.kaggle/kaggle.json)
cd codigo
python ic.py baixar --destino ./bdd100k

# 4. Converter, conferir, treinar, avaliar
python ic.py converter --origem ./bdd100k --destino ./data/bdd100k_pt
python ic.py sanidade  --data ./data/bdd100k_pt/data.yaml
python ic.py treinar   --data ./data/bdd100k_pt/data_balanceado.yaml --modelos v8m v10m v11m 26m --sementes 0 1 2
python ic.py avaliar   --data ./data/bdd100k_pt/data.yaml --runs runs/ic --saida resultados_finais
python ic.py relatorio --saida resultados_finais
```

Saídas principais:

- `codigo/runs/ic/<modelo>_s<semente>/weights/best.pt` — pesos treinados
- `codigo/resultados_finais/RESULTADOS.md` — Tabelas I–IV, figura e testes estatísticos

**Hardware:** os treinos do artigo usaram GPU NVIDIA RTX 4060, Intel Core i7 de 13ª geração e 16 GB de RAM, com cerca de 20 a 23 horas por modelo. Em CPU o treino é inviável. Leia o [problema 5 (memória RAM)](docs/05-problemas-conhecidos.md#5-cache-em-ram) antes de treinar com o dataset completo.
