# Percepção visual para detecção de faixas, placas e semáforos em veículos autônomos

Projeto de Iniciação Científica do **Centro Universitário FEI** (Departamento de Ciência da Computação).

| | |
|---|---|
| **Aluna** | Isabella Vieira Silva Rosseto — `unifirosseto@fei.edu.br` |
| **Orientador** | Prof. Danilo Hernani Perico — `dperico@fei.edu.br` |
| **Bolsa** | PBIC [PBIC077/25], vigência 02/2026 a 12/2026 |
| **Aplicação** | Veículos autônomos em escala reduzida (RoboRacer) |
| **Dados** | BDD100K (70.000 treino / 10.000 validação) e GTSRB (placas) |

Sistema de percepção visual que, a partir de uma câmera, detecta **semáforos** e decide a sua cor, detecta **placas** e reconhece o seu tipo, e estima a posição do veículo em relação à **faixa**. A detecção compara quatro arquiteturas YOLO (v8, v10, v11 e 26) sob o mesmo protocolo e o mesmo tempo de treino.

```mermaid
flowchart LR
    Q[Quadro da câmera] --> D[Detector YOLO<br/>13 classes]
    Q --> F[Módulo de faixa<br/>geométrico ou segmentação]
    D -->|semáforos| C1[Classificador<br/>de cor]
    D -->|placas| C2[Classificador do<br/>tipo de placa]
    C1 --> X[Decisão<br/>seguir / reduzir / parar]
    C2 --> X
    F -->|δ e desvio de base| X
```

---

## Resultados

Cada tema tem uma pasta em [`resultados/`](resultados/README.md) com protocolo, tabelas, análise, pesos e comandos para reproduzir.

### Semáforos — [`resultados/semaforos/`](resultados/semaforos/README.md)

O detector separa o semáforo em quatro cores (vermelho, amarelo, verde e apagado). Treinado no BDD100K completo, o YOLO26 tem o melhor AP50 em todas as cores (vermelho 0,460; verde 0,564; amarelo 0,226). Também foi avaliado um classificador de cor em segundo estágio: acerta 88,1% das cores com o semáforo já localizado (HSV: 59,4%) e dobra o AP50 do amarelo quando o detector é treinado com poucos dados, mas não supera a cor decidida pelo detector treinado no conjunto completo.

![Recortes de semáforo e cor prevista](resultados/semaforos/exemplos_cor.jpg)

### Placas — [`resultados/placas/`](resultados/placas/README.md)

O detector encontra a placa e um classificador diz qual é (43 tipos do GTSRB + uma classe para placas fora do catálogo). **97,2%** de acerto no teste oficial do GTSRB. Em placas reais do BDD100K, a classe extra reduz os falsos reconhecimentos de 587 para 12. A placa **pare** gera parada e o **limite de velocidade** fica registrado.

| | |
|---|---|
| ![Pare](resultados/placas/deteccoes_bdd/bb437280-03a2bf81.jpg) | ![Dê a preferência](resultados/placas/deteccoes_bdd/b7a8e795-06dce576.jpg) |
| **Pare** → comando `PARAR` | **Dê a preferência** → segue |

### Faixas — [`resultados/faixas/`](resultados/faixas/README.md)

Três versões avaliadas: o método clássico (Canny + Hough), o geométrico proposto (máscara de cor, ajuste robusto, filtragem temporal) e uma variante com segmentação das marcações (YOLO11n-seg). Em imagens reais do BDD100K, a segmentação acerta o desvio em **71%** das imagens (clássico: 29%) e reduz o erro mediano da borda de 94 para **23 px**. Em cenas sintéticas, o método geométrico proposto reduz o erro com sombras de 0,114 para 0,007 e mantém o sinal em 98% dos quadros com a faixa oculta.

![Clássico, proposto e segmentação no BDD100K](resultados/faixas/segmentacao_bdd/comparacao.jpg)

### Comparação das arquiteturas — [`resultados/deteccao/`](resultados/deteccao/README.md)

As quatro redes treinadas no BDD100K completo (69.863 imagens) com **o mesmo tempo de treino** e avaliadas nas 10.000 imagens de validação:

| Métrica | YOLOv8 | YOLOv10 | YOLOv11 | YOLO26 |
|---|---:|---:|---:|---:|
| mAP50 | **0,422** | 0,413 | 0,411 | 0,420 |
| mAP50-95 | **0,216** | 0,212 | 0,211 | 0,214 |
| Precision | 0,628 | 0,608 | 0,617 | **0,630** |
| Recall | 0,393 | 0,392 | 0,387 | **0,394** |
| AP50 placa de trânsito | **0,558** | 0,544 | 0,547 | **0,558** |
| AP50 semáforo vermelho | 0,459 | 0,449 | 0,442 | **0,460** |
| AP50 semáforo amarelo | 0,200 | 0,203 | 0,191 | **0,226** |

Friedman p = 0,0007; pelo Wilcoxon com correção de Holm, o **YOLOv8** é significativamente melhor que o YOLOv10 e o YOLOv11 e **empata com o YOLO26**, que tem o melhor AP50 em todas as cores de semáforo e é o mais compacto.

Critério de parada: **o mesmo tempo de treino para as quatro redes**, na mesma GPU; por isso o número de épocas variou (23, 15, 22 e 18). Na **época 15**, a última comum a todas, o YOLOv8 e o YOLOv10 ficam praticamente empatados (mAP50 0,413 × 0,412), e o YOLO26 lidera (0,417): a vantagem do YOLOv8 sobre o YOLOv10 vem principalmente das épocas a mais. Ver a [comparação na mesma época](resultados/deteccao/treino_completo/README.md#comparação-na-mesma-época).

Pesos `best.pt` dos quatro modelos em [`resultados/deteccao/treino_completo/`](resultados/deteccao/treino_completo/README.md).

### Sistema integrado — [`resultados/sistema_integrado/`](resultados/sistema_integrado/README.md)

| | |
|---|---|
| ![Parar](resultados/sistema_integrado/yolov8n_bdd/compare_011_bf054de4-025bb1c3.jpg) | ![Seguir](resultados/sistema_integrado/yolov8n_bdd/compare_017_c685aea9-bdeca101.jpg) |
| Semáforos vermelhos à frente → **parar** | Semáforo verde → **seguir** |

---

## Estrutura do repositório

```
IC_VeiculosAutonomos/
├── README.md
├── codigo/
│   ├── ic.py                  ← linha de comando única (dados, treino, avaliação, semáforos, placas, faixas)
│   ├── percepcao/
│   │   ├── dados/             ← classes em português, conversão do BDD100K
│   │   ├── deteccao/          ← treino, avaliação e custo das arquiteturas YOLO
│   │   ├── semaforos/         ← cor do semáforo (HSV e classificador)
│   │   ├── placas/            ← tipo da placa (GTSRB + "outra")
│   │   ├── faixas/            ← geométrico, cenas sintéticas, segmentação, avaliação
│   │   └── sistema.py         ← junção dos módulos e decisão
│   ├── testes/
│   └── requirements.txt
├── resultados/
│   ├── dataset/               ← estatísticas do BDD100K convertido
│   ├── deteccao/              ← comparação das arquiteturas e custo computacional
│   ├── semaforos/             ← classificador de cor, AP50 por cor
│   ├── placas/                ← classificador do tipo de placa
│   ├── faixas/                ← geométrico (sintético e BDD100K) e segmentação
│   ├── sistema_integrado/     ← imagens com todos os módulos
│   └── anteriores/            ← primeiras execuções (registro)
└── docs/                      ← relatório final, instalação, execução, arquitetura do código, glossário
```

## Documentação

| Quero... | Vá para |
|---|---|
| **Ler o relatório final** | [docs/relatorio_final/](docs/relatorio_final/Relatorio_Final_IC_Isabella_Rosseto.pdf) (PDF e `.docx`) |
| Entender o objetivo, o dataset e os modelos | [docs/01-visao-geral.md](docs/01-visao-geral.md) |
| Preparar o ambiente | [docs/02-instalacao.md](docs/02-instalacao.md) |
| Rodar o pipeline (todos os comandos) | [docs/08-pipeline-final.md](docs/08-pipeline-final.md) |
| **Rodar o treino completo na GPU até um horário-limite** | [docs/10-rodar-na-rtx.md](docs/10-rodar-na-rtx.md) |
| Ver o índice dos resultados | [docs/09-resultados.md](docs/09-resultados.md) |
| Entender termos como mAP, IoU, época, batch | [docs/06-glossario.md](docs/06-glossario.md) |
| Ver a lista de problemas encontrados e corrigidos | [docs/05-problemas-conhecidos.md](docs/05-problemas-conhecidos.md) |

## Início rápido

```bash
git clone https://github.com/IsaRosseto/IC_VeiculosAutonomos.git
cd IC_VeiculosAutonomos
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r codigo/requirements.txt
cd codigo

# dados (token da API do Kaggle em ~/.kaggle/kaggle.json)
python ic.py baixar --destino ./bdd100k
python ic.py converter --origem ./bdd100k --destino ./data/bdd100k_pt

# detecção
python ic.py treinar   --data ./data/bdd100k_pt/data_balanceado.yaml --modelos v8n v10n v11n 26n
python ic.py avaliar   --data ./data/bdd100k_pt/data.yaml --runs runs/ic --saida resultados_finais
python ic.py relatorio --saida resultados_finais

# sistema completo com os pesos já treinados deste repositório
python ic.py rodar --pesos ../resultados/deteccao/treino_completo/v8n_s0/pesos/best.pt \
    --pesos-placas ../resultados/placas/pesos/placas_44_classes.pt \
    --fonte video.mp4 --saida saida.mp4
```

Testes: `cd codigo && python -m pytest testes -q`.
