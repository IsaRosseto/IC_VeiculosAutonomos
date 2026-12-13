# `codigo/` — código-fonte do pipeline

[← Índice do repositório](../README.md)

Todos os comandos abaixo devem ser executados **de dentro desta pasta**.

## Pipeline final

```
codigo/
├── ic.py                         Linha de comando única (subcomandos abaixo)
├── percepcao/                    Pacote com os módulos, um subpacote por tema
│   ├── dados/
│   │   ├── classes.py            13 classes em português; semáforo separado por cor
│   │   └── bdd100k.py            Download, conversão JSON → YOLO, listas, subconjuntos, balanceamento
│   ├── deteccao/
│   │   ├── treino.py             Protocolo idêntico para as arquiteturas, várias sementes
│   │   ├── avaliacao.py          Tabelas I–IV, figura, Friedman + Wilcoxon
│   │   └── benchmark.py          Parâmetros, GFLOPs e latência
│   ├── semaforos/
│   │   ├── cor.py                Cor do semáforo por HSV
│   │   └── classificador.py      Classificador de cor (2º estágio) e AP50 por cor
│   ├── placas/
│   │   └── classificador.py      Tipo da placa (GTSRB + classe "outra")
│   ├── faixas/
│   │   ├── geometrica.py         Canny + Hough (clássico e proposto)
│   │   ├── sintetica.py          Cenas de pista com verdade de campo
│   │   ├── segmentacao.py        YOLO11n-seg + ajuste geométrico
│   │   └── avaliacao.py          Métricas (sintético e BDD100K)
│   └── sistema.py                Junção dos módulos e decisão (seguir / reduzir / parar)
├── testes/                       pytest
└── requirements.txt
```

| Quero... | Comando |
|---|---|
| Converter o BDD100K | `python ic.py converter --origem ./bdd100k` |
| Conferir os dados antes do treino longo | `python ic.py sanidade --data data/bdd100k_pt/data.yaml` |
| Treinar as 4 arquiteturas (3 sementes) | `python ic.py treinar --data data/bdd100k_pt/data_balanceado.yaml --sementes 0 1 2` |
| Validar os pesos treinados | `python ic.py avaliar --data data/bdd100k_pt/data.yaml` |
| Gerar tabelas, figura e estatística | `python ic.py relatorio` |
| Avaliar o módulo de faixa | `python ic.py faixa-sintetico` / `python ic.py faixa-bdd` |
| Medir custo computacional | `python ic.py benchmark --device 0` |
| Classificador de cor do semáforo | `python ic.py semaforos-preparar` → `semaforos-treinar` → `semaforos-avaliar` |
| Classificador de tipo de placa | `python ic.py placas-preparar` → `placas-treinar` → `placas-avaliar` |
| Segmentação de faixa | `python ic.py faixas-seg-preparar` → `faixas-seg-treinar` → `faixas-seg-avaliar` |
| Comparar as arquiteturas na mesma época de treino | `python ic.py comparar-epocas` |
| Avaliar a regra de decisão do semáforo (simulação) | `python ic.py decisao-simular` |
| Rodar o sistema integrado num vídeo ou pasta | `python ic.py rodar --pesos <detector> --pesos-placas <placas> --fonte video.mp4` |
| Treino completo na GPU até um horário-limite | `python rodar_rtx.py --ate 12:00` ([docs/10](../docs/10-rodar-na-rtx.md)) |
| Rodar os testes | `python -m pytest testes -q` |

Detalhes em [docs/08-pipeline-final.md](../docs/08-pipeline-final.md).

## Fase preliminar (registro)

O `train.py` e a pasta `scripts/` são da fase preliminar (YOLOv8m vs YOLOv10m, 10 classes originais do BDD100K). Esta pasta era chamada `IA-teste-main/` na versão original.

### Qual arquivo usar? (fase preliminar)

| Situação | Comando |
|---|---|
| Primeira vez, fazer tudo | `python train.py --source ./bdd100k` |
| Já converti, quero treinar e comparar | `python train.py --skip-convert` |
| Só quero (re)gerar a comparação | `python train.py --skip-convert --skip-train` |
| Só converter o dataset | `python scripts/convert_bdd100k.py --source ./bdd100k` |
| Treinar só um modelo | `python scripts/train_yolo.py --version v8` ⚠️ [problema 4](../docs/05-problemas-conhecidos.md#4-total_mem) |
| Comparar com imagens próprias | `python scripts/inference_compare.py --source pasta/ --skip-val` |
| Testar a conversão de caixas | `python scripts/test_convert_bbox.py` |

Todas as opções de cada script estão em [docs/03-como-executar.md](../docs/03-como-executar.md). O funcionamento interno, função por função, está em [docs/04-arquitetura-do-codigo.md](../docs/04-arquitetura-do-codigo.md).

## Pastas criadas aqui durante a execução

Nenhuma delas vai para o Git (veja o [`.gitignore`](../.gitignore)).

| Pasta | Criada por | Conteúdo |
|---|---|---|
| `bdd100k/` | você | Dataset original extraído do Kaggle |
| `data/bdd100k/` | etapa 2 | `data.yaml`, `labels/{train,val}/*.txt`, links `images/{train,val}` |
| `runs/detect/yolov8m_bdd100k/` | etapa 3 | Pesos, `results.csv`, `args.yaml`, gráficos do Ultralytics |
| `runs/detect/yolov10m_bdd100k/` | etapa 4 | Idem |
| `results/comparison/<data_hora>/` | etapa 5 | Gráfico, CSVs e `visual/` com as imagens lado a lado |
| `wandb/` | etapas 3–4 | Logs do Weights & Biases |
| `yolov8m.pt`, `yolov10m.pt` | etapas 3–4 | Pesos pré-treinados baixados pelo Ultralytics |

> Os resultados que valem a pena guardar (CSVs, imagens, `args.yaml`) podem ser copiados para [`../resultados/`](../resultados/) com uma pasta nova e uma linha na tabela do [resultados/README.md](../resultados/README.md).
