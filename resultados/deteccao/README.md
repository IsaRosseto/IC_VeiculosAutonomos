# `deteccao/` — comparação das arquiteturas YOLO

[← resultados](../README.md)

Detecção de objetos no BDD100K com o esquema de 13 classes em português (pedestre, veículos, `placa_transito` e o semáforo separado em quatro cores). Esta pasta reúne o que compara as **arquiteturas** entre si; a análise específica de cada tipo de objeto está em [`../semaforos/`](../semaforos/README.md) e [`../placas/`](../placas/README.md).

| Pasta | Conteúdo |
|---|---|
| [`treino_cpu_nano/`](treino_cpu_nano/README.md) | YOLOv8n, YOLOv10n, YOLOv11n e YOLO26n treinados com o mesmo protocolo no BDD100K (8.000 imagens, 6 épocas, CPU) e avaliados nas 10.000 imagens de validação. Tabelas I–IV, testes estatísticos e pesos `best.pt` |
| [`custo_computacional/`](custo_computacional/) | Parâmetros, GFLOPs e latência das versões "m" (as do artigo) e "n" |

## Treino das quatro arquiteturas (versão nano)

| Métrica | YOLOv8n | YOLOv10n | YOLOv11n | YOLO26n |
|---|---:|---:|---:|---:|
| mAP50 | 0,282 | **0,295** | 0,268 | 0,280 |
| mAP50-95 | 0,138 | **0,148** | 0,131 | 0,142 |
| Precision | 0,490 | **0,491** | 0,460 | 0,469 |
| Recall | 0,294 | **0,309** | 0,294 | 0,295 |

Friedman (AP50 das 13 classes): p = 0,0004. Pelo Wilcoxon com correção de Holm, o YOLOv10n é significativamente melhor que o YOLOv8n e o YOLOv11n. Detalhes, por classe, em [`treino_cpu_nano/`](treino_cpu_nano/README.md).

É um experimento complementar ao do artigo (versões "m", 70.000 imagens, 100 épocas, GPU): modelo menor, 11% das imagens e 6 épocas, por isso o mAP é bem mais baixo. A ordem entre as arquiteturas também pode mudar com o tamanho do modelo e o tempo de treino; o YOLOv11n ficou em último aqui, enquanto o YOLOv11m foi o melhor no artigo.

## Custo computacional

CPU Intel Xeon 2,3 GHz (3 threads), imagem de 1280×720 redimensionada pelo Ultralytics, 20 repetições após 5 de aquecimento. Parâmetros e GFLOPs dos pesos pré-treinados no COCO (80 classes); com as 13 classes do projeto só a cabeça de detecção muda e os números caem um pouco. Dados em [`custo_computacional/benchmark_cpu.csv`](custo_computacional/benchmark_cpu.csv).

| Modelo | Parâmetros (M) | GFLOPs (640) | Latência 640 (ms) | FPS 640 | Latência 320 (ms) | FPS 320 |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv8m | 25,9 | 79,3 | 132,9 | 7,5 | 43,8 | 22,8 |
| YOLOv10m | **16,6** | **64,6** | **106,8** | **9,4** | **40,4** | **24,8** |
| YOLOv11m | 20,1 | 68,6 | 143,7 | 7,0 | 49,3 | 20,3 |
| YOLO26m | 21,9 | 75,6 | 138,4 | 7,2 | 48,0 | 20,8 |
| YOLOv8n | 3,2 | 8,9 | 27,0 | 37,1 | 12,3 | 81,2 |
| YOLOv10n | 2,8 | 8,8 | 26,1 | 38,3 | 12,2 | 82,2 |
| YOLOv11n | 2,6 | 6,7 | 26,2 | 38,1 | 12,5 | 80,3 |
| YOLO26n | **2,6** | **6,2** | 27,1 | 36,9 | 12,2 | 81,8 |

- Entre as versões "m", o **YOLOv10m** é o mais leve (16,6 M parâmetros) e o mais rápido; o YOLOv8m é o mais pesado (25,9 M).
- O **YOLO26m tem 21,9 M parâmetros**, não ~26,0 M como está no artigo; o YOLOv11m tem 20,1 M. A diferença entre os dois é de ~1,8 M (≈ 9%).
- Para medir na GPU: `python ic.py benchmark --device 0`.

## Como reproduzir

```bash
cd codigo
python ic.py subconjunto --n-treino 8000 --n-val 1000 --semente 0
python ic.py treinar --data data/bdd100k_pt/data_sub8000.yaml --modelos v8n v10n v11n 26n --epochs 6 --device cpu --projeto runs/cpu_sub8000
python ic.py avaliar --data data/bdd100k_pt/data.yaml --runs runs/cpu_sub8000 --saida resultados_cpu_sub8000
python ic.py relatorio --saida resultados_cpu_sub8000
python ic.py benchmark --modelos v8m v10m v11m 26m v8n v10n v11n 26n --imgsz 640 320 --device cpu
```

Para o treino completo (versões "m", 100 épocas, todas as imagens, várias sementes) basta trocar o `data`, os modelos, as épocas e o `--device` — ver [docs/09](../../docs/09-pipeline-final.md).
