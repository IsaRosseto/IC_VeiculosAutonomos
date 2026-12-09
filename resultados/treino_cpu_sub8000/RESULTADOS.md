# Resultados — 1 semente(s) por arquitetura (0)

Valores no conjunto de validação. Com mais de uma semente: média ± desvio-padrão. Em negrito, o melhor valor de cada linha.

## Tabela I — Métricas globais

| | YOLOv8n | YOLOv10n | YOLOv11n | YOLO26n |
|---|---:|---:|---:|---:|
| mAP50 | 0,282 | **0,295** | 0,268 | 0,280 |
| mAP50-95 | 0,138 | **0,148** | 0,131 | 0,142 |
| Precision | 0,490 | **0,491** | 0,460 | 0,469 |
| Recall | 0,294 | **0,309** | 0,294 | 0,295 |
| Tempo de treino (h) | **2,2** | 2,9 | 2,6 | 2,9 |
| Parâmetros (M) | 3,1 | 2,7 | 2,6 | **2,5** |

![Métricas globais](fig_metricas_globais.png)

## Tabela II — AP50 por classe

| | YOLOv8n | YOLOv10n | YOLOv11n | YOLO26n |
|---|---:|---:|---:|---:|
| Placa de trânsito | 0,397 | **0,404** | 0,390 | 0,390 |
| Semáforo vermelho | 0,281 | **0,303** | 0,259 | 0,243 |
| Semáforo verde | 0,390 | **0,397** | 0,369 | 0,341 |
| Semáforo amarelo | 0,068 | **0,076** | 0,059 | 0,046 |
| Semáforo apagado | 0,226 | **0,230** | 0,215 | 0,200 |
| Média simples (macro) | 0,272 | **0,282** | 0,258 | 0,244 |
| Global (todas as classes) | 0,282 | **0,295** | 0,268 | 0,280 |

## Tabela III — Precision por classe

| | YOLOv8n | YOLOv10n | YOLOv11n | YOLO26n |
|---|---:|---:|---:|---:|
| Placa de trânsito | **0,545** | 0,534 | 0,502 | 0,516 |
| Semáforo vermelho | 0,389 | **0,424** | 0,390 | 0,373 |
| Semáforo verde | 0,443 | 0,454 | 0,435 | **0,466** |
| Semáforo amarelo | 0,173 | **0,242** | 0,107 | 0,114 |
| Semáforo apagado | **0,508** | 0,461 | 0,427 | 0,401 |
| Média simples (macro) | 0,411 | **0,423** | 0,372 | 0,374 |
| Global (todas as classes) | 0,490 | **0,491** | 0,460 | 0,469 |

## Tabela IV — Recall por classe

| | YOLOv8n | YOLOv10n | YOLOv11n | YOLO26n |
|---|---:|---:|---:|---:|
| Placa de trânsito | 0,385 | 0,398 | **0,399** | 0,391 |
| Semáforo vermelho | **0,376** | 0,369 | 0,327 | 0,328 |
| Semáforo verde | 0,473 | **0,479** | 0,457 | 0,393 |
| Semáforo amarelo | 0,104 | 0,073 | **0,153** | 0,043 |
| Semáforo apagado | 0,202 | **0,222** | 0,219 | 0,209 |
| Média simples (macro) | 0,308 | 0,308 | **0,311** | 0,273 |
| Global (todas as classes) | 0,294 | **0,309** | 0,294 | 0,295 |

## Testes estatísticos (AP50 por classe e semente)

Blocos (classe × semente): 13. Posto médio (1 = melhor): YOLOv10n 1.42, YOLO26n 2.50, YOLOv8n 2.58, YOLOv11n 3.50

Friedman: χ² = 18.30, p = 0.0004.

| Par | Diferença mediana | p (Holm) | Significativo (α = 0,05) |
|---|---:|---:|:---:|
| YOLOv8n × YOLOv10n | -0.008 | 0.0269 | sim |
| YOLOv8n × YOLOv11n | +0.011 | 0.0269 | sim |
| YOLOv8n × YOLO26n | -0.002 | 1.0000 | não |
| YOLOv10n × YOLOv11n | +0.026 | 0.0029 | sim |
| YOLOv10n × YOLO26n | +0.013 | 0.1567 | não |
| YOLOv11n × YOLO26n | -0.005 | 0.4062 | não |
