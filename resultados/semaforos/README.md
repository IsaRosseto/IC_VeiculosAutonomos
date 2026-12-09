# `semaforos/` — detecção e cor do semáforo

[← resultados](../README.md)

O BDD100K anota o semáforo com o atributo `trafficLightColor`. No esquema do projeto ele vira quatro classes: **vermelho**, **amarelo**, **verde** e **apagado** (`none`, que inclui semáforos desligados e também os vistos de lado ou de costas, cuja cor não aparece). O semáforo vermelho relevante (à frente, acima do horizonte, grande o bastante, em 3 dos últimos 5 quadros) gera o comando de parada; o amarelo gera "reduzir".

## Dados

| Cor | Instâncias (treino) | Imagens (treino) | Instâncias (val) |
|---|---:|---:|---:|
| Vermelho | 46.098 | 18.643 | 6.602 |
| Amarelo | **3.416** | 2.048 | 510 |
| Verde | 79.374 | 29.193 | 11.421 |
| Apagado | 57.145 | 20.384 | 8.340 |

O amarelo é 13× mais raro que o vermelho. O apagado não é raro, mas é visualmente ambíguo. Mais em [`../dataset/`](../dataset/README.md).

## Detecção por cor (o detector decide a cor)

AP50 por cor na validação completa (10.000 imagens), com as quatro arquiteturas treinadas no BDD100K ([treino](../deteccao/treino_bdd100k/README.md)):

| Cor | YOLOv8n | YOLOv10n | YOLOv11n | YOLO26n |
|---|---:|---:|---:|---:|
| Vermelho | 0,281 | **0,303** | 0,259 | 0,243 |
| Amarelo | 0,068 | **0,076** | 0,059 | 0,046 |
| Verde | 0,390 | **0,397** | 0,369 | 0,341 |
| Apagado | 0,226 | **0,230** | 0,215 | 0,200 |

Mesmo repetindo 4× as imagens com amarelo no treino, o detector quase não aprende essa cor. O detector tem duas tarefas ao mesmo tempo (achar o semáforo e decidir a cor), e o sinal do amarelo se perde entre as dezenas de milhares de vermelhos e verdes.
