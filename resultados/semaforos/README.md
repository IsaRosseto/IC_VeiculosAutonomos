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

## Cor decidida por um classificador (segundo estágio)

O detector localiza o semáforo e um classificador YOLO11n-cls (entrada 64×64) decide a cor a partir do recorte da caixa, ampliado em 15%. O classificador foi treinado com recortes das caixas anotadas no treino do BDD100K, limitados a 6.000 por cor para equilibrar as classes (o amarelo usou os 3.234 recortes com lado ≥ 12 px), por 15 épocas. Antes de classificar, as caixas de semáforo sobrepostas (IoU ≥ 0,6) são agrupadas sem considerar a cor, mantendo a de maior confiança. Como comparação, foi avaliada a heurística HSV de [`codigo/percepcao/semaforos/cor.py`](../../codigo/percepcao/semaforos/cor.py).

### Acurácia da cor com o semáforo já localizado

Recortes das caixas anotadas na validação (1.500 por cor; 483 de amarelo). Arquivo: [`acuracia_recortes.json`](acuracia_recortes.json).

| Cor | Classificador | HSV |
|---|---:|---:|
| Vermelho | **83,9%** | 68,6% |
| Amarelo | **74,3%** | 67,5% |
| Verde | **96,3%** | 71,9% |
| Apagado | **88,4%** | 35,1% |
| Global | **88,1%** | 59,4% |

O erro mais comum do classificador é a confusão entre vermelho e amarelo (21% dos amarelos saem como vermelho e 12% dos vermelhos como amarelo), cores de matiz próximo e frequentemente saturadas pelo brilho da lâmpada. O HSV falha principalmente no apagado, porque o BDD100K marca como "sem cor" também os semáforos vistos de lado, nos quais a lâmpada acesa aparece.

![Exemplos de recortes e a cor prevista](exemplos_cor.jpg)

*Recortes da validação por cor anotada (linhas) e cor prevista pelo classificador (verde = acerto, vermelho = erro).*

### AP50 por cor na validação completa (10.000 imagens)

Mesmas caixas e confianças do detector (YOLOv10 treinado no BDD100K) para os três métodos; muda só a cor atribuída. AP50 calculado com a mesma implementação para as três colunas (interpolação de todos os pontos, IoU 0,5); os valores devem ser comparados dentro desta tabela. Arquivo: [`ap50_por_cor.json`](ap50_por_cor.json).

| Cor | Detector | HSV | Classificador |
|---|---:|---:|---:|
| Vermelho | **0,308** | 0,276 | 0,307 |
| Amarelo | 0,035 | 0,015 | **0,076** |
| Verde | 0,405 | 0,349 | **0,424** |
| Apagado | 0,223 | 0,059 | **0,234** |
| Média | 0,243 | 0,175 | **0,260** |

- O classificador **dobra o AP50 do amarelo** (0,035 → 0,076) e melhora verde e apagado; o vermelho fica igual.
- O HSV é pior que o próprio detector em todas as cores.
- O AP50 continua limitado pela localização: semáforos muito pequenos ou não detectados não são recuperados pelo classificador.

## Como reproduzir

```bash
cd codigo
python ic.py semaforos-preparar
python ic.py semaforos-treinar
python ic.py semaforos-avaliar --pesos-detector ../resultados/deteccao/treino_bdd100k/v10n_s0/pesos/best.pt \
    --pesos-cor ../resultados/semaforos/pesos/cor_semaforo.pt
# no sistema completo:
python ic.py rodar --pesos <detector> --pesos-cor ../resultados/semaforos/pesos/cor_semaforo.pt --fonte video.mp4
```

Pesos do classificador: [`pesos/cor_semaforo.pt`](pesos/cor_semaforo.pt). Curvas de treino em [`treino_classificador/`](treino_classificador/).
