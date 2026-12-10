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

AP50 por cor na validação completa (10.000 imagens), com as quatro arquiteturas treinadas no BDD100K completo com o mesmo tempo de treino ([treino](../deteccao/treino_completo/README.md)):

| Cor | YOLOv8n | YOLOv10n | YOLOv11n | YOLO26n |
|---|---:|---:|---:|---:|
| Vermelho | 0,459 | 0,449 | 0,442 | **0,460** |
| Amarelo | 0,200 | 0,203 | 0,191 | **0,226** |
| Verde | 0,560 | 0,541 | 0,542 | **0,564** |
| Apagado | **0,402** | 0,387 | 0,383 | **0,402** |

O YOLO26n é o melhor em todas as cores. O amarelo continua sendo a cor mais difícil: mesmo com as imagens repetidas 4× no treino, tem AP50 bem abaixo das demais.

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

Mesmas caixas e confianças do detector para os três métodos; muda só a cor atribuída. AP50 calculado com a mesma implementação para as três colunas (interpolação de todos os pontos, IoU 0,5); os valores devem ser comparados dentro de cada tabela.

**Detector YOLOv8n treinado no BDD100K completo** ([treino](../deteccao/treino_completo/README.md)). Arquivo: [`ap50_por_cor.json`](ap50_por_cor.json).

| Cor | Detector | HSV | Classificador |
|---|---:|---:|---:|
| Vermelho | **0,450** | 0,365 | 0,422 |
| Amarelo | **0,166** | 0,027 | 0,154 |
| Verde | 0,554 | 0,426 | **0,563** |
| Apagado | **0,397** | 0,117 | 0,394 |
| Média | **0,392** | 0,234 | 0,383 |

**Detector YOLOv10n treinado com 8.000 imagens** ([treino](../deteccao/treino_bdd100k/README.md)). Arquivo: [`ap50_por_cor_treino_8000.json`](ap50_por_cor_treino_8000.json).

| Cor | Detector | HSV | Classificador |
|---|---:|---:|---:|
| Vermelho | **0,308** | 0,276 | 0,307 |
| Amarelo | 0,035 | 0,015 | **0,076** |
| Verde | 0,405 | 0,349 | **0,424** |
| Apagado | 0,223 | 0,059 | **0,234** |
| Média | 0,243 | 0,175 | **0,260** |

- Com o detector treinado em poucos dados, o classificador de cor ajuda: dobra o AP50 do amarelo e melhora a média.
- Com o detector treinado no conjunto completo, o próprio detector decide a cor melhor: o classificador fica um pouco abaixo na média (0,383 contra 0,392), pior no vermelho e no amarelo, e só ligeiramente melhor no verde. Com mais dados, o detector aprende a cor junto com a localização e o segundo estágio deixa de compensar.
- O HSV é muito pior que o detector nos dois casos, sobretudo no apagado.
- Por isso o sistema integrado usa a cor do próprio detector; o classificador fica disponível (`--pesos-cor`) para detectores treinados com poucos dados.

## Como reproduzir

```bash
cd codigo
python ic.py semaforos-preparar
python ic.py semaforos-treinar
python ic.py semaforos-avaliar --pesos-detector ../resultados/deteccao/treino_completo/v8n_s0/pesos/best.pt \
    --pesos-cor ../resultados/semaforos/pesos/cor_semaforo.pt
# no sistema completo (opcional; com o detector do treino completo, a cor do detector é melhor):
python ic.py rodar --pesos <detector> --pesos-cor ../resultados/semaforos/pesos/cor_semaforo.pt --fonte video.mp4
```

Pesos do classificador: [`pesos/cor_semaforo.pt`](pesos/cor_semaforo.pt). Curvas de treino em [`treino_classificador/`](treino_classificador/).
