# `placas/` — reconhecimento do tipo de placa

[← resultados](../README.md)

O BDD100K tem uma única classe "traffic sign": o detector acha **onde** está a placa, mas não **qual** é. Para isso o sistema tem um segundo estágio. O YOLO detecta a `placa_transito`, a caixa é recortada com 10% de margem e um classificador (YOLO11n-cls) diz o tipo da placa.

```
quadro → YOLOv10n (detecção) → caixa "placa_transito" → recorte → YOLO11n-cls → "pare" / "dê a preferência" / "limite 60" / ... / "desconhecida"
```

- **Pare:** gera o comando `parar` por ~1 s (30 quadros) e só volta a valer depois que a placa some de vista. Para disparar, a placa precisa aparecer em 2 dos últimos 5 quadros, ter altura ≥ 2% do quadro e estar à frente ou à direita.
- **Limite de velocidade:** o valor fica memorizado e é enviado ao controlador (`limite_velocidade`).
- Os demais tipos aparecem na saída e no log (`placa`).

## Dados de treino

| Fonte | Uso |
|---|---|
| **GTSRB** (German Traffic Sign Recognition Benchmark, Kaggle, CC0): 43 tipos, 39.209 imagens de treino e 12.630 de teste | Os 43 tipos de placa. Segue a Convenção de Viena, base também da sinalização brasileira (pare octogonal, limite em círculo com borda vermelha, dê a preferência em triângulo invertido) |
| **BDD100K**: 4.400 recortes de placas reais do *treino* | 44ª classe, **"outra"**: placas fora do catálogo (nome de rua, sentido único, advertência americana, propaganda). Recortes que o classificador de 43 classes via como pare, dê a preferência ou sentido proibido com confiança ≥ 0,9 ficaram de fora (127) |

A validação do GTSRB é separada **por placa física** (cada *track* de ~30 fotos da mesma placa fica inteiro no treino ou na validação). O espelhamento horizontal do aumento de dados foi **desligado**, porque trocaria "vire à esquerda" por "vire à direita".

Treino: YOLO11n-cls (pré-treinado no ImageNet), 64×64 px, 15 épocas, batch 128, CPU (~20 min). Curvas em [`treino_classificador/`](treino_classificador/).

```bash
python ic.py placas-preparar --origem <pasta do GTSRB extraído>
python ic.py placas-treinar --epochs 15
python ic.py placas-avaliar --pesos runs/placas/yolo11n_cls_gtsrb/weights/best.pt
python ic.py rodar --pesos <detector best.pt> --pesos-placas <classificador best.pt> --fonte video.mp4
```

## Resultados

### Teste oficial do GTSRB (12.630 imagens)

| Modelo | Acurácia | Acurácia média por classe | Aceitas com confiança ≥ 0,6 | Acurácia nas aceitas | Pare |
|---|---:|---:|---:|---:|---:|
| 43 classes (só GTSRB) | **97,2%** | 96,2% | 98,5% | 98,1% | 100% (270/270) |
| **44 classes (+ "outra")** | **97,2%** | 96,2% | 98,4% | 98,0% | 98,9% (267/270) |

- Referência da literatura para esse benchmark: humanos ~98,8%; as melhores CNNs passam de 99%. Para um modelo nano com entrada de 64 px treinado em CPU, 97,2% é um bom resultado.
- 14 dos 43 tipos têm 100% de acerto. Os piores são pista irregular (75,8%), pedestres (76,7%) e neve/gelo (79,3%), todos triângulos de advertência com pictogramas pequenos que se confundem entre si em 64 px.
- Incluir a classe "outra" não piorou o GTSRB: só 5 das 12.630 imagens de teste foram para "outra".

Arquivos: [`modelo_43/avaliacao_gtsrb.json`](modelo_43/avaliacao_gtsrb.json) e [`modelo_44/avaliacao_gtsrb.json`](modelo_44/avaliacao_gtsrb.json), com acurácia por classe e matriz de confusão.

### Placas reais do BDD100K (validação, fora do domínio do GTSRB)

O detector YOLOv10n encontrou 1.412 placas (lado ≥ 16 px) em 1.500 imagens de validação do BDD100K. A maioria é americana e **não existe** no catálogo do GTSRB. O comportamento correto, portanto, é responder "desconhecida" para a maioria delas.

| | 43 classes | 44 classes |
|---|---:|---:|
| Placas reconhecidas como algum tipo (confiança ≥ 0,6) | 587 de 1.412 | **12 de 1.412** |

Sem a classe "outra", o classificador força placas desconhecidas para o tipo mais parecido com confiança alta. Por exemplo, a advertência americana (losango amarelo) vira "via preferencial", que também é um losango amarelo. Com a classe "outra", isso praticamente some.

**Verificação visual da placa pare.** Conferi um a um os 24 recortes que o modelo de 43 classes chamava de "pare" com confiança ≥ 0,9 ([imagem](verificacao_pare_bdd.jpg)). Só 8 eram placas STOP de verdade.

| | Previstas como pare | Corretas | Precisão | Placas STOP encontradas |
|---|---:|---:|---:|---:|
| 43 classes | 24 | 8 | 33% | 8 de 8 |
| 44 classes | 5 | 5 | **100%** | 5 de 8 |

O modelo de 44 classes troca sensibilidade por precisão: perde 3 placas STOP (uma escura e sem cor, uma cortada na borda de cima com a placa "ALL WAY" embaixo e uma desfocada), mas não para por causa de letreiro, propaganda ou placa de obra. Para um veículo, uma parada falsa a cada placa desconhecida tornaria o sistema inutilizável. A amostra é pequena (8 placas STOP), então os percentuais são indicativos.

## Exemplos (sistema completo em imagens reais do BDD100K)

Pasta [`deteccoes_bdd/`](deteccoes_bdd/): as 11 imagens em que o classificador reconheceu algum tipo, com o comando gerado (`log.csv`).

| | |
|---|---|
| ![Pare](deteccoes_bdd/bb437280-03a2bf81.jpg) | ![Pare à noite](deteccoes_bdd/b7bcc17a-8838a45e.jpg) |
| **Pare** (STOP) → comando `PARAR` | **Pare** à noite → `PARAR` |
| ![Dê a preferência](deteccoes_bdd/b7a8e795-06dce576.jpg) | ![Sentido proibido](deteccoes_bdd/b42df626-73f78ba9.jpg) |
| **Dê a preferência** (YIELD) → segue | **Sentido proibido** → segue (informativo) |

## Limitações e próximos passos

- O GTSRB é alemão. A forma e a cor das placas brasileiras seguem o mesmo padrão, mas há diferenças (por exemplo, o texto "PARE" em vez de "STOP" e alguns pictogramas). Para a RoboRacer, o ideal é acrescentar algumas centenas de fotos das placas usadas na pista, rotuladas por tipo, e retreinar (`placas-treinar`). O pipeline já está pronto para isso: basta uma pasta por tipo em `data/placas_gtsrb/train/`.
- A avaliação em placas reais do BDD100K é qualitativa e pequena, porque o BDD não rotula o tipo da placa.
- O limite de velocidade só é lido de placas circulares (padrão europeu/brasileiro). As placas retangulares americanas ("SPEED LIMIT 30") caem em "outra".

Pesos do classificador: [`pesos/placas_44_classes.pt`](pesos/placas_44_classes.pt) (3 MB).
