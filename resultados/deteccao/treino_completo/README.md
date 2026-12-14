# `deteccao/treino_completo/` — treino das quatro arquiteturas no BDD100K completo

[← detecção](../README.md)

YOLOv8n, YOLOv10n, YOLOv11n e YOLO26n treinados no **conjunto de treino completo** do BDD100K, com o esquema de 13 classes em português e **o mesmo tempo de treino** para os quatro, e avaliados nas 10.000 imagens de validação. É o experimento principal de comparação das arquiteturas; os pesos desta pasta são os usados no sistema integrado.

## Protocolo

| Item | Valor |
|---|---|
| Modelos | YOLOv8n, YOLOv10n, YOLOv11n, YOLO26n (pesos iniciais do COCO) |
| Treino | 69.863 imagens do BDD100K; lista balanceada com 76.007 entradas (imagens com semáforo amarelo repetidas 4×) |
| Critério de parada | mesmo tempo de treino para os quatro, na mesma GPU (cerca de 14 h no total, validação incluída); sem parada antecipada |
| Épocas resultantes | YOLOv8n 23 · YOLOv10n 15 · YOLOv11n 22 · YOLO26n 18 |
| Resolução, batch | 640×640, 16 |
| Otimizador | SGD, lr0 = 0,01, momento 0,937, weight decay 5e-4; mosaico desligado nas 2 últimas épocas |
| Aumento de dados | mosaico, espelhamento horizontal, HSV |
| Semente | 0 (uma execução por arquitetura), treino determinístico |
| Avaliação | 10.000 imagens de validação |
| GPU | NVIDIA GeForce RTX 4050 Laptop (6 GB) |

**Critério de parada.** O treino para por tempo, e não por número de épocas: as quatro redes tiveram o mesmo tempo de treino na mesma GPU, cerca de 14 h no total, com a validação de cada época incluída. Ao fim de cada época o Ultralytics recalcula quantas épocas cabem no tempo, pela duração média das épocas já feitas, e ajusta o decaimento da taxa de aprendizado a esse total. Fixar o mesmo número de épocas daria mais tempo de treino às redes mais lentas por iteração. Assim cada arquitetura recebe o mesmo custo computacional, e a comparação responde à pergunta prática "qual rede aprende mais com o mesmo recurso". Esse custo é medido em tempo nesta GPU e com esta implementação: o YOLOv8n e o YOLOv10n têm quase os mesmos GFLOPs de inferência, mas o YOLOv10n, que treina com duas cabeças de detecção, é mais lento por iteração. Por isso o número de épocas varia: o YOLOv8n fez 23 e o YOLOv10n, o mais lento por iteração, 15. Para separar o efeito da arquitetura do efeito das épocas, veja a [comparação na mesma época](#comparação-na-mesma-época).

Comando (de dentro de `codigo/`): `python rodar_rtx.py --ate HH:MM` ([docs/10](../../../docs/10-rodar-na-rtx.md)).

## Resultados (validação, 10.000 imagens)

Relatório gerado automaticamente: [`RESULTADOS.md`](RESULTADOS.md).

| Métrica | YOLOv8n | YOLOv10n | YOLOv11n | YOLO26n |
|---|---:|---:|---:|---:|
| mAP50 | **0,422** | 0,413 | 0,411 | 0,420 |
| mAP50-95 | **0,216** | 0,212 | 0,211 | 0,214 |
| Precision | 0,628 | 0,608 | 0,617 | **0,630** |
| Recall | 0,393 | 0,392 | 0,387 | **0,394** |
| AP50 placa de trânsito | **0,558** | 0,544 | 0,547 | 0,558 |
| AP50 semáforo vermelho | 0,459 | 0,449 | 0,442 | **0,460** |
| AP50 semáforo verde | 0,560 | 0,541 | 0,542 | **0,564** |
| AP50 semáforo amarelo | 0,200 | 0,203 | 0,191 | **0,226** |
| AP50 semáforo apagado | 0,402 | 0,387 | 0,383 | **0,402** |
| Parâmetros (M) | 3,1 | 2,7 | 2,6 | **2,5** |

![Métricas globais](fig_metricas_globais.png)

**Testes estatísticos** (AP50 das 13 classes): Friedman χ² = 17,00, p = 0,0007. Posto médio: YOLOv8n 1,65; YOLO26n 1,96; YOLOv10n 3,04; YOLOv11n 3,35. Wilcoxon pareado com Holm: YOLOv8n > YOLOv10n (p = 0,034) e YOLOv8n > YOLOv11n (p = 0,003); YOLOv8n × YOLO26n p = 0,64; os demais pares não são significativos (YOLO26n × YOLOv11n p = 0,061; YOLO26n × YOLOv10n p = 0,072).

## Comparação na mesma época

O `results.csv` de cada treino guarda o mAP na validação completa ao fim de cada época. A tabela compara as quatro redes na época 15, a última que todas completaram ([`comparacao_mesma_epoca.csv`](comparacao_mesma_epoca.csv), curvas em [`curvas_por_epoca.csv`](curvas_por_epoca.csv)):

| Modelo | Épocas totais | mAP50 na época 15 | mAP50-95 na época 15 | Taxa de aprendizado na época 15 |
|---|---:|---:|---:|---:|
| YOLOv8n | 23 | 0,413 | 0,210 | 0,0040 |
| YOLOv10n | 15 | 0,412 | **0,212** | 0,0008 |
| YOLOv11n | 22 | 0,401 | 0,205 | 0,0037 |
| YOLO26n | 18 | **0,417** | **0,212** | 0,0023 |

![mAP50 por época](fig_curvas_epoca.png)

- **YOLOv8n × YOLOv10n:** praticamente empatados na mesma época; nas 15 primeiras, cada um lidera em cerca de metade no mAP50. A vantagem final do YOLOv8n vem principalmente das 8 épocas a mais.
- **YOLOv8n × YOLOv11n:** o YOLOv11n fica abaixo em todas as épocas, com quase o mesmo número de épocas totais; a diferença é da arquitetura.
- **YOLO26n:** maior mAP50 na época 15 e à frente do YOLOv8n em 14 das 15 primeiras épocas.
- **Ressalva:** a taxa de aprendizado decai até a última época de cada treino e o mosaico desliga nas duas últimas. Na época 15 o YOLOv10n já terminou (taxa mínima, sem mosaico), o que o favorece; os demais ainda estão no meio da redução. A comparação é aproximada, e o `results.csv` não guarda o AP por classe, então os testes estatísticos ficam só no resultado final.

```bash
python ic.py comparar-epocas          # de dentro de codigo/
```

## Leitura

- **YOLOv8n e YOLO26n formam o grupo de melhor desempenho**, sem diferença significativa entre si. O YOLOv8n tem o maior mAP50 e mAP50-95; o YOLO26n tem a maior Precision e Recall globais, o melhor AP50 em todas as cores de semáforo e é o mais compacto.
- YOLOv10n e YOLOv11n ficam abaixo, e o YOLOv8n é significativamente melhor que ambos.
- O **semáforo amarelo** continua sendo a classe mais difícil (AP50 0,19–0,23), embora tenha mais que dobrado em relação ao treino com 8.000 imagens ([`../treino_bdd100k/`](../treino_bdd100k/README.md)); o YOLO26n é o melhor nela.
- Em relação ao treino com 8.000 imagens e 6 épocas, o mAP50 subiu de 0,27–0,30 para 0,41–0,42 e a ordem entre arquiteturas mudou (lá o YOLOv10n liderava): com mais dados e mais iterações, as diferenças entre redes mudam, o que reforça a importância de comparar sob o mesmo protocolo.

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `RESULTADOS.md`, `tabela*.csv`, `estatistica.json`, `fig_metricas_globais.png` | Tabelas I–IV, testes estatísticos e figura |
| `<modelo>_s0/pesos/best.pt` | Pesos treinados (5–6 MB) |
| `<modelo>_s0/avaliacao.json` | Métricas globais e por classe na validação completa |
| `<modelo>_s0/results.csv`, `results.png` | Curvas de treino por época |
| `<modelo>_s0/args.yaml`, `concluido.json` | Parâmetros exatos do treino e ambiente |
