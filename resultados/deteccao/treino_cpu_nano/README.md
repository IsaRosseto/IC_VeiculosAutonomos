# `deteccao/treino_cpu_nano/` — treino das 4 arquiteturas (versão nano) no BDD100K, em CPU

[← resultados](../../README.md)

Experimento complementar ao artigo: as quatro arquiteturas comparadas, em versão **nano**, treinadas no BDD100K real com o esquema de 13 classes em português, sob o mesmo protocolo. Foi feito numa máquina **sem GPU** (4 núcleos de CPU), por isso usa um subconjunto do treino e poucas épocas.

> [!IMPORTANT]
> Este **não** é o treino do artigo (versões "m", 70.000 imagens, 100 épocas, RTX 4060). O mAP fica bem abaixo porque o modelo é menor, viu 11% das imagens e treinou 6 épocas em vez de 100. Serve para (1) comparar as arquiteturas com dados reais e protocolo controlado, num regime de pouca computação, próximo ao de uma plataforma embarcada, e (2) validar o pipeline de ponta a ponta no BDD100K.

## Protocolo

| Item | Valor |
|---|---|
| Modelos | YOLOv8n, YOLOv10n, YOLOv11n, YOLO26n (pesos iniciais do COCO) |
| Treino | 8.000 imagens sorteadas do treino do BDD100K (semente 0; `ic.py subconjunto`), com as 231 imagens que têm semáforo amarelo repetidas 4× (8.693 entradas) |
| Validação durante o treino | 1.000 imagens sorteadas da validação |
| **Avaliação final** | **10.000 imagens da validação do BDD100K (completa)** |
| Épocas | 6 (mosaico desligado na última época; `close_mosaic = epochs // 4`) |
| Resolução, batch | 640×640, 16 |
| Otimizador | SGD, lr0 = 0,01, momento 0,937, weight decay 5e-4 |
| Aumento de dados | mosaico, espelhamento horizontal, HSV (padrão do protocolo) |
| Semente | 0 (uma execução por arquitetura) |
| Hardware | CPU Intel Xeon 2,3 GHz, 4 núcleos, 15 GB RAM, sem GPU |

Comandos (de dentro de `codigo/`):

```bash
python ic.py subconjunto --n-treino 8000 --n-val 1000 --semente 0
python ic.py treinar --data data/bdd100k_pt/data_sub8000.yaml --modelos v8n v10n v11n 26n \
    --epochs 6 --imgsz 640 --device cpu --projeto runs/cpu_sub8000
python ic.py avaliar --data data/bdd100k_pt/data.yaml --runs runs/cpu_sub8000 --saida resultados_cpu_sub8000
python ic.py relatorio --saida resultados_cpu_sub8000
```

## Resultados (validação completa, 10.000 imagens)

Relatório gerado automaticamente: [`RESULTADOS.md`](RESULTADOS.md) (Tabelas I–IV e testes estatísticos). Resumo:

| Métrica | YOLOv8n | YOLOv10n | YOLOv11n | YOLO26n |
|---|---:|---:|---:|---:|
| mAP50 | 0,282 | **0,295** | 0,268 | 0,280 |
| mAP50-95 | 0,138 | **0,148** | 0,131 | 0,142 |
| Precision | 0,490 | **0,491** | 0,460 | 0,469 |
| Recall | 0,294 | **0,309** | 0,294 | 0,295 |
| AP50 placa de trânsito | 0,397 | **0,404** | 0,390 | 0,390 |
| AP50 semáforo vermelho | 0,281 | **0,303** | 0,259 | 0,243 |
| AP50 semáforo verde | 0,390 | **0,397** | 0,369 | 0,341 |
| AP50 semáforo amarelo | 0,068 | **0,076** | 0,059 | 0,046 |
| AP50 semáforo apagado | 0,226 | **0,230** | 0,215 | 0,200 |
| Tempo de treino (h) | **2,2** | 2,9 | 2,6 | 2,9 |
| Parâmetros (M) | 3,1 | 2,7 | 2,6 | **2,5** |

![Métricas globais](fig_metricas_globais.png)

**Testes estatísticos** (AP50 das 13 classes como blocos): Friedman χ² = 18,30, p = 0,0004, ou seja, há diferença entre as arquiteturas. Posto médio (1 = melhor): YOLOv10n 1,42; YOLO26n 2,50; YOLOv8n 2,58; YOLOv11n 3,50. No Wilcoxon pareado com correção de Holm, o YOLOv10n é significativamente melhor que o YOLOv8n (p = 0,027) e que o YOLOv11n (p = 0,003); o YOLOv8n é melhor que o YOLOv11n (p = 0,027). As diferenças envolvendo o YOLO26n não são significativas.

## Leitura

- Neste regime (modelos nano, poucas épocas), o **YOLOv10n** foi o melhor em todas as métricas globais e em AP50 de todas as classes de interesse, e a diferença para v8n e v11n é estatisticamente significativa.
- O **YOLOv11n** ficou em último. No artigo (versões "m", treino completo) o YOLOv11m foi o melhor. As duas coisas não se contradizem, porque a ordem entre arquiteturas pode mudar com o tamanho do modelo e com o tempo de treino. É mais um motivo para repetir o treino completo com várias sementes antes de afirmar qual arquitetura é melhor.
- O **semáforo amarelo** é o gargalo: AP50 entre 0,05 e 0,08 em todos os modelos, mesmo com as imagens repetidas 4×. Com só 231 imagens com amarelo no subconjunto, o modelo quase não aprende a classe. No treino completo são 2.048 imagens (×4). Nas imagens de exemplo, o modelo chega a classificar um amarelo aceso como vermelho.
- O **semáforo apagado** (AP50 ≈ 0,22) fica abaixo de vermelho e verde, apesar de ter muitas amostras. Isso confirma que a dificuldade dele é a ambiguidade visual, não a quantidade ([estatísticas do dataset](../../dataset/README.md)).
- As curvas de treino ([`*/results.png`](v10n_s0/results.png)) ainda estavam subindo na época 6: com mais épocas todos os modelos melhorariam.
- Latência medida na validação (CPU, 640): ~20 ms de inferência por imagem para os quatro.

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `RESULTADOS.md`, `tabela*.csv`, `estatistica.json`, `fig_metricas_globais.png` | Relatório, tabelas e testes estatísticos |
| `<modelo>_s0/pesos/best.pt` | **Pesos treinados** (5–6 MB), prontos para `ic.py rodar` ou `ic.py avaliar` |
| `<modelo>_s0/avaliacao.json` | Métricas globais e por classe na validação completa |
| `<modelo>_s0/results.csv`, `results.png` | Curvas de treino por época (validação de 1.000 imagens) |
| `<modelo>_s0/args.yaml`, `concluido.json` | Parâmetros exatos do treino e ambiente |
| `<modelo>_s0/val/` | Matriz de confusão normalizada, curva PR e um lote de predições da validação |

Imagens do YOLOv10n treinado em cenas reais: [`../deteccoes/yolov10n_bdd_cpu/`](../../sistema_integrado/yolov10n_bdd_cpu/).
