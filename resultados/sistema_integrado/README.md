# `sistema_integrado/` — os módulos juntos em imagens reais

[← resultados](../README.md)

Saída do sistema integrado (`python ic.py rodar`) em 20 imagens reais de validação do BDD100K: faixa, objetos, cor do semáforo, tipo da placa e a decisão (seguir / reduzir / parar). Há duas versões das mesmas imagens:

| Pasta | Modelos |
|---|---|
| [`yolov8n_bdd/`](yolov8n_bdd/) | **YOLOv8n treinado no BDD100K completo** ([treino](../deteccao/treino_completo/README.md)), com a cor do semáforo decidida pelo próprio detector + classificador do tipo de placa ([placas](../placas/README.md)) + faixa geométrica |
| [`yolo11m_coco/`](yolo11m_coco/) | YOLOv11m com pesos do COCO, sem treino no BDD100K; cor do semáforo por HSV |

## Sistema completo (YOLOv8n treinado + classificador de placas)

```bash
python ic.py rodar --pesos ../resultados/deteccao/treino_completo/v8n_s0/pesos/best.pt \
    --pesos-placas ../resultados/placas/pesos/placas_44_classes.pt \
    --fonte <pasta com as imagens> --saida ../resultados/sistema_integrado/yolov8n_bdd --independentes
```

![Mosaico](mosaico_yolov8n_bdd.jpg)

- Comandos: **parar** nas imagens 2, 4, 11 e 19; **seguir com verde** nas 5 e 17.
- Na imagem 2, o semáforo amarelo aceso mais próximo é reconhecido como amarelo; a parada vem de um vermelho detectado ao lado dele.
- Em cenas noturnas (4 e 19), há caixas de semáforo com confiança baixa sobre luzes de rua; a votação temporal e o filtro de posição reduzem o efeito desses erros em vídeo, mas não os eliminam.

## Avaliação da regra de decisão (simulação)

O BDD100K anota quadros isolados, sem sequências de vídeo, então a votação temporal do semáforo foi medida por simulação ([`avaliacao_decisao.py`](../../codigo/percepcao/avaliacao_decisao.py)): ciclos de 150 quadros de verde e 90 de vermelho a 30 fps, o detector acerta o vermelho com probabilidade `p_det` e dá falso vermelho em 5% dos quadros de verde. São 2.000 ciclos por configuração, rodados sobre o mesmo `Decisor` do sistema. Tabela completa em [`decisao_simulada.csv`](decisao_simulada.csv).

```bash
python ic.py decisao-simular
```

| Regra | Atraso p_det=0,5 | Atraso p_det=0,7 | Atraso p_det=0,9 | Paradas indevidas / 1.000 quadros | Paradas perdidas |
|---|---:|---:|---:|---:|---:|
| 1 de 1 | 30 ms | 13 ms | 3 ms | 45,4–47,2 | 0% |
| 2 de 5 | 95 ms | 55 ms | 35 ms | 7,3–7,4 | 0% |
| **3 de 5 (adotada)** | 207 ms | 110 ms | 72 ms | **0,6** | 0% |
| 4 de 5 | 477 ms | 204 ms | 116 ms | 0 | 0–0,1% |

A regra de 3 em 5 corta as paradas indevidas em quase 80 vezes em relação ao quadro único e mantém o atraso abaixo de 0,25 s.

## YOLOv11m com pesos do COCO

> [!IMPORTANT]
> Estas imagens usam o **YOLOv11m com os pesos pré-treinados no COCO**, sem *fine-tuning* no BDD100K. O COCO tem uma única classe de semáforo, então a cor vem de um classificador HSV aplicado ao recorte da caixa (`cor_semaforo_hsv` em [`sistema.py`](../../codigo/percepcao/sistema.py)). Servem para mostrar o sistema funcionando de ponta a ponta. **Não** são os resultados dos modelos treinados no artigo: para gerar as mesmas imagens com o modelo treinado, troque `--pesos` pelo `best.pt`.

Comando usado (de dentro de `codigo/`):

```bash
python ic.py rodar --pesos yolo11m.pt --fonte <pasta com as imagens> \
    --saida ../resultados/sistema_integrado/yolo11m_coco --titulo "YOLOv11m (COCO) + faixa" --independentes
```

`--independentes` zera a memória temporal a cada imagem e repete o quadro pela janela de votação (5 quadros), como se o veículo estivesse parado olhando a cena. Em vídeo, a votação usa quadros consecutivos de verdade.

## Como ler as imagens

- **Faixa superior:** comando (seguir / reduzir / parar), sinal de direção em [−1, 1] e o estado do semáforo considerado relevante (à frente, acima do horizonte, grande o bastante; entre vários, o mais próximo).
- **Caixas:** semáforos na cor do estado detectado, placas em rosa, demais objetos em azul.
- **Retas azul/laranja:** bordas esquerda/direita da faixa; ponto amarelo: ponto de fuga; canto inferior: desvio.

## Conteúdo

| Arquivo | Conteúdo |
|---|---|
| [`mosaico_yolov8n_bdd.jpg`](mosaico_yolov8n_bdd.jpg) | As 20 imagens com o YOLOv8n treinado |
| [`yolov8n_bdd/`](yolov8n_bdd/) | Imagens e `log.csv` do YOLOv8n treinado |
| [`mosaico.jpg`](mosaico.jpg) | As 20 imagens com o YOLOv11m (COCO), numeradas |
| [`yolo11m_coco/*.jpg`](yolo11m_coco/) | Cada imagem em 1280×720 |
| [`yolo11m_coco/log.csv`](yolo11m_coco/log.csv) | Comando, direção, desvio, semáforo, nº de detecções e tempo por imagem |

![Mosaico](mosaico.jpg)

## Observações

- Decisões: **parar** na 11 (dois semáforos vermelhos à frente), **reduzir** na 2 (semáforo amarelo, à noite), seguir com **verde** na 5 e na 17. Na 4 e na 19 há semáforos verdes detectados, mas pequenos ou distantes demais para serem considerados relevantes.
- **Faixa:** funciona bem em vias com marcação visível (3, 5, 12, 13, 14, 15). Falha quando a câmera pega o capô ou o painel do carro e reflexos (1, 4, 16), e em rampas e curvas fortes (10). A avaliação quantitativa está em [`../faixas/`](../faixas/README.md).
- Tempo por imagem na CPU deste teste: ~12 ms para a faixa e ~140 ms para o YOLOv11m em 640 (ver `log.csv`).
