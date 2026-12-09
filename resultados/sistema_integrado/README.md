# `deteccoes/` — exemplos do sistema integrado

[← resultados](../README.md)

Saída do sistema integrado (`python ic.py rodar`) em 20 imagens reais de validação do BDD100K: módulo de faixa, detecção de objetos e decisão (seguir / reduzir / parar). Há duas versões das mesmas imagens:

| Pasta | Modelo |
|---|---|
| [`yolov10n_bdd_cpu/`](yolov10n_bdd_cpu/) | **YOLOv10n treinado no BDD100K** neste repositório ([treino em CPU](../deteccao/treino_cpu_nano/README.md)); prevê a cor do semáforo diretamente |
| [`yolo11m_coco/`](yolo11m_coco/) | YOLOv11m com pesos do COCO, sem treino no BDD100K; cor do semáforo por HSV |

## YOLOv10n treinado no BDD100K

![Mosaico YOLOv10n](mosaico_yolov10n_bdd_cpu.jpg)

- Comandos: **parar** nas imagens 2, 4 e 11; **seguir com verde** nas 5, 17 e 19.
- O modelo detecta muito mais placas de trânsito que o COCO (que só conhece a placa de pare) e prevê a cor do semáforo sem classificador extra.
- Erros visíveis: na 2, um semáforo **amarelo** aceso sai como **vermelho** (o amarelo é a classe mais fraca, AP50 = 0,076). Na 4, cena noturna com ofuscamento, há caixas de semáforo vermelho com confiança baixa (0,31–0,36) sobre luzes que provavelmente não são semáforos vermelhos. Na 11, um vermelho no alto à esquerda sai como verde com confiança baixa (0,35). A votação temporal e o filtro de posição reduzem o efeito desses erros em vídeo, mas não os eliminam.
- Esses erros são esperados de um modelo nano com 6 épocas e servem de exemplo para a discussão de limitações.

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
| [`mosaico_yolov10n_bdd_cpu.jpg`](mosaico_yolov10n_bdd_cpu.jpg) | As 20 imagens com o YOLOv10n treinado |
| [`yolov10n_bdd_cpu/`](yolov10n_bdd_cpu/) | Imagens e `log.csv` do YOLOv10n treinado |
| [`mosaico.jpg`](mosaico.jpg) | As 20 imagens com o YOLOv11m (COCO), numeradas |
| [`yolo11m_coco/*.jpg`](yolo11m_coco/) | Cada imagem em 1280×720 |
| [`yolo11m_coco/log.csv`](yolo11m_coco/log.csv) | Comando, direção, desvio, semáforo, nº de detecções e tempo por imagem |

![Mosaico](mosaico.jpg)

## Observações

- Decisões: **parar** na 11 (dois semáforos vermelhos à frente), **reduzir** na 2 (semáforo amarelo, à noite), seguir com **verde** na 5 e na 17. Na 4 e na 19 há semáforos verdes detectados, mas pequenos ou distantes demais para serem considerados relevantes.
- **Faixa:** funciona bem em vias com marcação visível (3, 5, 12, 13, 14, 15). Falha quando a câmera pega o capô ou o painel do carro e reflexos (1, 4, 16), e em rampas e curvas fortes (10). Na RoboRacer a câmera é fixa, então basta configurar a ROI (`ParametrosFaixa`) uma vez para cortar o chassi. A avaliação quantitativa com as anotações do BDD100K é feita por `python ic.py faixa-bdd`.
- Tempo por imagem na CPU deste teste: ~12 ms para a faixa e ~140 ms para o YOLOv11m em 640 (ver `log.csv`).
