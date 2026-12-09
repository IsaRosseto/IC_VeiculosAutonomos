# `deteccoes/` — exemplos do sistema integrado

[← resultados](../README.md)

Saída do sistema integrado (`python ic.py rodar`) em 20 imagens reais de validação do BDD100K: módulo de faixa, detecção de objetos e decisão (seguir / reduzir / parar).

> [!IMPORTANT]
> Estas imagens usam o **YOLOv11m com os pesos pré-treinados no COCO**, sem *fine-tuning* no BDD100K. O COCO tem uma única classe de semáforo, então a cor vem de um classificador HSV aplicado ao recorte da caixa (`cor_semaforo_hsv` em [`sistema.py`](../../codigo/percepcao/sistema.py)). Servem para mostrar o sistema funcionando de ponta a ponta. **Não** são os resultados dos modelos treinados no artigo: para gerar as mesmas imagens com o modelo treinado, troque `--pesos` pelo `best.pt`.

Comando usado (de dentro de `codigo/`):

```bash
python ic.py rodar --pesos yolo11m.pt --fonte <pasta com as imagens> \
    --saida ../resultados/deteccoes/yolo11m_coco --titulo "YOLOv11m (COCO) + faixa" --independentes
```

`--independentes` zera a memória temporal a cada imagem e repete o quadro pela janela de votação (5 quadros), como se o veículo estivesse parado olhando a cena. Em vídeo, a votação usa quadros consecutivos de verdade.

## Como ler as imagens

- **Faixa superior:** comando (seguir / reduzir / parar), sinal de direção em [−1, 1] e o estado do semáforo considerado relevante (à frente, acima do horizonte, grande o bastante; entre vários, o mais próximo).
- **Caixas:** semáforos na cor do estado detectado, placas em rosa, demais objetos em azul.
- **Retas azul/laranja:** bordas esquerda/direita da faixa; ponto amarelo: ponto de fuga; canto inferior: desvio.

## Conteúdo

| Arquivo | Conteúdo |
|---|---|
| [`mosaico.jpg`](mosaico.jpg) | As 20 imagens em miniatura, numeradas |
| [`yolo11m_coco/*.jpg`](yolo11m_coco/) | Cada imagem em 1280×720 |
| [`yolo11m_coco/log.csv`](yolo11m_coco/log.csv) | Comando, direção, desvio, semáforo, nº de detecções e tempo por imagem |

![Mosaico](mosaico.jpg)

## Observações

- Decisões: **parar** na 11 (dois semáforos vermelhos à frente), **reduzir** na 2 (semáforo amarelo, à noite), seguir com **verde** na 5 e na 17. Na 4 e na 19 há semáforos verdes detectados, mas pequenos ou distantes demais para serem considerados relevantes.
- **Faixa:** funciona bem em vias com marcação visível (3, 5, 12, 13, 14, 15). Falha quando a câmera pega o capô ou o painel do carro e reflexos (1, 4, 16), e em rampas e curvas fortes (10). Na RoboRacer a câmera é fixa, então basta configurar a ROI (`ParametrosFaixa`) uma vez para cortar o chassi. A avaliação quantitativa com as anotações do BDD100K é feita por `python ic.py faixa-bdd`.
- Tempo por imagem na CPU deste teste: ~12 ms para a faixa e ~140 ms para o YOLOv11m em 640 (ver `log.csv`).
