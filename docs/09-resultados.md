# 9. Resultados

[← Pipeline final](08-pipeline-final.md) · [Índice](../README.md) · [Próximo: Rodar na GPU →](10-rodar-na-rtx.md)

---

Os resultados estão organizados por tema na pasta [`resultados/`](../resultados/README.md). Cada tema tem um `README.md` com protocolo, tabelas, análise e comandos para reproduzir.

| Tema | Onde |
|---|---|
| Dataset (BDD100K convertido, instâncias por classe) | [`resultados/dataset/`](../resultados/dataset/README.md) |
| Comparação das arquiteturas YOLO e custo computacional | [`resultados/deteccao/`](../resultados/deteccao/README.md) |
| Semáforos (detecção por cor e classificador de cor) | [`resultados/semaforos/`](../resultados/semaforos/README.md) |
| Placas (detecção e reconhecimento do tipo) | [`resultados/placas/`](../resultados/placas/README.md) |
| Faixas (geométrico clássico e proposto, segmentação) | [`resultados/faixas/`](../resultados/faixas/README.md) |
| Sistema integrado (exemplos em imagens reais) | [`resultados/sistema_integrado/`](../resultados/sistema_integrado/README.md) |

## Correções encontradas durante o trabalho

- **Dataset incompleto (1.160 de 70.000 imagens):** no arquivo do Kaggle, 68.844 imagens de treino ficam em subpastas de `train/` (`trainA`, `trainB`, `testA`, `testB`). A busca não recursiva do código preliminar só achava as soltas. O `ic.py converter` busca de forma recursiva ([problema 2](05-problemas-conhecidos.md#2-dataset-incompleto)).
- **Validação sem rótulos:** com `images/val` como link simbólico, o Ultralytics resolve o link e procura os rótulos ao lado das imagens originais; a validação ficava sem nenhum rótulo (mAP = 0). Corrigido com listas `train.txt`/`val.txt`.
- **Eq. (1) mede a guinada, não o deslocamento lateral:** numa pista reta o ponto de fuga só se move com o ângulo do veículo. O módulo de faixa entrega δ e o desvio de base ([faixas](../resultados/faixas/README.md#observação-sobre-a-eq-1)).
- **Contagem de classes:** só o semáforo amarelo é raro (3.416 instâncias); o apagado tem 57.145 ([dataset](../resultados/dataset/README.md)).
- **Parâmetros do YOLO26m:** 21,9 M, e não ~26 M ([custo computacional](../resultados/deteccao/README.md#custo-computacional)).
