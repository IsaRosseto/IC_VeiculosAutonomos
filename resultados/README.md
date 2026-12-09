# `resultados/` — resultados por tema

[← Índice do repositório](../README.md)

Cada pasta tem um `README.md` com o protocolo, as tabelas, a análise e os comandos para reproduzir. Os resultados do artigo SICFEI estão em [docs/07-artigo-sicfei.md](../docs/07-artigo-sicfei.md).

| Pasta | Tema | Principais resultados |
|---|---|---|
| [`dataset/`](dataset/README.md) | BDD100K convertido para 13 classes em português | 69.863 imagens de treino e 10.000 de validação; instâncias por classe; só o semáforo amarelo é raro |
| [`deteccao/`](deteccao/README.md) | Comparação das arquiteturas YOLO (v8, v10, v11, 26) e custo computacional | Treino das quatro arquiteturas com o mesmo protocolo, Tabelas I–IV, Friedman + Wilcoxon, pesos `best.pt`; parâmetros, GFLOPs e latência |
| [`semaforos/`](semaforos/README.md) | Semáforos: detecção por cor e classificador de cor em segundo estágio | AP50 por cor com a cor decidida pelo detector, por HSV e pelo classificador |
| [`placas/`](placas/README.md) | Placas: detecção e reconhecimento do tipo (44 classes) | 97,2% no teste oficial do GTSRB; placas fora do catálogo rejeitadas; parada na placa pare |
| [`faixas/`](faixas/README.md) | Faixas: método geométrico (clássico e proposto) e segmentação | Cenas sintéticas, sequências com oclusão e anotações reais do BDD100K |
| [`sistema_integrado/`](sistema_integrado/README.md) | Os módulos juntos em imagens reais | Imagens anotadas com faixa, semáforos, placas e a decisão (seguir / reduzir / parar) |
| [`anteriores/`](anteriores/README.md) | Primeiras execuções (abril de 2026) | Registro histórico, sem validade para a pesquisa |

## Como registrar um novo resultado

1. Gere as métricas com o comando do tema (por exemplo `python ic.py avaliar` + `python ic.py relatorio` para a detecção).
2. Crie uma subpasta descritiva dentro do tema e copie `RESULTADOS.md`, os CSVs, as figuras e, se forem pequenos, os pesos `best.pt`.
3. Acrescente uma linha na tabela do `README.md` do tema.
