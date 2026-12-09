# 9. Pipeline final (`codigo/ic.py` + `codigo/percepcao/`)

[← Artigo SICFEI](07-artigo-sicfei.md) · [Índice](../README.md) · [Próximo: Resultados complementares →](09-resultados.md)

---

Código usado na etapa final da IC: as quatro arquiteturas com o esquema de classes em português, o módulo de faixa, a integração dos dois módulos e a avaliação estatística. Ele substitui o `train.py` da fase preliminar e corrige os problemas listados em [Problemas conhecidos](05-problemas-conhecidos.md).

## Estrutura

```
codigo/
├── ic.py                         Linha de comando única (subcomandos abaixo)
├── percepcao/                    Pacote com os módulos, um subpacote por tema
│   ├── dados/
│   │   ├── classes.py            13 classes em português; semáforo separado por cor
│   │   └── bdd100k.py            Download, conversão JSON → YOLO, listas, subconjuntos, balanceamento
│   ├── deteccao/
│   │   ├── treino.py             Protocolo idêntico para as arquiteturas, várias sementes
│   │   ├── avaliacao.py          Tabelas I–IV, figura, Friedman + Wilcoxon
│   │   └── benchmark.py          Parâmetros, GFLOPs e latência
│   ├── semaforos/
│   │   ├── cor.py                Cor do semáforo por HSV
│   │   └── classificador.py      Classificador de cor (2º estágio) e AP50 por cor
│   ├── placas/
│   │   └── classificador.py      Tipo da placa (GTSRB + classe "outra")
│   ├── faixas/
│   │   ├── geometrica.py         Canny + Hough (clássico e proposto)
│   │   ├── sintetica.py          Cenas de pista com verdade de campo
│   │   ├── segmentacao.py        YOLO11n-seg + ajuste geométrico
│   │   └── avaliacao.py          Métricas (sintético e BDD100K)
│   └── sistema.py                Junção dos módulos e decisão (seguir / reduzir / parar)
├── testes/                       pytest
└── requirements.txt
```

## Fluxo completo

Todos os comandos partem de `codigo/`.

```bash
# 0. Download do BDD100K pelo Kaggle (8,2 GB; precisa do token da API em ~/.kaggle/kaggle.json,
#    gerado em kaggle.com → Settings → API → Create New Token). Extrai só o necessário (~5 GB).
python ic.py baixar --destino ./bdd100k

# 1. Conversão (uma vez). Gera data/bdd100k_pt/{data.yaml, data_balanceado.yaml, train.txt, val.txt,
#    train_balanceado.txt, labels/, images/ (links), faixas_val.json, estatisticas.json}
python ic.py converter --origem ./bdd100k --destino ./data/bdd100k_pt

# 2. Teste de sanidade (~10 min na RTX 4060): treina 3 épocas com 5% dos dados.
#    Se o recall ficar perto de zero, há erro nos dados — não vale a pena seguir para o treino longo.
python ic.py sanidade --data ./data/bdd100k_pt/data.yaml

# 3. Treino das quatro arquiteturas, protocolo idêntico, 3 sementes
python ic.py treinar --data ./data/bdd100k_pt/data_balanceado.yaml \
    --modelos v8m v10m v11m 26m --sementes 0 1 2 --batch 16 --workers 8

# 4. Validação de todos os best.pt (métricas globais e por classe)
python ic.py avaliar --data ./data/bdd100k_pt/data.yaml --runs runs/ic --saida resultados_finais

# 5. Relatório: Tabelas I–IV, figura e testes estatísticos em resultados_finais/RESULTADOS.md
python ic.py relatorio --saida resultados_finais

# 6. Módulo de faixa
python ic.py faixa-sintetico --saida ../resultados/faixas/geometrica_sintetico
python ic.py faixa-bdd --dataset ./data/bdd100k_pt --saida ../resultados/faixas/geometrica_bdd

# 7. Custo computacional (na GPU e na CPU)
python ic.py benchmark --device 0   --imgsz 640 --saida ../resultados/deteccao/custo_computacional
python ic.py benchmark --device cpu --imgsz 640 320 --saida ../resultados/deteccao/custo_computacional

# 8. Sistema integrado em um vídeo (gera vídeo anotado + CSV com comando/direção por quadro)
python ic.py rodar --pesos runs/ic/v11m_s0/weights/best.pt --fonte video.mp4 --saida saida.mp4
```

Para treinar com um subconjunto reprodutível do BDD100K (configuração usada em [`resultados/deteccao/treino_bdd100k/`](../resultados/deteccao/treino_bdd100k/README.md)):

```bash
python ic.py subconjunto --n-treino 8000 --n-val 1000 --semente 0     # gera data/bdd100k_pt/data_sub8000.yaml
python ic.py treinar --data data/bdd100k_pt/data_sub8000.yaml --modelos v8n v10n v11n 26n --epochs 6
```

O treino pode ser interrompido a qualquer momento: rodar o mesmo comando de novo retoma de `last.pt`. Runs concluídos (com `concluido.json`) são pulados. Para começar do zero, use `--recomecar`.

## O que mudou em relação ao treino anterior

| Ponto | Antes (`train.py`) | Agora (`ic.py`) | Por quê |
|---|---|---|---|
| Classes | 10 classes em inglês | 13 classes em português; `traffic light` vira 4 classes pelo atributo `trafficLightColor` | Permite o comando de parada por cor |
| Caminhos | absolutos no `data.yaml` e nos links | `data.yaml` sem `path`, listas `train.txt`/`val.txt` com caminhos relativos | O projeto funciona em qualquer máquina (problema 1) |
| Labels da validação | link para `images/100k/val` | listas `.txt` | O Ultralytics resolve o link e procurava os labels em `bdd100k/labels/100k/val`, que não existe: a validação ficava **sem nenhum rótulo** |
| Pastas | primeira que o `os.walk` achar | prioriza `100k`, ignora `10k`, `seg`, `drivable` | Problema 6 |
| Caixas | clamp depois da conversão | recorte em pixels antes da conversão; descarta caixas com lado < 2 px | Problema 13 |
| Otimizador | `auto` | `SGD` fixo para todos | Com `auto`, cada arquitetura pode receber um otimizador diferente (o YOLO26 usa MuSGD), e a comparação deixa de ser só da arquitetura |
| Early stopping | `patience=0` | `patience=0` | Mantido: todas treinam as mesmas 100 épocas |
| Sementes | nenhuma | `--sementes 0 1 2`, `deterministic=True` | Responde à limitação “treino único por arquitetura” do artigo |
| Classes raras | nenhum tratamento | `train_balanceado.txt` repete imagens com classes raras de semáforo (fator automático, máx. 4×). No BDD100K real só o amarelo é raro: suas 2.048 imagens são repetidas 4× | Limitação “desbalanceamento” do artigo |
| Interação | `input()` | nenhuma | Roda em `nohup`/`tmux` sem travar (problema 8) |
| Runs antigos | misturados | retoma ou recomeça explicitamente | Problema 9 |
| `torch.load` | patch global inseguro | removido | Problema 10 |
| Tabelas do artigo | montadas à mão | geradas a partir dos `best.pt` (`avaliar` + `relatorio`) | Rastreabilidade: cada número sai de um arquivo |
| Estatística | nenhuma | Friedman + Wilcoxon pareado com correção de Holm, blocos = classe × semente | Diz se a diferença entre modelos é real ou ruído |

### Balanceamento

Para cada classe rara (amarelo, apagado), o fator é `k = ceil(0,5 × n_vermelho / n_rara)`, limitado a 4. Cada imagem de treino é repetida pelo maior fator entre as classes raras que contém. Não há cópia de arquivos: a lista de treino só repete a linha. A validação **não** é balanceada, então as métricas continuam comparáveis.

Para medir o efeito do balanceamento separadamente, treine também uma vez com `data.yaml` (sem balanceamento) e um sufixo diferente no projeto:

```bash
python ic.py treinar --data ./data/bdd100k_pt/data.yaml --modelos v11m --sementes 0 --projeto runs/ic_sem_bal
```

### Testes estatísticos

Com uma semente, os blocos são as 13 classes; com três sementes, 39 blocos (classe × semente). O teste de Friedman verifica se há diferença entre as quatro arquiteturas como um todo; o Wilcoxon pareado compara cada par, com p ajustado por Holm. O relatório também traz o posto médio de cada arquitetura (1 = melhor).

## Módulo de faixa

O [`faixa.py`](../codigo/percepcao/faixas/geometrica.py) tem duas configurações:

- **Clássico** (`DetectorFaixa.classico()`): o método descrito no artigo, ou seja, metade inferior da imagem, Gaussiano, Canny com limiares fixos (50/150), Hough e retas médias. Serve de linha de base.
- **Proposto** (`DetectorFaixa()`):
  1. ROI trapezoidal a partir da metade da imagem;
  2. máscara de cor em HLS (marcação branca com limiar relativo ao asfalto: mediana + 4·MAD da ROI; marcação amarela por matiz);
  3. Canny com limiares automáticos pela mediana;
  4. Hough probabilística, filtragem por inclinação e lado;
  5. ajuste robusto `x = m·y + b` por lado, ponderado pelo comprimento do segmento, com rejeição de outliers;
  6. ponto de fuga e δ da Eq. (1), mais o **desvio de base** (centro da faixa na última linha da imagem);
  7. média móvel exponencial entre quadros e retenção da última reta por até 5 quadros;
  8. quando só um lado aparece, o centro é estimado com a largura de faixa medida nos quadros anteriores.

> **Observação sobre a Eq. (1).** Numa pista reta, o ponto de fuga das faixas depende só do ângulo entre o veículo e a pista (guinada), e não do deslocamento lateral: um carro paralelo à pista, mas encostado na faixa da esquerda, tem δ = 0. Por isso o sistema integrado combina os dois sinais (`peso_vp = 0,5`): δ corrige o ângulo e o desvio de base corrige a posição. Esse efeito está verificado nos testes (`test_guinada_move_ponto_de_fuga_e_deslocamento_nao`).

Os parâmetros do detector proposto foram escolhidos por busca em grade num conjunto sintético de calibração (semente 100) e avaliados em outro conjunto (semente 0), para não medir o desempenho nos mesmos dados usados para ajustar.

## Sistema integrado

O [`sistema.py`](../codigo/percepcao/sistema.py) junta os dois módulos:

- **Direção:** controlador PD sobre o erro `0,5·δ + 0,5·desvio_base`, saturado em [−1, 1].
- **Parada:** só considera semáforos com confiança ≥ 0,45, altura ≥ 1,2% do quadro, na faixa central horizontal (15–85%) e acima de 65% da altura. Entre vários, vale o maior (mais próximo). O comando `parar` exige vermelho em 3 dos últimos 5 quadros; a liberação exige verde em 2 quadros ou 15 quadros sem semáforo relevante. Amarelo, ou um vermelho isolado, gera `reduzir`.

- **Pesos sem treino no BDD100K:** com pesos do COCO (que têm uma única classe de semáforo), a cor é classificada por HSV no recorte da caixa (`cor_semaforo_hsv`) e as demais classes são mapeadas para o esquema em português. Isso permite testar o sistema antes do treino. Na escolha do semáforo relevante, um semáforo aceso tem prioridade sobre um apagado.
- **Imagens:** `python ic.py rodar --fonte <pasta> --saida <pasta_saida> --independentes` salva uma imagem anotada por entrada (exemplos em [`resultados/sistema_integrado/`](../resultados/sistema_integrado/)).

- **Placas:** com `--pesos-placas`, cada caixa `placa_transito` é recortada e classificada por tipo ([`placas.py`](../codigo/percepcao/placas/classificador.py)). A placa **pare** (à frente ou à direita, altura ≥ 2% do quadro, em 2 dos últimos 5 quadros) gera `parar` por 30 quadros; a mesma placa só volta a valer depois de sumir de vista. Placas de **limite de velocidade** atualizam `limite_velocidade`. Treino e avaliação em [`resultados/placas/`](../resultados/placas/README.md).

Todos esses limiares estão em `ConfigDecisao`.

## Testes

```bash
cd codigo
python -m pytest testes -q
```

Cobrem a conversão de caixas, as cores do semáforo, a detecção de pastas (`100k` em vez de `10k`), a conversão completa num mini-BDD artificial, o balanceamento, a geometria da cena sintética, o detector de faixa, a retenção temporal, a correção de Holm, os testes estatísticos, o relatório e a lógica de parada.
