# 10. Resultados complementares

[← Pipeline final](09-pipeline-final.md) · [Índice](../README.md)

---

Resultados obtidos com o pipeline final, sem depender do BDD100K: o módulo de faixa em cenas sintéticas e o custo computacional das arquiteturas. Os CSVs estão em [`resultados/faixa_sintetico/`](../resultados/faixa_sintetico/) e [`resultados/benchmark/`](../resultados/benchmark/).

> [!IMPORTANT]
> As cenas de faixa são **sintéticas** (geradas por projeção de câmera pinhole, com verdade de campo exata). Elas medem o comportamento do algoritmo em condições controladas, mas não substituem a avaliação em imagens reais: o comando `python ic.py faixa-bdd` faz essa avaliação com as anotações de faixa do BDD100K.

## Módulo de faixa

### Configuração

- 8 cenários × 300 cenas por cenário, semente 0. Os parâmetros do detector proposto foram escolhidos numa busca em grade em outro conjunto (semente 100).
- Câmera: 640×360 px, foco de 420 px, altura de 1,3 m e arfagem de 4°. Em cada cena, deslocamento lateral sorteado em [−0,8; 0,8] m, guinada em [−6°; 6°] e largura de faixa em [3,2; 3,8] m.
- **Clássico:** o método descrito no artigo (metade inferior, Gaussiano, Canny 50/150, Hough, retas médias, δ pelo ponto de fuga).
- **Proposto:** ROI trapezoidal, máscara de cor HLS, Canny automático, ajuste robusto, desvio de base, filtragem temporal ([detalhes](09-pipeline-final.md#módulo-de-faixa)).

**Métricas:**

- *dois lados*: fração de quadros com as duas bordas detectadas;
- *com saída*: fração de quadros em que o módulo entrega um desvio ao controlador;
- *erro δ*: erro absoluto médio do δ da Eq. (1) quando há ponto de fuga;
- *acerto δ*: fração do total de quadros com erro de δ < 0,05;
- *erro base*: mediana do erro em pixels da posição das bordas na última linha da imagem.

### Quadros independentes (sem memória entre imagens)

| Cenário | Detector | Dois lados | Com saída | Erro δ | Acerto δ (< 0,05) | Erro base (px) | Tempo (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| Normal | Clássico | 0,957 | 0,957 | 0,005 | 0,957 | 3,9 | 1,0 |
| | Proposto | **0,980** | **1,000** | 0,006 | **0,980** | 4,5 | 3,1 |
| Tracejada dupla | Clássico | 0,923 | 0,923 | 0,006 | 0,923 | 5,9 | 0,8 |
| | Proposto | **0,953** | **1,000** | 0,007 | **0,953** | 7,2 | 2,8 |
| Sombras | Clássico | 0,960 | 0,960 | 0,114 | 0,543 | 17,3 | 1,6 |
| | Proposto | 0,847 | **1,000** | **0,007** | **0,847** | **4,6** | 3,3 |
| Carros | Clássico | 0,920 | 0,920 | 0,011 | 0,910 | 4,1 | 1,0 |
| | Proposto | **0,973** | **1,000** | **0,005** | **0,973** | 4,2 | 3,1 |
| Baixa luz | Clássico | 0,383 | 0,383 | 0,005 | 0,383 | 3,8 | 0,7 |
| | Proposto | **0,963** | **1,000** | 0,006 | **0,963** | 4,6 | 3,3 |
| Desgaste da pintura | Clássico | 0,590 | 0,590 | 0,005 | 0,590 | 3,9 | 0,9 |
| | Proposto | **0,617** | **1,000** | 0,006 | **0,617** | 4,2 | 2,9 |
| Curva leve | Clássico | 0,967 | 0,967 | 0,027 | **0,937** | 6,1 | 1,2 |
| | Proposto | **0,980** | **1,000** | 0,029 | 0,917 | **5,7** | 3,2 |
| Adverso (tudo junto) | Clássico | **0,613** | 0,613 | 0,040 | 0,533 | 4,4 | 1,0 |
| | Proposto | 0,560 | **0,997** | **0,007** | **0,557** | **3,9** | 3,2 |

**Leitura:**

- **Sombras** são o ponto fraco do método clássico: o Canny pega a borda da sombra como se fosse faixa, e o erro de δ sobe para 0,114 (só 54% dos quadros com erro < 0,05). A máscara de cor do detector proposto elimina esse efeito (erro 0,007, 85% de acerto).
- Em **baixa luz**, os limiares fixos do Canny (50/150) deixam de detectar a marcação em 62% dos quadros. Com limiares relativos ao asfalto, o proposto detecta os dois lados em 96%.
- Quando há detecção dos dois lados, a precisão dos dois é praticamente igual (erro de δ ≈ 0,005–0,007). O ganho do proposto está na **robustez**, não na precisão em cena limpa.
- O proposto sempre entrega um desvio (≈ 100% "com saída"), porque estima o centro pela largura da faixa quando só um lado aparece. Nesses quadros o desvio de base é menos preciso (por exemplo, no cenário de desgaste o erro médio do desvio de base sobe de 0,018 para 0,044), mas o controlador continua recebendo um sinal.
- No cenário **adverso** o proposto detecta os dois lados um pouco menos (0,56 contra 0,61), porque rejeita bordas de sombra e carro. Ainda assim tem mais quadros corretos e erro de δ 6× menor.
- Custo: ~3 ms por quadro em 640×360 na CPU, contra ~1 ms do clássico. É desprezível perto dos ~100 ms do YOLO "m" na mesma CPU.

![Exemplos: clássico (esquerda) e proposto (direita)](../resultados/faixa_sintetico/exemplos.jpg)

### Sequências com oclusões

10 sequências de 120 quadros no cenário adverso, com guinada e deslocamento variando suavemente e 12% dos quadros sem nenhuma marcação visível (oclusão total, como um carro à frente ou um trecho sem pintura).

| Detector | Quadros com saída | Saída nos quadros ocluídos | Erro médio do desvio | Erro p95 | Salto médio entre quadros |
|---|---:|---:|---:|---:|---:|
| Clássico | 0,870 | 0,093 | 0,049 | 0,242 | 0,081 |
| Proposto | **0,998** | **0,980** | **0,041** | **0,087** | **0,013** |

A retenção temporal mantém o sinal durante as oclusões, e a média móvel reduz em ~6× o salto do sinal entre quadros consecutivos (de 0,081 para 0,013), o que evita trancos na direção. O erro p95 cai de 0,242 para 0,087.

### Observação sobre a Eq. (1)

Numa pista reta, o ponto de fuga só se move com a **guinada** do veículo, não com o **deslocamento lateral** (verificado em `testes/test_faixa.py`). Um veículo paralelo à pista, mas fora do centro, tem δ = 0 pela Eq. (1). Por isso o sistema integrado usa δ (ângulo) e o desvio de base (posição) juntos. Vale citar isso no relatório final como limitação da formulação original e como motivo da modificação.

## Custo computacional

CPU Intel Xeon 2,3 GHz (3 threads), imagem de 1280×720 redimensionada pelo Ultralytics, 20 repetições após 5 de aquecimento. Parâmetros e GFLOPs dos pesos pré-treinados no COCO (80 classes); com as 13 classes do projeto, só a cabeça de detecção muda e os números caem um pouco.

| Modelo | Parâmetros (M) | GFLOPs (640) | Latência 640 (ms) | FPS 640 | Latência 320 (ms) | FPS 320 |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv8m | 25,9 | 79,3 | 132,9 | 7,5 | 43,8 | 22,8 |
| YOLOv10m | **16,6** | **64,6** | **106,8** | **9,4** | **40,4** | **24,8** |
| YOLOv11m | 20,1 | 68,6 | 143,7 | 7,0 | 49,3 | 20,3 |
| YOLO26m | 21,9 | 75,6 | 138,4 | 7,2 | 48,0 | 20,8 |
| YOLOv8n | 3,2 | 8,9 | 27,0 | 37,1 | 12,3 | 81,2 |
| YOLOv10n | 2,8 | 8,8 | 26,1 | 38,3 | 12,2 | 82,2 |
| YOLOv11n | 2,6 | 6,7 | 26,2 | 38,1 | 12,5 | 80,3 |
| YOLO26n | **2,6** | **6,2** | 27,1 | 36,9 | 12,2 | 81,8 |

**Leitura:**

- Entre as versões "m", o **YOLOv10m** é o mais leve (16,6 M parâmetros) e o mais rápido em CPU. O YOLOv8m é o mais pesado (25,9 M).
- O **YOLO26m tem 21,9 M parâmetros**, não ~26,0 M como está no artigo. O YOLOv11m tem 20,1 M. A diferença entre os dois é de ~1,8 M (cerca de 9%), menor do que o texto do artigo sugere. **Recomendo conferir esse número antes da versão final.**
- Em CPU, nenhuma versão "m" passa de ~10 FPS em 640. Para rodar embarcado na RoboRacer sem GPU, as versões "n" em 320 chegam a ~80 FPS nesta CPU. Treinar o YOLOv11n ou o YOLO26n com o mesmo protocolo é o próximo passo natural para a plataforma física.
- As latências medem só o modelo, sem TensorRT/ONNX. Para medir na RTX 4060: `python ic.py benchmark --device 0`.

## Validação do pipeline de treino

O fluxo `converter → treinar → avaliar → relatorio` foi executado de ponta a ponta num mini-dataset **artificial** no formato do BDD100K (120 imagens de treino, semáforos desenhados), com YOLOv8n, YOLOv11n e YOLO26n, 2 sementes e 6 épocas em CPU. O objetivo foi só verificar que o código funciona: conversão das cores, lista balanceada, retomada, métricas por classe, tabelas e testes estatísticos. **Esses números não são resultados da pesquisa** e não foram guardados no repositório.

Esse teste encontrou um bug que afetaria o treino real: com `images/val` como link simbólico, o Ultralytics resolve o link e procura os labels ao lado das imagens originais, então a validação ficava **sem nenhum rótulo** (mAP = 0). A correção, com listas `train.txt`/`val.txt`, já está no `ic.py`.

## O que falta rodar (precisa do BDD100K e da GPU)

1. `ic.py converter` + `ic.py sanidade` no BDD100K completo.
2. `ic.py treinar` com as 4 arquiteturas e 3 sementes (~12 treinos de ~21 h na RTX 4060; dá para começar com 1 semente e ir somando).
3. `ic.py avaliar` + `ic.py relatorio`: gera as Tabelas I–IV com média ± desvio e os testes de Friedman/Wilcoxon.
4. `ic.py faixa-bdd`: avaliação do módulo de faixa em imagens reais.
5. Se possível, uma execução sem balanceamento (`data.yaml`) para medir o efeito do balanceamento no AP de semáforo amarelo e apagado.
