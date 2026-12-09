# `faixas/` — detecção de faixa

[← resultados](../README.md)

Três versões do módulo de faixa, avaliadas com as mesmas métricas:

| Método | Como funciona | Código |
|---|---|---|
| **Clássico** (o do artigo) | Metade inferior da imagem, Gaussiano, Canny com limiares fixos, Hough, retas médias, δ pelo ponto de fuga (Eq. 1) | [`geometrica.py`](../../codigo/percepcao/faixas/geometrica.py) (`DetectorFaixa.classico()`) |
| **Proposto** (geométrico) | ROI trapezoidal, máscara de cor HLS (branco relativo ao asfalto, amarelo por matiz), Canny automático, ajuste robusto por lado, desvio de base, média móvel e retenção entre quadros | [`geometrica.py`](../../codigo/percepcao/faixas/geometrica.py) (`DetectorFaixa()`) |
| **Segmentação** | YOLO11n-seg treinado nas anotações de faixa do BDD100K encontra os pixels de marcação; o mesmo ajuste geométrico do proposto é feito sobre essa máscara | [`segmentacao.py`](../../codigo/percepcao/faixas/segmentacao.py) |

| Pasta | Conteúdo |
|---|---|
| [`geometrica_sintetico/`](geometrica_sintetico/) | Clássico × proposto em 8 cenários sintéticos (300 cenas cada) e em sequências com oclusão |
| [`geometrica_bdd/`](geometrica_bdd/) | Clássico × proposto nas anotações de faixa do BDD100K (861 imagens reais) |
| [`segmentacao_bdd/`](segmentacao_bdd/) | Segmentação comparada aos métodos geométricos nas mesmas 861 imagens |

> [!NOTE]
> As cenas sintéticas são geradas por projeção de câmera pinhole, com verdade de campo exata. Medem o comportamento do algoritmo em condições controladas; a avaliação em imagens reais é a do BDD100K.

## Método geométrico em cenas sintéticas

### Configuração das cenas sintéticas

- 8 cenários × 300 cenas por cenário, semente 0. Os parâmetros do detector proposto foram escolhidos numa busca em grade em outro conjunto (semente 100).
- Câmera: 640×360 px, foco de 420 px, altura de 1,3 m e arfagem de 4°. Em cada cena, deslocamento lateral sorteado em [−0,8; 0,8] m, guinada em [−6°; 6°] e largura de faixa em [3,2; 3,8] m.
- **Clássico:** o método descrito no artigo (metade inferior, Gaussiano, Canny 50/150, Hough, retas médias, δ pelo ponto de fuga).
- **Proposto:** ROI trapezoidal, máscara de cor HLS, Canny automático, ajuste robusto, desvio de base, filtragem temporal ([detalhes](../../docs/08-pipeline-final.md#módulo-de-faixa)).

**Métricas:**

- *dois lados*: fração de quadros com as duas bordas detectadas;
- *com saída*: fração de quadros em que o módulo entrega um desvio;
- *erro δ*: erro absoluto médio do δ da Eq. (1) quando há ponto de fuga;
- *acerto δ*: fração do total de quadros com erro de δ < 0,05;
- *erro base*: mediana do erro em pixels da posição das bordas na última linha da imagem.

### Cenas sintéticas: quadros independentes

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
- O proposto sempre entrega um desvio (≈ 100% "com saída"), porque estima o centro pela largura da faixa quando só um lado aparece. Nesses quadros o desvio de base é menos preciso (por exemplo, no cenário de desgaste o erro médio do desvio de base sobe de 0,018 para 0,044).
- No cenário **adverso** o proposto detecta os dois lados um pouco menos (0,56 contra 0,61), porque rejeita bordas de sombra e carro. Ainda assim tem mais quadros corretos e erro de δ 6× menor.
- Custo: ~3 ms por quadro em 640×360 na CPU, contra ~1 ms do clássico. É desprezível perto dos ~100 ms do YOLO "m" na mesma CPU.

![Exemplos: clássico (esquerda) e proposto (direita)](geometrica_sintetico/exemplos.jpg)

### Cenas sintéticas: sequências com oclusões

10 sequências de 120 quadros no cenário adverso, com guinada e deslocamento variando suavemente e 12% dos quadros sem nenhuma marcação visível (oclusão total, como um carro à frente ou um trecho sem pintura).

| Detector | Quadros com saída | Saída nos quadros ocluídos | Erro médio do desvio | Erro p95 | Salto médio entre quadros |
|---|---:|---:|---:|---:|---:|
| Clássico | 0,870 | 0,093 | 0,049 | 0,242 | 0,081 |
| Proposto | **0,998** | **0,980** | **0,041** | **0,087** | **0,013** |

A retenção temporal mantém o sinal durante as oclusões, e a média móvel reduz em ~6× o salto do sinal entre quadros consecutivos (de 0,081 para 0,013). O erro p95 cai de 0,242 para 0,087.

### Observação sobre a Eq. (1)

Numa pista reta, o ponto de fuga só se move com a **guinada** do veículo, não com o **deslocamento lateral** (verificado em `testes/test_faixa.py`). Um veículo paralelo à pista, mas fora do centro, tem δ = 0 pela Eq. (1). Por isso o módulo entrega os dois sinais: δ (ângulo) e o desvio de base (posição).

## Método geométrico no BDD100K (imagens reais)

`python ic.py faixa-bdd --limite 2000`: 2.000 imagens sorteadas da validação (semente 0). Destas, **861** têm as duas bordas da faixa do veículo anotadas e entram na avaliação. Arquivos em [`resultados/faixas/geometrica_bdd/`](geometrica_bdd/).

**Verdade de campo.** Para cada imagem, entre as marcações anotadas como paralelas à via (sem faixa de pedestre), ficam só as íngremes na imagem (|dx/dy| < 2,5) que chegam à parte de baixo (abaixo de 0,6·h). A borda esquerda é a mais próxima do centro pela esquerda e a direita, a mais próxima pela direita. Tudo é medido na linha y = 0,8·h, acima do capô. As anotações do BDD marcam os dois lados da pintura e incluem meio-fio, então a verdade de campo tem alguns pixels de incerteza.

| Detector | Dois lados detectados | Erro δ médio | Erro δ mediano | Acerto δ (< 0,05) | Erro do centro (médio) | Erro da borda, mediana (px) | Acerto da borda (< 30 px) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clássico (artigo) | **0,900** | 0,207 | 0,099 | 0,293 | 0,122 | 93,9 | 0,210 |
| Proposto | 0,741 | 0,155 | 0,072 | 0,310 | **0,102** | 58,5 | 0,321 |
| Proposto, ROI sem capô | 0,739 | **0,143** | **0,061** | **0,337** | 0,103 | **58,1** | **0,329** |

"Acerto" é a fração das 861 imagens com o erro abaixo do limiar, contando como erro as imagens sem detecção. Na variante "sem capô", a ROI termina em 85% da altura. Esse valor foi fixado antes, sem ajuste nestes dados.

![Exemplos no BDD100K: verde = anotação, azul/laranja = detecção](geometrica_bdd/exemplos.jpg)

**Leitura:**

- Nas imagens reais, o detector proposto erra menos: erro mediano da borda de 94 para 58 px e de δ de 0,099 para 0,061.
- O clássico "encontra" as duas bordas com mais frequência (90% contra 74%), mas muitas são bordas falsas (carros, sombras, meio-fio, capô). Só 21% das bordas dele ficam a menos de 30 px da anotação, contra 33% do proposto. Deixar de responder é melhor do que responder errado, porque nos quadros sem detecção a retenção temporal mantém a última estimativa válida.
- Mesmo assim, **o desempenho absoluto é baixo para os dois**: cerca de um terço das imagens com a borda dentro de 30 px. Em cenas urbanas do BDD100K, com carros à frente, faixas apagadas, cruzamentos e reflexo no para-brisa, Canny + Hough tem um limite claro. Isso motivou o módulo aprendido da seção seguinte.
- Cortar o capô da ROI melhora pouco aqui, porque o capô de cada carro do BDD tem uma altura diferente.


## Segmentação das marcações + ajuste geométrico (BDD100K)

O ajuste geométrico depende de que as bordas encontradas pertençam à faixa. Na versão com segmentação, uma rede YOLO11n-seg encontra os pixels de marcação e o mesmo ajuste do método proposto (Hough, ajuste por lado, δ e desvio de base) é feito sobre essa máscara, no lugar das bordas do Canny.

**Treino.** As anotações de faixa do BDD100K são polilinhas; cada polilinha paralela à via (sem faixa de pedestre) virou um polígono com espessura de 3 px no topo a 18 px na base da imagem, acompanhando a perspectiva. Treino com 6.000 imagens do treino do BDD100K com faixa anotada, 6 épocas, 640×640, SGD; acompanhamento com 500 imagens da validação **fora** da amostra de avaliação. mAP50 da máscara na validação de acompanhamento: 0,320. Curvas em [`segmentacao_bdd/treino/`](segmentacao_bdd/treino/); pesos em [`segmentacao_bdd/pesos/faixas_seg.pt`](segmentacao_bdd/pesos/faixas_seg.pt).

**Avaliação.** Mesmas 861 imagens e mesmas métricas da seção anterior. Arquivo: [`segmentacao_bdd/faixa_bdd_comparacao.csv`](segmentacao_bdd/faixa_bdd_comparacao.csv).

| Método | Dois lados | Erro δ médio | Erro δ mediano | Acerto δ (< 0,05) | Erro do centro | Erro da borda, mediana (px) | Acerto da borda (< 30 px) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clássico | **0,900** | 0,207 | 0,099 | 0,293 | 0,122 | 93,9 | 0,210 |
| Proposto | 0,741 | 0,155 | 0,072 | 0,310 | 0,102 | 58,5 | 0,321 |
| **Segmentação** | 0,872 | **0,040** | **0,015** | **0,712** | **0,045** | **22,6** | **0,613** |

![Clássico, proposto e segmentação no BDD100K (verde = anotação)](segmentacao_bdd/comparacao.jpg)

- A segmentação acerta δ (erro < 0,05) em **71%** das imagens, contra 29–31% dos métodos geométricos, e o erro mediano da borda cai de 58–94 px para **23 px**.
- Ela encontra os dois lados quase tão frequentemente quanto o clássico (87% contra 90%), mas com bordas corretas: a rede aprende a ignorar carros, sombras, meio-fio e capô, que o Canny transforma em candidatos a faixa.
- O ajuste geométrico continua sendo o mesmo; a diferença entre as linhas "proposto" e "segmentação" mede só o efeito de trocar as bordas do Canny pela máscara aprendida.

```bash
cd codigo
python ic.py faixas-seg-preparar --json-treino bdd100k/bdd100k_labels_release/bdd100k/labels/bdd100k_labels_images_train.json
python ic.py faixas-seg-treinar
python ic.py faixas-seg-avaliar --pesos ../resultados/faixas/segmentacao_bdd/pesos/faixas_seg.pt
```
