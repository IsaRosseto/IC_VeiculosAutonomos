# 8. Artigo SICFEI — resultados finais

[← Glossário](06-glossario.md) · [Índice](../README.md)

---

Versão em Markdown do artigo do **SICFEI** (Simpósio de Iniciação Científica da FEI). O arquivo Word está em [`artigo/ArtigoSICFEI_Final.docx`](artigo/ArtigoSICFEI_Final.docx).

> [!NOTE]
> Os números deste artigo vêm do treino completo das quatro arquiteturas *nano* (YOLOv8n, YOLOv10n, YOLOv11n e YOLO26n), com o mesmo orçamento de tempo para todas. Os resultados, pesos e tabelas geradas estão em [`resultados/deteccao/treino_completo/`](../resultados/deteccao/treino_completo/RESULTADOS.md) e o treino é reproduzível com [`codigo/rodar_rtx.py`](../codigo/rodar_rtx.py) ([instruções](10-rodar-na-rtx.md)). Uma versão anterior do artigo trazia modelos *medium* (YOLOv8m, YOLOv10m, YOLOv11m e YOLO26) treinados por 100 épocas; ela continua no histórico do Git.

---

## Percepção visual para detecção de faixas, placas e semáforos em veículos autônomos

**Isabella Vieira Silva Rosseto¹, Danilo Hernani Perico¹**

¹ Departamento de Ciência da Computação, Centro Universitário FEI, São Bernardo do Campo, SP, Brasil
`unifirosseto@fei.edu.br`, `dperico@fei.edu.br`

Aluna de IC do Centro Universitário FEI, bolsa PBIC [PBIC077/25], vigência 02/2026 a 12/2026.

### Resumo

Este trabalho investiga técnicas de visão computacional para percepção de veículos autônomos em escala reduzida, com foco na plataforma RoboRacer. A abordagem combina um módulo geométrico clássico (Canny e Transformada de Hough) para segmentação de faixa com um módulo semântico baseado em redes neurais da família YOLO para detecção de placas de trânsito e semáforos, comparando as arquiteturas YOLOv8n, YOLOv10n, YOLOv11n e YOLO26n sobre o *dataset* completo BDD100K, com o esquema de classes expandido e traduzido para português (distinção de semáforo por cor). Os quatro modelos foram treinados com o mesmo orçamento de tempo (3h23min cada) em uma GPU de notebook. O YOLOv8n obteve o maior mAP50 (0,422) e mAP50-95 (0,216), e o YOLO26n, com o menor número de parâmetros (2,5M), obteve a maior *Precision* (0,630), o maior *Recall* (0,394) e o maior AP50 médio nas cinco classes de interesse (0,442), incluindo o semáforo vermelho (0,460). O teste de Friedman indicou diferença significativa entre as arquiteturas (p = 0,0007): o YOLOv8n superou o YOLOv10n e o YOLOv11n, mas não houve diferença significativa entre YOLOv8n e YOLO26n. Nesta fase, apenas o módulo semântico foi avaliado; a avaliação do módulo de faixa e sua integração ao semântico são a próxima etapa.

---

### 1. Introdução

Os acidentes de trânsito representam um problema crônico de saúde pública global: segundo a Organização Mundial da Saúde, cerca de 1,19 milhão de pessoas morrem anualmente em decorrência de acidentes rodoviários, sendo esta a principal causa de morte entre jovens de 5 a 29 anos [1]. No Brasil, dados do Instituto de Pesquisa Econômica Aplicada indicam mais de 30 mil mortes anuais em vias brasileiras, com custos socioeconômicos superiores a R$ 50 bilhões, e apontam que o erro humano responde por mais de 85% das causas primárias dos acidentes [2]. Esse cenário motiva o desenvolvimento de sistemas de percepção embarcados capazes de substituir ou suplementar a tomada de decisão humana.

Entre as modalidades sensoriais disponíveis, a visão computacional por câmeras ocupa papel central, por capturar textura, cor e estrutura semântica que sensores ativos como LiDAR e radar não reproduzem diretamente. Plataformas em escala reduzida, como a RoboRacer e a F1TENTH, oferecem ambiente controlado e de baixo custo para validar algoritmos de percepção antes da aplicação em escala real [3].

O objetivo deste trabalho é implementar, treinar e comparar sistematicamente arquiteturas da família YOLO para detecção de placas de trânsito e semáforos, complementadas por um módulo geométrico clássico de detecção de faixa.

### 2. Metodologia

O sistema de percepção é estruturado em dois módulos complementares, que processam o mesmo quadro em paralelo e enviam suas saídas ao mesmo controlador. O primeiro, geométrico, estima o desvio lateral do veículo em relação ao centro da faixa e fornece um sinal contínuo ao controlador do sistema de direção. Esse módulo está implementado, mas sua avaliação e integração são a próxima etapa, por isso não há resultados dele neste artigo.

O segundo módulo, semântico, realiza a detecção de placas de trânsito e semáforos por meio de redes da família YOLO e fornece ao controlador um comando discreto de parada ao detectar semáforo vermelho acima de um limiar de confiança. Nesta etapa, o esquema de classes foi expandido e traduzido para o português: a classe genérica de semáforo foi desmembrada em quatro estados (vermelho, amarelo, verde e apagado).

```mermaid
flowchart LR
    Q[Quadro da câmera] --> G[Módulo geométrico<br/>Canny + Hough]
    Q --> S[Módulo semântico<br/>YOLO]
    G -->|desvio lateral<br/>sinal contínuo| C[Controlador]
    S -->|semáforo vermelho<br/>comando de parada| C
```

Não houve reanotação manual: os valores *red*, *yellow*, *green* e *none* (cor não identificável) do atributo nativo *trafficLightColor* do BDD100K [4] foram mapeados para vermelho, amarelo, verde e apagado. As demais categorias do BDD100K (pedestre, ciclista, carro, ônibus, caminhão, bicicleta, moto e trem) também foram mantidas no treino, totalizando 13 classes. A Tabela I traz as instâncias das cinco classes de interesse.

**Tabela I — Instâncias por classe no BDD100K.**

| Conjunto | Placa | Vermelho | Verde | Amarelo | Apagado |
|---|---:|---:|---:|---:|---:|
| Treino | 239.627 | 46.098 | 79.374 | 3.416 | 57.145 |
| Validação | 34.901 | 6.602 | 11.421 | 510 | 8.340 |

O semáforo amarelo é a única classe de semáforo rara (13 vezes menos instâncias que o vermelho). Para compensar, as 2.048 imagens de treino que contêm semáforo amarelo foram repetidas 4 vezes na lista de treino (76.007 entradas no total). O semáforo apagado não é raro: no BDD100K, a cor *none* marca também semáforos vistos de lado ou de costas, o que torna a classe visualmente ambígua.

Foram selecionadas quatro arquiteturas na escala *nano*, adequada a dispositivos embarcados: YOLOv8n [6] (linha de base), YOLOv10n [5] (atribuição um-para-um, sem supressão não máxima), YOLOv11n [7] (atenção espacial C2PSA) e YOLO26n [8], o mais recente da Ultralytics, com inferência nativa ponta a ponta e otimizado para dispositivos de borda. Todos os modelos são inicializados com pesos pré-treinados no COCO e ajustados por *transfer learning* sobre o *dataset* BDD100K [4], que reúne imagens de condução real com ampla variabilidade de iluminação e condições climáticas. Utilizou-se a divisão oficial (70.000 imagens de treinamento, 10.000 de validação e 20.000 de teste); como os rótulos de teste não são públicos, os resultados referem-se à validação (10.000 imagens).

Para garantir que eventuais diferenças de desempenho sejam atribuídas à arquitetura, e não à configuração, todos os modelos são treinados sob o mesmo protocolo. Em vez de um número fixo de épocas, cada modelo recebeu o mesmo orçamento de tempo de treino, e o número de épocas foi ajustado automaticamente pelo Ultralytics para caber nesse tempo; assim, arquiteturas mais rápidas completam mais épocas.

| Parâmetro | Valor |
|---|---|
| Orçamento de treino | 3h23min por modelo (15 a 23 épocas) |
| Lote (*batch*) | 16 |
| Resolução de entrada | 640 × 640 |
| Otimizador | SGD (momento 0,937, taxa de aprendizado inicial 0,01) |
| Aumento de dados | Mosaico, espelhamento horizontal e perturbação HSV |
| Balanceamento | Imagens com semáforo amarelo repetidas 4× |
| Métricas | mAP50, mAP50-95, *Precision* e *Recall* (validação) |
| Estatística | Teste de Friedman e Wilcoxon *signed-rank* com correção de Holm [9] |
| Hardware | GPU NVIDIA RTX 4050 Laptop (6 GB), Intel Core i7-13700HX, 16 GB de RAM |

### 3. Resultados

Em fase anterior, YOLOv8m e YOLOv10m foram treinados com classes simplificadas e 50% do BDD100K (mAP50 de 0,556 e 0,549). A seguir, os resultados finais (protocolo da Seção 2); todas as tabelas e figuras referem-se ao conjunto de validação.

**Tabela II — Comparação final entre as arquiteturas.**

| Métrica | YOLOv8n | YOLOv10n | YOLOv11n | YOLO26n |
|---|---:|---:|---:|---:|
| mAP50 | **0,422** | 0,413 | 0,411 | 0,420 |
| mAP50-95 | **0,216** | 0,212 | 0,211 | 0,214 |
| *Precision* | 0,628 | 0,608 | 0,617 | **0,630** |
| *Recall* | 0,393 | 0,392 | 0,387 | **0,394** |
| Épocas no orçamento | **23** | 15 | 22 | 18 |
| Parâmetros (M) | 3,1 | 2,7 | 2,6 | **2,5** |
| Inferência (ms/imagem) | 1,63 | 1,66 | 1,69 | **1,58** |

Conforme a Tabela II e a Figura 1, as quatro arquiteturas ficaram próximas: a diferença de mAP50 entre a melhor e a pior é de 0,011. O YOLOv8n obteve o maior mAP50 e mAP50-95 e foi o que completou mais épocas no orçamento (23). O YOLO26n, com o menor número de parâmetros e a inferência mais rápida, obteve a maior *Precision* e o maior *Recall*, o que reduz tanto comandos de parada indevidos quanto semáforos não detectados. O YOLOv10n completou apenas 15 épocas no mesmo tempo, o que contribuiu para seu desempenho inferior.

![Figura 1 — Métricas globais das quatro arquiteturas](artigo/figuras/fig1_metricas_globais.png)

**Figura 1 — Métricas globais das quatro arquiteturas.**

A Tabela III detalha o AP50 por classe. O YOLO26n obteve o melhor resultado no semáforo vermelho (0,460), a classe mais crítica para o comando de parada, e também no verde e no amarelo, e empatou com o YOLOv8n na placa de trânsito (0,558) e no semáforo apagado (0,402). O semáforo amarelo teve o menor AP50 em todas as arquiteturas, por ser a classe com menos amostras (Tabela I), mesmo com o balanceamento; o apagado ficou abaixo do vermelho e do verde por causa da ambiguidade visual, e não por falta de amostras.

**Tabela III — AP50 por classe.**

| Classe | YOLOv8n | YOLOv10n | YOLOv11n | YOLO26n |
|---|---:|---:|---:|---:|
| Placa de trânsito | **0,558** | 0,544 | 0,547 | **0,558** |
| Semáforo vermelho | 0,459 | 0,449 | 0,442 | **0,460** |
| Semáforo verde | 0,560 | 0,541 | 0,542 | **0,564** |
| Semáforo amarelo † | 0,200 | 0,203 | 0,191 | **0,226** |
| Semáforo apagado ‡ | **0,402** | 0,387 | 0,383 | **0,402** |
| **Média AP50 (5 classes)** | 0,436 | 0,425 | 0,421 | **0,442** |

† Menor número de amostras. ‡ Maior ambiguidade visual.

As Tabelas IV e V mostram que o YOLO26n teve a maior *Precision* em quatro das cinco classes e o maior *Recall* médio, enquanto o YOLOv8n liderou o *Recall* da placa de trânsito e do semáforo verde e o YOLOv10n o do semáforo vermelho.

O AP50 médio das 5 classes (Tabela III) é superior ao mAP50 da Tabela II porque este último é calculado sobre as 13 classes do treino, incluindo classes raras como trem e moto. Já a *Precision* e o *Recall* macro (Tabelas IV e V) diferem dos valores globais porque a métrica global é ponderada pelo volume de anotações (*micro-average*), enquanto a média macro pondera as cinco classes igualmente, o que dá mais peso ao semáforo amarelo.

**Tabela IV — *Precision* por classe.**

| Classe | YOLOv8n | YOLOv10n | YOLOv11n | YOLO26n |
|---|---:|---:|---:|---:|
| Placa de trânsito | 0,650 | 0,632 | 0,635 | **0,656** |
| Semáforo vermelho | 0,579 | 0,557 | 0,569 | **0,583** |
| Semáforo verde | 0,588 | 0,565 | 0,579 | **0,606** |
| Semáforo amarelo | 0,340 | 0,307 | 0,330 | **0,359** |
| Semáforo apagado | **0,578** | 0,556 | 0,572 | 0,577 |
| **Média simples (macro)** | 0,547 | 0,523 | 0,537 | **0,556** |
| **Média global (*Precision*)** | 0,628 | 0,608 | 0,617 | **0,630** |

**Tabela V — *Recall* por classe.**

| Classe | YOLOv8n | YOLOv10n | YOLOv11n | YOLO26n |
|---|---:|---:|---:|---:|
| Placa de trânsito | **0,522** | 0,515 | 0,517 | 0,520 |
| Semáforo vermelho | 0,467 | **0,470** | 0,458 | 0,458 |
| Semáforo verde | **0,598** | 0,588 | 0,584 | 0,595 |
| Semáforo amarelo | 0,207 | 0,225 | 0,188 | **0,247** |
| Semáforo apagado | 0,371 | 0,364 | 0,353 | **0,372** |
| **Média simples (macro)** | 0,433 | 0,432 | 0,420 | **0,438** |
| **Média global (*Recall*)** | 0,393 | 0,392 | 0,387 | **0,394** |

Para verificar se as diferenças são estatisticamente significativas, aplicou-se o teste de Friedman ao AP50 das 13 classes, seguido de comparações par a par com o teste de Wilcoxon *signed-rank* e correção de Holm [9]. O teste de Friedman rejeitou a hipótese de desempenho igual (χ² = 17,00; p = 0,0007). Os postos médios (1 = melhor) foram: YOLOv8n 1,65; YOLO26n 1,96; YOLOv10n 3,04; YOLOv11n 3,35. A Tabela VI mostra as comparações par a par.

**Tabela VI — Comparações par a par (Wilcoxon, AP50 por classe, correção de Holm).**

| Par | Diferença mediana | p (Holm) | Significativo (α = 0,05) |
|---|---:|---:|:---:|
| YOLOv8n × YOLOv10n | +0,010 | 0,034 | sim |
| YOLOv8n × YOLOv11n | +0,011 | 0,003 | sim |
| YOLOv8n × YOLO26n | +0,001 | 0,645 | não |
| YOLOv10n × YOLOv11n | +0,000 | 0,645 | não |
| YOLOv10n × YOLO26n | −0,005 | 0,072 | não |
| YOLOv11n × YOLO26n | −0,005 | 0,061 | não |

A Figura 2 compara YOLOv8n e YOLO26n no mesmo quadro do conjunto de validação.

| YOLOv8n | YOLO26n |
|---|---|
| ![YOLOv8n](artigo/figuras/fig2_yolov8n.png) | ![YOLO26n](artigo/figuras/fig2_yolo26n.png) |

**Figura 2 — Exemplo de detecção: YOLOv8n (esquerda) vs. YOLO26n (direita) no mesmo quadro.**

A Figura 3 repete a comparação em cena com chuva.

| YOLOv8n | YOLO26n |
|---|---|
| ![YOLOv8n, chuva](artigo/figuras/fig3_chuva_yolov8n.png) | ![YOLO26n, chuva](artigo/figuras/fig3_chuva_yolo26n.png) |

**Figura 3 — Segundo exemplo de detecção, em cena com chuva: YOLOv8n (esquerda) vs. YOLO26n (direita).**

### 4. Conclusões

Com o mesmo orçamento de tempo, nenhuma arquitetura dominou todas as métricas, e as diferenças foram pequenas. O YOLOv8n obteve o maior mAP50 e mAP50-95 e foi significativamente superior ao YOLOv10n e ao YOLOv11n; o YOLO26n, estatisticamente empatado com o YOLOv8n, teve a maior *Precision*, o maior *Recall* e o melhor AP50 no semáforo vermelho, verde e amarelo (empatando no apagado), com o menor número de parâmetros e a inferência mais rápida. Por esse equilíbrio, o YOLO26n seria o mais indicado para a RoboRacer, com o YOLOv8n como alternativa equivalente.

Como limitações: treino único por arquitetura (uma semente), de modo que os testes estatísticos capturam a variação entre classes, e não entre execuções; orçamento curto de treino (15 a 23 épocas), insuficiente para a convergência, já que o mAP50 ainda subia na última época de todos os modelos, o que favorece arquiteturas mais rápidas por época; avaliação restrita a *software* sobre o BDD100K, sem implementação física; e baixo número de amostras de semáforo amarelo, cujo AP50 continuou baixo mesmo com o balanceamento.

Próximas etapas: (i) avaliação do módulo de faixa e sua integração ao módulo semântico; (ii) repetição dos treinos com sementes distintas e orçamento maior; (iii) comparação com as versões *medium* das arquiteturas; e (iv) novas estratégias para o semáforo amarelo, como dados de outras bases.

### 5. Referências

1. Organização Mundial da Saúde, *Global Status Report on Road Safety 2023*, Geneva, 2023.
2. Instituto de Pesquisa Econômica Aplicada, *Acidentes de Trânsito nas Rodovias Federais Brasileiras*, Brasília, 2021.
3. O'Kelly, M. et al., *F1TENTH: An Open-Source Evaluation Platform for Autonomous Driving*, IEEE International Conference on Robotics and Automation (ICRA), 2017.
4. Yu, F., Chen, H., Wang, X. et al., *BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning*, Proceedings of CVPR, (2020) 2636-2645.
5. Wang, A. et al., *YOLOv10: Real-Time End-to-End Object Detection*, arXiv preprint arXiv:2405.14458, 2024.
6. Jocher, G., Chaurasia, A., Qiu, J., *Ultralytics YOLOv8* (Versão 8.0.0) [*software*], 2023. Disponível em: https://github.com/ultralytics/ultralytics.
7. Khanam, R., Hussain, M., *YOLOv11: An Overview of the Key Architectural Enhancements*, arXiv preprint arXiv:2410.17725, 2024.
8. Ultralytics, *Ultralytics YOLO26*, 2026. Disponível em: https://docs.ultralytics.com/models/yolo26/.
9. Demšar, J., *Statistical Comparisons of Classifiers over Multiple Data Sets*, Journal of Machine Learning Research 7 (2006) 1-30.

### Agradecimentos

À FEI, pela infraestrutura e recursos computacionais.

---

[← Glossário](06-glossario.md) · [Índice](../README.md)
