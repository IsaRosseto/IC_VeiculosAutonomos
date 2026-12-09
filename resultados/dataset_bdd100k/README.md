# `dataset_bdd100k/` — estatísticas do BDD100K convertido

[← resultados](../README.md)

Gerado por `python ic.py converter --origem ./bdd100k` a partir do arquivo do Kaggle `solesensei/solesensei_bdd100k` (rótulos `bdd100k_labels_images_{train,val}.json`). Dados brutos em [`estatisticas.json`](estatisticas.json).

- **Treino:** 69.863 imagens com rótulo (das 70.000 da pasta; 137 não aparecem no JSON e ficam de fora); 384 caixas descartadas por terem lado menor que 2 px.
- **Validação:** 10.000 imagens; 53 caixas descartadas.
- **Lista balanceada:** as 2.048 imagens de treino com semáforo amarelo são repetidas 4× (fator `ceil(0,5 × 46.098 / 3.416)` = 7, limitado a 4); total de 76.007 entradas. O apagado não precisa de balanceamento.

| Classe | Instâncias (treino) | Imagens (treino) | Instâncias (val) | Imagens (val) | % das instâncias de treino |
|---|---:|---:|---:|---:|---:|
| pedestre | 91.305 | 22.075 | 13.258 | 3.220 | 7,1 |
| ciclista | 4.514 | 3.586 | 648 | 515 | 0,4 |
| carro | 713.030 | 69.072 | 102.479 | 9.879 | 55,4 |
| onibus | 11.671 | 8.993 | 1.597 | 1.242 | 0,9 |
| caminhao | 29.961 | 18.890 | 4.243 | 2.689 | 2,3 |
| bicicleta | 7.208 | 4.343 | 1.007 | 578 | 0,6 |
| moto | 3.002 | 2.284 | 452 | 334 | 0,2 |
| trem | 136 | 105 | 15 | 14 | 0,0 |
| **placa_transito** | 239.627 | 57.154 | 34.901 | 8.221 | 18,6 |
| **semaforo_vermelho** | 46.098 | 18.643 | 6.602 | 2.632 | 3,6 |
| **semaforo_amarelo** | **3.416** | 2.048 | 510 | 336 | **0,3** |
| **semaforo_verde** | 79.374 | 29.193 | 11.421 | 4.213 | 6,2 |
| **semaforo_apagado** | 57.145 | 20.384 | 8.340 | 2.995 | 4,4 |

## Observações

- **O semáforo amarelo é a única classe de semáforo rara**: 3.416 instâncias, 13× menos que o vermelho e 23× menos que o verde.
- **O semáforo apagado não é raro**: 57.145 instâncias, mais que o vermelho. No BDD100K, `trafficLightColor = none` marca também semáforos vistos de lado ou de costas, cuja cor não dá para ver. Por isso a classe é visualmente ambígua, mas não tem poucas amostras. Isso muda a explicação do baixo AP do "apagado" no artigo: a causa é a **ambiguidade**, não a falta de exemplos.
- O README dizia "~8 mil cada" para amarelo e apagado e "~71 mil" para vermelho e verde. Os números reais estão na tabela acima.
