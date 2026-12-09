# 10. Rodar o treino completo na GPU (RTX 4060)

[← Resultados](09-resultados.md) · [Índice](../README.md)

---

O script [`codigo/rodar_rtx.py`](../codigo/rodar_rtx.py) faz tudo sozinho até um horário-limite:

1. confere se a GPU está visível;
2. baixa e converte o BDD100K (pula se já estiver pronto);
3. treina **YOLOv10n, YOLOv8n, YOLOv11n e YOLO26n** com o **conjunto de treino completo** (70 mil imagens, lista balanceada), dividindo o tempo disponível **igualmente** entre os quatro — o Ultralytics ajusta o número de épocas para caber no tempo de cada um;
4. avalia os quatro nas 10.000 imagens de validação e gera as tabelas e os testes estatísticos;
5. copia resultados e pesos para `resultados/deteccao/treino_completo/`.

Se for interrompido (queda de energia, Ctrl+C), basta rodar o mesmo comando de novo: o que já terminou é pulado e o treino em andamento retoma de `last.pt`.

## Passo a passo

### 1. Atualizar o repositório e o ambiente

```bash
cd IC_VeiculosAutonomos
git pull
```

Ative o ambiente virtual:

- Windows (PowerShell): `.venv\Scripts\activate`
- Linux: `source .venv/bin/activate`

(Se ainda não existir: `python -m venv .venv` e depois ative.)

Instale o PyTorch **com CUDA** e as dependências:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r codigo/requirements.txt
```

Confira a GPU (precisa imprimir `True`):

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 2. Token do Kaggle (para baixar o BDD100K)

Em kaggle.com → *Settings* → *API* → *Create New Token*. Salve o `kaggle.json` em:

- Windows: `C:\Users\<seu usuário>\.kaggle\kaggle.json`
- Linux: `~/.kaggle/kaggle.json`

Se o BDD100K já estiver extraído em outra pasta, pule esta etapa e passe `--bdd <pasta>` no passo 3.

### 3. Rodar

```bash
cd codigo
python rodar_rtx.py --ate 12:00
```

O script mostra quanto tempo cada modelo vai receber. Para ver o plano sem executar: `python rodar_rtx.py --ate 12:00 --simular`.

| Opção | Padrão | Para quê |
|---|---|---|
| `--ate HH:MM` | `12:00` | horário-limite para tudo terminar |
| `--margem-final` | `1.0` | horas reservadas no fim para avaliação e cópia dos resultados |
| `--batch` | `32` | reduza para `16` se aparecer erro de memória da GPU |
| `--workers` | até 8 | processos de leitura das imagens; reduza se o computador travar |
| `--bdd` | `codigo/bdd100k` | pasta do BDD100K extraído (ou destino do download) |

Dicas para o notebook: deixe na tomada, desative a suspensão automática e feche outros programas pesados. O download (8,2 GB) e a conversão levam de 30 min a 1 h, dependendo da internet; esse tempo já é descontado automaticamente.

### 4. Enviar os resultados

Quando terminar, o script imprime os comandos. De dentro da pasta do repositório:

```bash
git add -f resultados/deteccao/treino_completo
git commit -m "Treino completo das quatro arquiteturas"
git push
```

Os resultados (Tabelas I–IV, testes estatísticos, figura, `avaliacao.json` por modelo) e os pesos `best.pt` vão para o GitHub; o relatório é atualizado a partir deles.

## Problemas comuns

| Sintoma | Solução |
|---|---|
| `A GPU não está visível para o PyTorch` | Reinstale o PyTorch com o comando do passo 1 (a versão sem CUDA não usa a GPU) |
| `CUDA out of memory` | `python rodar_rtx.py --ate 12:00 --batch 16` |
| Computador muito lento ou travando | `--workers 4` |
| Erro 401 ao baixar | Confira o `kaggle.json` (passo 2) |
| No Windows, a conversão copia as imagens em vez de criar links | Normal sem permissão de link simbólico; ocupa ~5 GB a mais em disco |
