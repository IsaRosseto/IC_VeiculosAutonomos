"""Conversão do BDD100K para o formato YOLO com o esquema de classes em português.

Corrige os problemas 1, 6 e 13 do código da fase preliminar:

* caminhos relativos no ``data.yaml`` e nos links das imagens;
* busca das pastas priorizando ``images/100k`` e ignorando ``10k``/segmentação;
* recorte da caixa em [0, W] x [0, H] *antes* da conversão.

Também gera, opcionalmente, uma lista de treino balanceada que repete as
imagens com semáforo amarelo/apagado (classes raras), e extrai as anotações de
faixa da validação para avaliar o módulo geométrico.
"""

from __future__ import annotations

import json
import math
import os
import shutil
from collections import Counter
from pathlib import Path

from .classes import CLASSES, ID, classe_do_rotulo

LARGURA_PADRAO = 1280
ALTURA_PADRAO = 720
SPLITS = ("train", "val")


# ---------------------------------------------------------------------------
# Caixas
# ---------------------------------------------------------------------------
def caixa_para_yolo(x1, y1, x2, y2, largura=LARGURA_PADRAO, altura=ALTURA_PADRAO, min_lado=1.0):
    """Converte (x1, y1, x2, y2) em pixels para (xc, yc, w, h) normalizado.

    A caixa é recortada à imagem antes da conversão, assim uma caixa que sai
    da borda não fica deslocada. Retorna ``None`` se, depois do recorte, algum
    lado ficar menor que ``min_lado`` pixels.
    """
    x1, x2 = sorted((float(x1), float(x2)))
    y1, y2 = sorted((float(y1), float(y2)))
    x1, x2 = max(0.0, x1), min(float(largura), x2)
    y1, y2 = max(0.0, y1), min(float(altura), y2)
    if x2 - x1 < min_lado or y2 - y1 < min_lado:
        return None
    return (
        (x1 + x2) / (2.0 * largura),
        (y1 + y2) / (2.0 * altura),
        (x2 - x1) / largura,
        (y2 - y1) / altura,
    )


# ---------------------------------------------------------------------------
# Localização dos arquivos
# ---------------------------------------------------------------------------
_IGNORAR = ("seg", "drivable", "10k", "pan_", "ins_", "sem_", "mot", "pose")


def _ignorar(caminho: Path) -> bool:
    partes = [p.lower() for p in caminho.parts]
    return any(any(tag in p for tag in _IGNORAR) for p in partes)


def _tem_jpg(pasta: Path) -> bool:
    return next(pasta.rglob("*.jpg"), None) is not None


def mapear_imagens(pasta: Path) -> dict:
    """Nome do arquivo -> caminho, buscando também em subpastas.

    No arquivo do Kaggle (solesensei/bdd100k), as 70.000 imagens de treino não
    estão todas em ``images/100k/train``: 68.844 delas estão nas subpastas
    ``trainA``, ``trainB``, ``testA`` e ``testB``, e só 1.156 ficam soltas na
    pasta. Uma busca não recursiva encontra apenas essas 1.156 (1,6% do treino),
    que é a origem do problema 2 de docs/05-problemas-conhecidos.md.
    """
    mapa = {}
    for p in sorted(pasta.rglob("*.jpg")):
        mapa.setdefault(p.name, p)
    return mapa


def localizar_dataset(origem: Path) -> dict:
    """Encontra os JSONs de detecção e as pastas de imagens de treino e validação."""
    origem = Path(origem)
    achados = {f"{s}_json": None for s in SPLITS} | {f"{s}_imagens": None for s in SPLITS}

    jsons = sorted(p for p in origem.rglob("*.json") if not _ignorar(p.relative_to(origem)))
    for split in SPLITS:
        candidatos = [p for p in jsons if split in p.stem.lower()]
        # prioridade: formato antigo completo > det_20 > qualquer outro
        candidatos.sort(key=lambda p: (
            "labels_images" not in p.name,
            not p.name.startswith("det"),
            len(str(p)),
        ))
        if candidatos:
            achados[f"{split}_json"] = candidatos[0]

    pastas = [p for p in origem.rglob("*") if p.is_dir() and p.name in SPLITS]
    for split in SPLITS:
        candidatas = [p for p in pastas if p.name == split and "images" in str(p).lower()
                      and not _ignorar(p.relative_to(origem)) and _tem_jpg(p)]
        candidatas.sort(key=lambda p: ("100k" not in str(p), len(str(p))))
        if candidatas:
            achados[f"{split}_imagens"] = candidatas[0]
    return achados


# ---------------------------------------------------------------------------
# Conversão
# ---------------------------------------------------------------------------
def _ligar_imagens(mapa: dict, dst: Path, modo: str = "auto") -> str:
    """Cria ``dst/<nome>.jpg`` para cada imagem do mapa (link simbólico relativo, hardlink ou cópia).

    Os links são por arquivo, e não da pasta inteira, porque as imagens podem
    estar espalhadas em subpastas (ver ``mapear_imagens``).
    """
    if dst.is_symlink() or dst.is_file():
        dst.unlink()
    elif dst.is_dir():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    usou = "symlink" if modo in ("auto", "symlink") else ("hardlink" if modo == "hardlink" else "copia")
    base = dst.resolve()
    for nome, img in mapa.items():
        alvo = dst / nome
        if usou == "symlink":
            try:
                os.symlink(os.path.relpath(img.resolve(), base), alvo)
                continue
            except OSError:
                if modo == "symlink":
                    raise
                usou = "hardlink"
        if usou == "hardlink":
            try:
                os.link(img, alvo)
                continue
            except OSError:
                if modo == "hardlink":
                    raise
                usou = "copia"
        shutil.copy2(img, alvo)
    return usou


def _extrair_faixas(rotulos: list) -> list:
    faixas = []
    for r in rotulos:
        cat = str(r.get("category", ""))
        if not cat.startswith("lane"):
            continue
        for poly in r.get("poly2d") or []:
            verts = poly.get("vertices") if isinstance(poly, dict) else None
            if verts is None and isinstance(r.get("poly2d"), list) and r["poly2d"] and isinstance(r["poly2d"][0], list):
                verts = r["poly2d"]
            if verts:
                attrs = r.get("attributes") or {}
                faixas.append({
                    "categoria": cat,
                    "direcao": attrs.get("laneDirection", ""),
                    "tipo": attrs.get("laneType", ""),
                    "pontos": [[float(v[0]), float(v[1])] for v in verts],
                })
    return faixas


def _ler_itens(json_path: Path):
    """Itera sobre as imagens do JSON.

    O JSON de treino do BDD100K tem ~1,5 GB; carregado inteiro com ``json.load``
    ocupa perto de 10 GB de RAM. Com o pacote ``ijson`` instalado a leitura é
    em streaming (memória constante); sem ele, cai no ``json.load``.
    """
    try:
        import ijson
    except ImportError:
        ijson = None
    if ijson is not None:
        with open(json_path, "rb") as f:
            primeiro = f.read(64).lstrip()[:1]
        if primeiro == b"[":
            with open(json_path, "rb") as f:
                yield from ijson.items(f, "item", use_float=True)
            return
    with open(json_path, encoding="utf-8") as f:
        dados = json.load(f)
    if isinstance(dados, dict) and "frames" in dados:
        dados = dados["frames"]
    yield from dados


def converter_split(json_path: Path, pasta_labels: Path, imagens_existentes: set | None = None,
                    largura=LARGURA_PADRAO, altura=ALTURA_PADRAO, min_lado=2.0,
                    guardar_faixas: bool = False) -> dict:
    """Converte um JSON do BDD100K em arquivos .txt do YOLO."""
    dados = _ler_itens(json_path)

    pasta_labels.mkdir(parents=True, exist_ok=True)
    contagem = Counter()
    imagens_por_classe = Counter()
    descartadas = Counter()
    faixas = {}
    n_imgs = 0
    sem_imagem = 0

    for item in dados:
        nome = item.get("name") or item.get("videoName")
        if not nome:
            continue
        nome = Path(nome).name
        if imagens_existentes is not None and nome not in imagens_existentes:
            sem_imagem += 1
            continue
        rotulos = item.get("labels") or []
        linhas = []
        classes_na_imagem = set()
        for r in rotulos:
            box = r.get("box2d")
            if not box:
                continue
            classe = classe_do_rotulo(r.get("category"), r.get("attributes"))
            if classe is None:
                descartadas[r.get("category")] += 1
                continue
            yolo = caixa_para_yolo(box["x1"], box["y1"], box["x2"], box["y2"], largura, altura, min_lado)
            if yolo is None:
                descartadas["caixa_pequena"] += 1
                continue
            linhas.append(f"{ID[classe]} " + " ".join(f"{v:.6f}" for v in yolo))
            contagem[classe] += 1
            classes_na_imagem.add(classe)
        for c in classes_na_imagem:
            imagens_por_classe[c] += 1
        (pasta_labels / (Path(nome).stem + ".txt")).write_text("\n".join(linhas) + ("\n" if linhas else ""))
        n_imgs += 1
        if guardar_faixas:
            fx = _extrair_faixas(rotulos)
            if fx:
                faixas[nome] = fx

    return {
        "imagens": n_imgs,
        "imagens_sem_arquivo": sem_imagem,
        "instancias": {c: contagem.get(c, 0) for c in CLASSES},
        "imagens_por_classe": {c: imagens_por_classe.get(c, 0) for c in CLASSES},
        "descartadas": dict(descartadas),
        "faixas": faixas,
    }


def escrever_lista(destino: Path, split: str) -> Path:
    """Lista ``./images/<split>/<img>.jpg`` para cada label gerado.

    O data.yaml aponta para essas listas e não para as pastas: quando
    ``images/<split>`` é um link simbólico, o Ultralytics resolve o link e
    procuraria os labels ao lado das imagens originais (no BDD100K, em
    ``bdd100k/labels/100k/...``, que não existe). Com a lista, o caminho é
    mantido e os labels são lidos de ``labels/<split>``.
    """
    stems = sorted(p.stem for p in (destino / "labels" / split).glob("*.txt"))
    arq = destino / f"{split}.txt"
    arq.write_text("".join(f"./images/{split}/{s}.jpg\n" for s in stems))
    return arq


def escrever_data_yaml(destino: Path, lista_treino: str | None = None) -> Path:
    """Escreve o data.yaml sem a chave ``path`` (o Ultralytics usa a pasta do próprio yaml)."""
    linhas = [
        "# Gerado por percepcao.dataset — BDD100K com classes em português",
        f"train: {lista_treino or 'train.txt'}",
        "val: val.txt",
        f"nc: {len(CLASSES)}",
        "names:",
    ] + [f"  {i}: {n}" for i, n in enumerate(CLASSES)]
    caminho = destino / ("data_balanceado.yaml" if lista_treino else "data.yaml")
    caminho.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    return caminho


def gerar_lista_balanceada(destino: Path, raras=("semaforo_amarelo", "semaforo_apagado"),
                           referencia="semaforo_vermelho", alvo=0.5, max_repeticoes=4) -> dict:
    """Cria ``train_balanceado.txt`` repetindo as imagens que contêm classes raras.

    Cada classe rara recebe um fator ``k = ceil(alvo * n_ref / n_rara)``, limitado
    a ``max_repeticoes``. Uma imagem é repetida pelo maior fator entre as classes
    raras que ela contém. É sobreamostragem simples (sem cópia de arquivos): o
    Ultralytics aceita uma lista .txt de imagens e mantém as repetições.
    """
    pasta_labels = destino / "labels" / "train"
    ids_raras = {ID[c]: c for c in raras}
    contagem = Counter()
    por_imagem = {}
    for txt in sorted(pasta_labels.glob("*.txt")):
        presentes = Counter()
        for linha in txt.read_text().splitlines():
            if linha.strip():
                presentes[int(linha.split()[0])] += 1
        contagem.update(presentes)
        por_imagem[txt.stem] = set(presentes)

    n_ref = contagem.get(ID[referencia], 0)
    fatores = {}
    for cid, nome in ids_raras.items():
        n = contagem.get(cid, 0)
        fatores[nome] = 1 if n == 0 else int(min(max_repeticoes, max(1, math.ceil(alvo * n_ref / n))))

    linhas = []
    repetidas = 0
    for stem, presentes in por_imagem.items():
        k = max([fatores[ids_raras[c]] for c in presentes if c in ids_raras] or [1])
        repetidas += k > 1
        linhas.extend([f"./images/train/{stem}.jpg"] * k)
    (destino / "train_balanceado.txt").write_text("\n".join(linhas) + "\n")
    return {"fatores": fatores, "imagens_repetidas": repetidas, "total_entradas": len(linhas),
            "imagens_originais": len(por_imagem)}


def converter_bdd100k(origem: Path, destino: Path, modo_imagens="auto", balancear=True,
                      alvo_balanceamento=0.5, max_repeticoes=4) -> dict:
    origem, destino = Path(origem), Path(destino)
    caminhos = localizar_dataset(origem)
    faltando = [k for k, v in caminhos.items() if v is None]
    if faltando:
        raise FileNotFoundError(f"Não encontrei {faltando} em {origem}. Achados: {caminhos}")

    destino.mkdir(parents=True, exist_ok=True)
    resumo = {"origem": {k: str(v) for k, v in caminhos.items()}, "splits": {}}
    for split in SPLITS:
        imagens = caminhos[f"{split}_imagens"]
        mapa = mapear_imagens(imagens)
        existentes = set(mapa)
        pasta_labels = destino / "labels" / split
        if pasta_labels.exists():
            shutil.rmtree(pasta_labels)
        est = converter_split(caminhos[f"{split}_json"], pasta_labels, existentes,
                              guardar_faixas=(split == "val"))
        faixas = est.pop("faixas")
        if faixas:
            (destino / "faixas_val.json").write_text(json.dumps(faixas))
        est["modo_imagens"] = _ligar_imagens(mapa, destino / "images" / split, modo_imagens)
        est["imagens_na_pasta"] = len(existentes)
        resumo["splits"][split] = est
        escrever_lista(destino, split)

    escrever_data_yaml(destino)
    if balancear:
        resumo["balanceamento"] = gerar_lista_balanceada(destino, alvo=alvo_balanceamento,
                                                         max_repeticoes=max_repeticoes)
        escrever_data_yaml(destino, "train_balanceado.txt")
    for cache in destino.rglob("*.cache"):
        cache.unlink()
    (destino / "estatisticas.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False))
    return resumo
