import json

import numpy as np

from percepcao.deteccao.avaliacao import gerar_relatorio, holm, comparacao_estatistica
from percepcao.dados.classes import CLASSES


def _fake(modelo, semente, base, rng):
    pc = {c: {"ap50": base + rng.normal(0, 0.01), "ap50_95": base / 2, "precision": base + 0.1,
              "recall": base - 0.05, "instancias": 100} for c in CLASSES}
    return {"modelo": modelo, "semente": semente, "map50": base, "map50_95": base / 2, "precision": base + 0.1,
            "recall": base - 0.05, "parametros_m": 20.0, "tempo_treino_s": 3600 * 20, "por_classe": pc}


def test_holm():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_estatistica_detecta_diferenca():
    rng = np.random.default_rng(0)
    res = [_fake(m, s, b, rng) for s in (0, 1, 2) for m, b in (("a", 0.50), ("b", 0.55), ("c", 0.60))]
    est = comparacao_estatistica(res, ["a", "b", "c"])
    assert est["friedman"]["p"] < 0.001
    assert all(w["significativo"] for w in est["wilcoxon"])
    assert est["posto_medio"]["c"] < est["posto_medio"]["a"]


def test_relatorio(tmp_path):
    rng = np.random.default_rng(1)
    for m, b in (("v8m", 0.5), ("v11m", 0.55), ("26m", 0.52)):
        for s in (0, 1):
            d = tmp_path / f"{m}_s{s}"
            d.mkdir()
            (d / "avaliacao.json").write_text(json.dumps(_fake(m, s, b, rng)))
    md = gerar_relatorio(tmp_path, ["v8m", "v10m", "v11m", "26m"], {"v8m": "YOLOv8m", "v11m": "YOLOv11m", "26m": "YOLO26m"})
    assert "Tabela I" in md and "Friedman" in md
    assert (tmp_path / "fig_metricas_globais.png").exists()
    assert (tmp_path / "tabela2_ap50.csv").exists()
