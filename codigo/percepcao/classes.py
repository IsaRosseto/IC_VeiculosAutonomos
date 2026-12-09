"""Esquema de classes em português usado nos treinos finais.

O BDD100K tem uma única categoria ``traffic light`` com o atributo
``trafficLightColor``. Aqui ela é desmembrada em quatro classes, uma por
estado do semáforo. As demais categorias de detecção são mantidas (com nome
em português) para que o modelo continue aprendendo o contexto da cena.
"""

from __future__ import annotations

CLASSES = [
    "pedestre",           # 0
    "ciclista",           # 1  (rider)
    "carro",              # 2
    "onibus",             # 3
    "caminhao",           # 4
    "bicicleta",          # 5
    "moto",               # 6
    "trem",               # 7
    "placa_transito",     # 8
    "semaforo_vermelho",  # 9
    "semaforo_amarelo",   # 10
    "semaforo_verde",     # 11
    "semaforo_apagado",   # 12
]

ID = {nome: i for i, nome in enumerate(CLASSES)}

# Classes analisadas individualmente no artigo (Tabelas II a IV)
CLASSES_FOCO = [
    "placa_transito",
    "semaforo_vermelho",
    "semaforo_verde",
    "semaforo_amarelo",
    "semaforo_apagado",
]

ROTULOS = {
    "pedestre": "Pedestre",
    "ciclista": "Ciclista",
    "carro": "Carro",
    "onibus": "Ônibus",
    "caminhao": "Caminhão",
    "bicicleta": "Bicicleta",
    "moto": "Moto",
    "trem": "Trem",
    "placa_transito": "Placa de trânsito",
    "semaforo_vermelho": "Semáforo vermelho",
    "semaforo_amarelo": "Semáforo amarelo",
    "semaforo_verde": "Semáforo verde",
    "semaforo_apagado": "Semáforo apagado",
}

# Categorias do BDD100K -> classe. Cobre o formato antigo (bdd100k_labels_images_*.json)
# e o formato novo (det_20 / Scalabel).
CATEGORIA_BDD = {
    "person": "pedestre",
    "pedestrian": "pedestre",
    "rider": "ciclista",
    "car": "carro",
    "bus": "onibus",
    "truck": "caminhao",
    "bike": "bicicleta",
    "bicycle": "bicicleta",
    "motor": "moto",
    "motorcycle": "moto",
    "train": "trem",
    "traffic sign": "placa_transito",
}

# Valores do atributo trafficLightColor nos dois formatos
COR_SEMAFORO = {
    "red": "semaforo_vermelho",
    "r": "semaforo_vermelho",
    "yellow": "semaforo_amarelo",
    "y": "semaforo_amarelo",
    "green": "semaforo_verde",
    "g": "semaforo_verde",
    "none": "semaforo_apagado",
    "na": "semaforo_apagado",
    "": "semaforo_apagado",
}


def classe_do_rotulo(categoria: str, atributos: dict | None) -> str | None:
    """Retorna o nome da classe para um rótulo do BDD100K ou None se for ignorado."""
    categoria = (categoria or "").strip().lower()
    if categoria == "traffic light":
        cor = str((atributos or {}).get("trafficLightColor", "none") or "none").strip().lower()
        return COR_SEMAFORO.get(cor, "semaforo_apagado")
    return CATEGORIA_BDD.get(categoria)
