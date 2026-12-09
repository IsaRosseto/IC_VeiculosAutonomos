"""Pacote de percepção visual da IC, organizado por tema.

- ``dados``: esquema de classes e conversão do BDD100K;
- ``deteccao``: treino, avaliação e custo das arquiteturas YOLO;
- ``semaforos``: cor do semáforo (HSV e classificador) e avaliação por cor;
- ``placas``: reconhecimento do tipo de placa (segundo estágio);
- ``faixas``: detector geométrico, cenas sintéticas, segmentação e avaliação;
- ``sistema``: junção dos módulos e decisão (seguir / reduzir / parar).
"""

__version__ = "1.1.0"
