"""Corre en cadena las corridas de los modelos clásicos (embeddings y atributos) con scripts/rf.py, una por una.

    nohup uv run python scripts/correr_rf.py > resultados/rf_log.txt 2>&1 &     # todo (~1,5 h en CPU)
    uv run python scripts/correr_rf.py --modelo atributos                             # solo atributos (~10 min)
    uv run python scripts/correr_rf.py --solo A2hp_forma_tokens embeddings_hp    # algunas

- Retoma: las corridas ya terminadas (tienen `f1_por_clase.csv`) no se repiten; con --rehacer, sí. Los barridos
  cortados a la mitad siguen desde su `barrido.csv`.
- atributos: A0 (piso), A1 (10 atributos de forma), A2 (+ n_tokens, el modelo reportado) y las dos con búsqueda de
  hiperparámetros. embeddings: la base y la de búsqueda. Mismo protocolo de búsqueda para los dos (src/puntuacion/barrido_rf.py).
"""

import argparse
import subprocess
import sys

from puntuacion.rf import RAIZ, RESULTADOS, log

RF = RAIZ / "scripts" / "rf.py"

HP = "con búsqueda de hiperparámetros (src/puntuacion/barrido_rf.py: 21 candidatos, el mejor de cada tarea por F1 en val)"
CORRIDAS = [
    # (modelo, nombre, argumentos, notas)
    ("atributos", "A0_mayoritaria", ["--mayoritaria"], ""),
    ("atributos", "A1_forma", ["--atributos", "forma"], "RF atributos con los 10 atributos de forma de la palabra"),
    (
        "atributos",
        "A2_forma_tokens",
        ["--atributos", "completo", "--analisis"],
        "RF atributos completo: 10 atributos de forma + n_tokens",
    ),
    ("atributos", "A1hp_forma", ["--atributos", "forma", "--barrido"], f"RF atributos A1 {HP}"),
    ("atributos", "A2hp_forma_tokens", ["--atributos", "completo", "--barrido", "--analisis"], f"RF atributos A2 {HP}"),
    ("embeddings", "embeddings", ["--analisis"], "RF embeddings: promedio de embeddings de mBERT, configuración base"),
    ("embeddings", "embeddings_hp", ["--barrido"], f"RF embeddings {HP}"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", choices=["embeddings", "atributos"], help="solo las de un modelo")
    ap.add_argument("--solo", nargs="+", metavar="NOMBRE", help="solo estas corridas")
    ap.add_argument("--rehacer", action="store_true", help="vuelve a correr las que ya estaban")
    a = ap.parse_args()

    for modelo, nombre, args, notas in CORRIDAS:
        if (a.modelo and modelo != a.modelo) or (a.solo and nombre not in a.solo):
            continue
        if (RESULTADOS[modelo] / nombre / "f1_por_clase.csv").exists() and not a.rehacer:
            log(f"{modelo} {nombre}: ya estaba")
            continue
        log(f"{modelo} {nombre}: arranca")
        cmd = [sys.executable, str(RF), "--modelo", modelo, "--nombre", nombre, *args, "--notas", notas]
        if subprocess.run(cmd).returncode:
            sys.exit(f"falló {modelo} {nombre}")
    log("todas listas")


if __name__ == "__main__":
    main()
