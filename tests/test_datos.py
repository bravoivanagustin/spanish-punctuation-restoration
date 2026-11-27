import runpy

import numpy as np

from puntuacion import atributos, csv_tokens, etiquetas, metricas
from puntuacion.etiquetas import etiquetar, reconstruir


def test_autocontroles_de_etiquetas():
    runpy.run_path(etiquetas.__file__, run_name="__main__")


def test_ida_y_vuelta_del_csv_por_tokens():
    csv_tokens._pruebas()


def test_etiquetas_de_una_pregunta():
    assert etiquetar("¿Cuándo salimos? Ya es tarde.") == [
        ("cuándo", "¿", "vacío", 1),
        ("salimos", "vacío", "?", 0),
        ("ya", "vacío", "vacío", 1),
        ("es", "vacío", "vacío", 0),
        ("tarde", "vacío", ".", 0),
    ]
    assert reconstruir(etiquetar("La ONU, en Nueva York.")) == "La ONU, en Nueva York."


def test_atributos_tienen_las_columnas_esperadas():
    tabla = atributos.atributos(["canción", "rápidamente", "mcdonald's"], n_tokens=[2, 3, 6])
    assert list(tabla.columns) == atributos.COLUMNAS_FORMA + [atributos.COLUMNA_TOKENS]
    assert tabla.loc[1, "termina_en_mente"] == 1
    assert tabla.loc[0, "termina_en_cion"] == 1


def test_f1_perfecto_y_columnas():
    y = np.array([[0, 0, 0], [1, 3, 1], [0, 2, 3], [0, 1, 2]])
    f1 = metricas.f1_tareas(y, y)
    assert set(f1) == {"ini", "fin", "cap", "promedio"}
    assert all(v == 1.0 for v in f1.values())
