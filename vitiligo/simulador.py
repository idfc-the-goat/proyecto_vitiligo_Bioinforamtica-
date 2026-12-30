"""Datos SIMULADOS con la misma estructura que GSE65127 y GSE75819.

Solo sirven para probar la aplicación sin internet o para una demostración.
Los resultados obtenidos con estos datos NO son resultados biológicos.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .datos import ConjuntoDatos, anotar_sondas

GENES_PIGMENTO = ["TYR", "TYRP1", "DCT", "MLANA", "PMEL", "MITF", "KIT", "TRPM1", "SLC45A2",
                  "OCA2", "GPR143", "MC1R", "SLC24A5", "CDH3", "SOX10", "PAX3", "EDNRB", "RAB27A"]
GENES_INMUNES = ["CXCL10", "CXCL9", "GZMB", "PRF1", "IFNG", "STAT1", "CD8A", "HLA-DRA", "IRF1",
                 "GBP1", "CCL5", "IDO1"]


def _universo(n_genes: int, rng) -> list[str]:
    otros = [f"GEN{i:05d}" for i in range(n_genes - len(GENES_PIGMENTO) - len(GENES_INMUNES))]
    return GENES_PIGMENTO + GENES_INMUNES + otros


def _efectos(genes, rng):
    lfc = pd.Series(0.0, index=genes)
    lfc[GENES_PIGMENTO] = rng.uniform(-3.2, -1.4, len(GENES_PIGMENTO))
    lfc[GENES_INMUNES] = rng.uniform(1.0, 2.0, len(GENES_INMUNES))
    otros = rng.choice(genes[30:], 160, replace=False)
    lfc[otros] = rng.choice([-1, 1], 160) * rng.uniform(0.6, 1.6, 160)
    return lfc


def _matriz(genes, n_pac, lfc, base, rng, escala=1.0, ruido=0.35):
    """Devuelve dict condicion -> DataFrame gen x paciente (log2)."""
    efecto_paciente = rng.normal(0, 0.3, (len(genes), n_pac))
    nl = base[:, None] + efecto_paciente + rng.normal(0, ruido, (len(genes), n_pac))
    les = base[:, None] + efecto_paciente + escala * lfc.values[:, None] + rng.normal(0, ruido, (len(genes), n_pac))
    peri = base[:, None] + efecto_paciente + 0.4 * escala * lfc.values[:, None] + rng.normal(0, ruido, (len(genes), n_pac))
    return nl, les, peri


def simular(semilla: int = 7, n_genes: int = 6000) -> dict[str, ConjuntoDatos]:
    rng = np.random.default_rng(semilla)
    genes = _universo(n_genes, rng)
    lfc = _efectos(genes, rng)
    base = rng.gamma(4, 1.6, n_genes) + 3  # expresión basal en log2
    base[: len(GENES_PIGMENTO) + len(GENES_INMUNES)] = rng.uniform(8, 11, len(GENES_PIGMENTO) + len(GENES_INMUNES))

    # --- GSE65127 simulado: Affymetrix, ya en log2, 10 pacientes (L, PL, NL) + 10 controles
    nl, les, peri = _matriz(genes, 10, lfc, base, rng)
    ctrl = base[:, None] + rng.normal(0, 0.45, (n_genes, 10))
    columnas, filas, bloques = [], [], []
    gsm = 1600000
    for p in range(10):
        for etiqueta, mat in (("lesional", les), ("perilesional", peri), ("non-lesional", nl)):
            gsm += 1
            columnas.append(f"GSM{gsm}")
            bloques.append(mat[:, p])
            filas.append({"muestra": f"GSM{gsm}", "titulo": f"Vitiligo patient {p + 1}, {etiqueta} skin",
                          "fuente": f"{etiqueta} skin biopsy", "caracteristicas": f"tissue: {etiqueta} skin"})
    for c in range(10):
        gsm += 1
        columnas.append(f"GSM{gsm}")
        bloques.append(ctrl[:, c])
        filas.append({"muestra": f"GSM{gsm}", "titulo": f"Healthy control {c + 1}",
                      "fuente": "normal skin biopsy", "caracteristicas": "tissue: healthy skin"})
    a_gen = pd.DataFrame(np.column_stack(bloques), index=genes, columns=columnas)
    # sondas Affymetrix: algunos genes con 2 sondas, algunas sondas sin anotación
    sondas, mapa, valores = [], {}, []
    for i, g in enumerate(genes):
        n_sondas = 2 if rng.random() < 0.25 else 1
        for k in range(n_sondas):
            pid = f"{200000 + i * 3 + k}_at" if k == 0 else f"{200000 + i * 3 + k}_s_at"
            sondas.append(pid)
            mapa[pid] = g if rng.random() > 0.05 else f"{g} /// {g}-AS1"
            valores.append(a_gen.loc[g].values - (0 if k == 0 else rng.uniform(0.5, 2)))
    for j in range(300):  # sondas de control sin gen
        sondas.append(f"AFFX-{j}_at")
        valores.append(rng.normal(6, 1, a_gen.shape[1]))
    expr_a = pd.DataFrame(valores, index=sondas, columns=columnas)
    gpl_a = anotar_sondas(pd.DataFrame({"ID": list(mapa), "Gene Symbol": list(mapa.values())}))
    muestras_a = pd.DataFrame(filas).set_index("muestra")

    # --- GSE75819 simulado: Illumina, escala lineal (no log), 15 pacientes (L, NL), efecto de lote
    nl, les, _ = _matriz(genes, 15, lfc, base * 0.8 + 2.5, rng, escala=0.75, ruido=0.3)
    columnas, filas, bloques = [], [], []
    gsm = 1960000
    for p in range(15):
        for etiqueta, corto, mat in (("lesional", "L", les), ("non-lesional", "NL", nl)):
            gsm += 1
            columnas.append(f"GSM{gsm}")
            bloques.append(mat[:, p])
            filas.append({"muestra": f"GSM{gsm}", "titulo": f"V{p + 1:02d}_{corto}", "fuente": "skin",
                          "caracteristicas": f"tissue: {etiqueta} skin | patient id: V{p + 1:02d}",
                          "tissue": f"{etiqueta} skin", "patient id": f"V{p + 1:02d}"})
    b_log = pd.DataFrame(np.column_stack(bloques), index=genes, columns=columnas)
    b_log = b_log + rng.normal(0, 0.15, b_log.shape[1])  # desplazamiento técnico por muestra
    ids = [f"ILMN_{1650000 + i}" for i in range(n_genes)]
    lineal = np.power(2, b_log.values) + rng.normal(40, 8, b_log.shape)   # señal + fondo
    restar = np.array([p < 6 for p in range(15) for _ in (0, 1)])          # 6 pacientes con fondo restado
    lineal[:, restar] -= 70   # al restar el fondo, las sondas no expresadas quedan <= 0
    expr_b = pd.DataFrame(lineal, index=ids, columns=columnas)
    gpl_b = anotar_sondas(pd.DataFrame({"ID": ids, "Symbol": genes}))
    muestras_b = pd.DataFrame(filas).set_index("muestra")

    nota = "DATOS SIMULADOS: solo para prueba/demostración, no son resultados biológicos."
    return {
        "GSE65127": ConjuntoDatos("GSE65127", "GPL570 (simulado)", expr_a, gpl_a, muestras_a, [nota]),
        "GSE75819": ConjuntoDatos("GSE75819", "GPL6884 (simulado)", expr_b, gpl_b, muestras_b, [nota]),
    }


def lfc_verdadero(semilla: int = 7, n_genes: int = 6000) -> pd.Series:
    rng = np.random.default_rng(semilla)
    genes = _universo(n_genes, rng)
    return _efectos(genes, rng)
