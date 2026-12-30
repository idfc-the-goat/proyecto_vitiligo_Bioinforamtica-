"""Asignación de condición (lesional / no lesional) y paciente a cada muestra.

GEO describe las muestras con texto libre, así que la asignación automática usa reglas
por palabras clave y SIEMPRE debe revisarse. La tabla corregida se guarda en
config/anotacion_<GSE>.csv y tiene prioridad sobre las reglas automáticas.
"""
from __future__ import annotations

import os
import re

import pandas as pd

LESIONAL, NO_LESIONAL, PERILESIONAL, CONTROL = "lesional", "no_lesional", "perilesional", "control"

# El orden importa: "non-lesional" contiene "lesional", "perilesional" también.
REGLAS = [
    (PERILESIONAL, [r"peri[\s-]?lesion", r"\bpl\b"]),
    (NO_LESIONAL, [r"non[\s-]?lesion", r"nonlesion", r"un[\s-]?involved", r"non[\s-]?depigment",
                   r"normal[\s-]appearing", r"unaffected", r"\bnl\b", r"non[\s-]?vitiligo",
                   r"normal vitiligo skin"]),  # GSE75819: piel normal del paciente con vitiligo
    (LESIONAL, [r"(?<!non)(?<!non-)(?<!non )lesion", r"depigment", r"\bl\b", r"vitiligo skin",
                r"involved"]),
    (CONTROL, [r"healthy", r"control", r"normal skin", r"\bhc\b", r"\bnormal\b"]),
]

CLAVES_PACIENTE = ["patient", "individual", "subject", "donor", "patient id", "subject id"]


def _texto(fila: pd.Series) -> str:
    return " ".join(str(v) for v in fila.values if isinstance(v, str)).lower()


def condicion_automatica(fila: pd.Series) -> str:
    texto = _texto(fila)
    for condicion, patrones in REGLAS:
        if any(re.search(p, texto) for p in patrones):
            return condicion
    return "sin_asignar"


def paciente_automatico(fila: pd.Series) -> str | None:
    for clave in CLAVES_PACIENTE:
        if clave in fila.index and isinstance(fila[clave], str) and fila[clave].strip():
            return fila[clave].strip()
    titulo = str(fila.get("titulo", ""))
    m = re.search(r"\[(\d{3,})_S\d+", titulo)            # GSE65127: "Lesional [9021_S11_LST]"
    if m:
        return f"P{m.group(1)}"
    m = re.match(r"\s*(VD\d+)[NV]\s*$", titulo, flags=re.I)  # GSE75819: "VD13N" / "VD13V"
    if m:
        return m.group(1).upper()
    m = re.search(r"(?:patient|pt|p|subject|donor|individual|v)[\s_#-]*0*(\d+)", titulo, flags=re.I)
    return f"P{int(m.group(1))}" if m else None


def anotar(muestras: pd.DataFrame) -> pd.DataFrame:
    tabla = pd.DataFrame(index=muestras.index)
    tabla["titulo"] = muestras.get("titulo", "")
    tabla["condicion"] = muestras.apply(condicion_automatica, axis=1)
    tabla["paciente"] = muestras.apply(paciente_automatico, axis=1)
    return tabla


def ruta_anotacion(gse_id: str, carpeta: str = "config") -> str:
    return os.path.join(carpeta, f"anotacion_{gse_id}.csv")


def cargar_o_anotar(gse_id: str, muestras: pd.DataFrame, carpeta: str = "config") -> tuple[pd.DataFrame, bool]:
    """Devuelve (tabla, viene_de_archivo)."""
    ruta = ruta_anotacion(gse_id, carpeta)
    if os.path.exists(ruta):
        tabla = pd.read_csv(ruta, index_col=0, dtype=str)
        tabla = tabla.reindex(muestras.index)
        return tabla, True
    return anotar(muestras), False


def guardar(gse_id: str, tabla: pd.DataFrame, carpeta: str = "config") -> str:
    os.makedirs(carpeta, exist_ok=True)
    ruta = ruta_anotacion(gse_id, carpeta)
    tabla.to_csv(ruta)
    return ruta


def pares_completos(tabla: pd.DataFrame) -> pd.DataFrame:
    """Conserva solo pacientes con una muestra lesional y una no lesional (diseño pareado)."""
    sub = tabla[tabla["condicion"].isin([LESIONAL, NO_LESIONAL]) & tabla["paciente"].notna()]
    conteo = sub.groupby("paciente")["condicion"].agg(lambda c: set(c) == {LESIONAL, NO_LESIONAL})
    validos = conteo[conteo].index
    sub = sub[sub["paciente"].isin(validos)]
    # si un paciente tuviera réplicas, se queda la primera de cada condición
    return sub.reset_index().drop_duplicates(["paciente", "condicion"]).set_index(sub.index.name or "index")
