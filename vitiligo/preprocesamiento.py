"""Etapas 2 y 3 - Control de calidad, transformación log2, normalización por cuantiles,
paso de sondas a genes y filtro de genes poco expresados."""
from __future__ import annotations

import numpy as np
import pandas as pd


def necesita_log2(expresion: pd.DataFrame) -> bool:
    """Regla usada por GEO2R: si los cuantiles indican escala lineal, hay que aplicar log2."""
    qx = np.nanquantile(expresion.values, [0.0, 0.25, 0.5, 0.75, 0.99, 1.0])
    return bool(qx[4] > 100 or (qx[5] - qx[0] > 50 and qx[1] > 0))


def transformar_log2(expresion: pd.DataFrame) -> tuple[pd.DataFrame, bool, pd.Series]:
    """Aplica log2 si el conjunto está en escala lineal.

    En Illumina, algunas muestras se depositan con el fondo (background) ya restado y tienen
    valores <= 0 en las sondas no expresadas. A esas muestras se les suma una constante
    (1 - percentil 0,1 % de la muestra) para que todos los valores sean positivos, lo que
    equivale aproximadamente a devolverles el nivel de fondo. Así las sondas de ruido quedan
    en un nivel bajo y estable, en lugar de producir logaritmos extremos.

    Devuelve (log2, aplicado, fondo_restado) donde fondo_restado indica qué muestras se desplazaron.
    """
    fondo_restado = pd.Series(False, index=expresion.columns)
    if not necesita_log2(expresion):
        return expresion.copy(), False, fondo_restado
    datos = expresion.copy()
    for col in datos.columns:
        x = datos[col]
        if (x <= 0).any():
            fondo_restado[col] = True
            datos[col] = x + (1 - np.nanquantile(x.values, 0.001))
        datos[col] = datos[col].clip(lower=1)
    return np.log2(datos), True, fondo_restado


def quitar_sondas_incompletas(expresion: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    limpio = expresion.dropna(axis=0, how="any")
    return limpio, expresion.shape[0] - limpio.shape[0]


def normalizar_cuantiles(expresion: pd.DataFrame) -> pd.DataFrame:
    """Normalización por cuantiles: todas las muestras quedan con la misma distribución.

    1) se ordena cada columna, 2) se promedia cada rango entre muestras,
    3) cada valor se reemplaza por el promedio de su rango (empates: promedio de rangos).
    """
    valores = expresion.values
    orden = np.sort(valores, axis=0)
    media_por_rango = orden.mean(axis=1)
    resultado = np.empty_like(valores, dtype=float)
    posiciones = np.arange(len(media_por_rango))
    for j in range(valores.shape[1]):
        rangos = pd.Series(valores[:, j]).rank(method="average").values - 1
        resultado[:, j] = np.interp(rangos, posiciones, media_por_rango)
    return pd.DataFrame(resultado, index=expresion.index, columns=expresion.columns)


def sondas_a_genes(expresion: pd.DataFrame, sonda_gen: pd.Series) -> pd.DataFrame:
    """Varias sondas pueden medir el mismo gen: se conserva la de mayor expresión media."""
    comunes = expresion.index.intersection(sonda_gen.index)
    sub = expresion.loc[comunes].copy()
    sub["_gen"] = sonda_gen.loc[comunes].values
    sub["_media"] = sub.drop(columns="_gen").mean(axis=1)
    mejor = sub.sort_values("_media", ascending=False).drop_duplicates("_gen")
    return mejor.drop(columns="_media").set_index("_gen").rename_axis("gen").sort_index()


def filtrar_poco_expresados(expresion: pd.DataFrame, fraccion: float) -> pd.DataFrame:
    """Elimina la fracción de genes con menor expresión media (ruido de fondo)."""
    if fraccion <= 0:
        return expresion
    umbral = expresion.mean(axis=1).quantile(fraccion)
    return expresion[expresion.mean(axis=1) > umbral]


def resumen_calidad(expresion: pd.DataFrame) -> pd.DataFrame:
    """Estadísticas descriptivas por muestra y marca de posibles atípicas (|z| de la mediana > 3)."""
    tabla = expresion.describe().T[["mean", "std", "min", "25%", "50%", "75%", "max"]]
    tabla.columns = ["media", "desv_est", "min", "q1", "mediana", "q3", "max"]
    z = (tabla["mediana"] - tabla["mediana"].mean()) / (tabla["mediana"].std(ddof=1) or 1)
    corr = expresion.corr().to_numpy(copy=True)
    np.fill_diagonal(corr, np.nan)
    tabla["corr_media"] = np.nanmean(corr, axis=1)
    zc = (tabla["corr_media"] - tabla["corr_media"].mean()) / (tabla["corr_media"].std(ddof=1) or 1)
    tabla["posible_atipica"] = (z.abs() > 3) | (zc < -3)
    return tabla


def zscore_filas(expresion: pd.DataFrame) -> pd.DataFrame:
    """Z-score por gen (solo para visualizar en el heatmap)."""
    centrado = expresion.sub(expresion.mean(axis=1), axis=0)
    return centrado.div(expresion.std(axis=1, ddof=1).replace(0, np.nan), axis=0)
