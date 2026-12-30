"""Etapas 5 y 6 - Expresión diferencial pareada y corrección por comparaciones múltiples.

Para cada gen y cada paciente se calcula d = log2(lesional) - log2(no lesional).
    * Prueba t pareada (SciPy): t = media(d) / (s_d / sqrt(n))
    * t moderada (método de limma, Smyth 2004): la varianza de cada gen se combina con
      una varianza "a priori" estimada de todos los genes, lo que estabiliza la prueba
      cuando hay pocos pacientes.
El log2FC es la media de d. Los p-valores se corrigen con Benjamini-Hochberg (FDR).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import special, stats
from statsmodels.stats.multitest import multipletests


def diferencias_pareadas(expresion: pd.DataFrame, anotacion: pd.DataFrame) -> pd.DataFrame:
    """Matriz gen x paciente con d = lesional - no lesional."""
    cols = {}
    for paciente, grupo in anotacion.groupby("paciente"):
        les = grupo.index[grupo["condicion"] == "lesional"][0]
        nol = grupo.index[grupo["condicion"] == "no_lesional"][0]
        cols[paciente] = expresion[les] - expresion[nol]
    return pd.DataFrame(cols)


def _trigamma_inversa(x: np.ndarray | float, iteraciones: int = 50) -> float:
    """Inversa de la función trigamma por Newton (como limma::trigammaInverse)."""
    x = float(x)
    if x > 1e7:
        return 1 / np.sqrt(x)
    if x < 1e-6:
        return 1 / x
    y = 0.5 + 1 / x
    for _ in range(iteraciones):
        tri = special.polygamma(1, y)
        dif = tri * (1 - tri / x) / special.polygamma(2, y)
        y += dif
        if -dif / y < 1e-8:
            break
    return y


def ajustar_distribucion_f(s2: np.ndarray, gl: float) -> tuple[float, float]:
    """Estima d0 y s0^2 de la distribución a priori de varianzas (limma::fitFDist)."""
    s2 = np.maximum(s2, 1e-5 * np.median(s2))
    z = np.log(s2)
    e = z - special.digamma(gl / 2) + np.log(gl / 2)
    e_media = e.mean()
    e_var = ((e - e_media) ** 2).sum() / (len(e) - 1) - special.polygamma(1, gl / 2)
    if e_var > 0:
        d0 = 2 * _trigamma_inversa(e_var)
        s0_2 = np.exp(e_media + special.digamma(d0 / 2) - np.log(d0 / 2))
    else:
        d0, s0_2 = np.inf, np.exp(e_media)
    return d0, s0_2


def expresion_diferencial(diferencias: pd.DataFrame, metodo: str = "moderada") -> pd.DataFrame:
    # genes sin variación entre pacientes (p. ej. el máximo tras normalizar por cuantiles)
    # no pueden evaluarse con una prueba t: se excluyen
    diferencias = diferencias[diferencias.var(axis=1, ddof=1) > 1e-12]
    d = diferencias.values
    n = d.shape[1]
    gl = n - 1
    media = d.mean(axis=1)
    s2 = d.var(axis=1, ddof=1)

    t_par = media / np.sqrt(s2 / n)
    p_par = 2 * stats.t.sf(np.abs(t_par), gl)

    d0, s0_2 = ajustar_distribucion_f(s2, gl)
    if np.isinf(d0):
        s2_mod, gl_mod = np.full_like(s2, s0_2), np.inf
    else:
        s2_mod = (d0 * s0_2 + gl * s2) / (d0 + gl)
        gl_mod = gl + d0
    t_mod = media / np.sqrt(s2_mod / n)
    p_mod = 2 * (stats.norm.sf(np.abs(t_mod)) if np.isinf(gl_mod) else stats.t.sf(np.abs(t_mod), gl_mod))

    tabla = pd.DataFrame({
        "log2FC": media,
        "sd_dif": np.sqrt(s2),
        "t_pareada": t_par, "p_pareada": p_par,
        "t_moderada": t_mod, "p_moderada": p_mod,
    }, index=diferencias.index)
    tabla["FDR_pareada"] = multipletests(p_par, method="fdr_bh")[1]
    tabla["FDR_moderada"] = multipletests(p_mod, method="fdr_bh")[1]
    clave = "moderada" if metodo == "moderada" else "pareada"
    tabla["p_valor"] = tabla[f"p_{clave}"]
    tabla["FDR"] = tabla[f"FDR_{clave}"]
    tabla.attrs.update(metodo=clave, n_pacientes=n, d0=d0, s0_2=s0_2)
    return tabla.sort_values("p_valor")


def clasificar(tabla: pd.DataFrame, fdr: float = 0.05, lfc: float = 1.0) -> pd.DataFrame:
    tabla = tabla.copy()
    sig = (tabla["FDR"] < fdr) & (tabla["log2FC"].abs() >= lfc)
    tabla["regulacion"] = np.where(sig & (tabla["log2FC"] > 0), "sobreexpresado",
                           np.where(sig & (tabla["log2FC"] < 0), "subexpresado", "no significativo"))
    return tabla


def marcar_consistencia(integrado: pd.DataFrame, por_conjunto: dict[str, pd.DataFrame],
                        p_max: float = 0.05) -> pd.DataFrame:
    """Gen consistente: significativo en el análisis integrado y, en CADA conjunto por separado,
    con el mismo sentido de cambio y p < p_max. Indica que el resultado no depende de un solo conjunto."""
    tabla = integrado.copy()
    signo = np.sign(tabla["log2FC"])
    ok = tabla["regulacion"] != "no significativo"
    for nombre, t in por_conjunto.items():
        lfc = t["log2FC"].reindex(tabla.index)
        tabla[f"log2FC_{nombre}"] = lfc
        tabla[f"p_{nombre}"] = t["p_valor"].reindex(tabla.index)
        ok &= (np.sign(lfc) == signo) & (tabla[f"p_{nombre}"] < p_max)
    tabla["consistente"] = ok.fillna(False)
    return tabla
