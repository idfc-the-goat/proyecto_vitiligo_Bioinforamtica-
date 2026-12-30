"""Etapa 4 - Integración de las dos plataformas y corrección del efecto de lote con ComBat.

Implementación del ComBat paramétrico con Bayes empírico (Johnson, Li y Rabinovic, 2007),
el mismo algoritmo de sva::ComBat en R. Se incluye la condición (lesional / no lesional)
como covariable para que la corrección del lote NO borre la diferencia biológica.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def unir_conjuntos(matrices: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.Series]:
    """Une matrices gen x muestra usando solo los genes presentes en todas.

    Devuelve (matriz_unida, lote) donde lote indica de qué GSE viene cada muestra."""
    genes = None
    for m in matrices.values():
        genes = m.index if genes is None else genes.intersection(m.index)
    partes, lotes = [], []
    for nombre, m in matrices.items():
        partes.append(m.loc[genes])
        lotes += [nombre] * m.shape[1]
    unida = pd.concat(partes, axis=1)
    return unida, pd.Series(lotes, index=unida.columns, name="lote")


def _prior_gamma(delta_hat: np.ndarray) -> tuple[float, float]:
    m, s2 = delta_hat.mean(), delta_hat.var(ddof=1)
    return (2 * s2 + m ** 2) / s2, (m * s2 + m ** 3) / s2


def combat(datos: pd.DataFrame, lote: pd.Series, covariable: pd.Series | None = None,
           tolerancia: float = 1e-4, max_iter: int = 1000) -> pd.DataFrame:
    """ComBat paramétrico. datos: genes x muestras (log2). lote/covariable: por muestra."""
    X = datos.values.astype(float)
    n_genes, n = X.shape
    lotes = pd.Categorical(lote.loc[datos.columns])
    B = pd.get_dummies(lotes).values.astype(float)            # n x k (diseño de lote)
    k = B.shape[1]
    n_por_lote = B.sum(axis=0)
    if covariable is not None:
        C = pd.get_dummies(pd.Categorical(covariable.loc[datos.columns]), drop_first=True).values.astype(float)
        diseno = np.hstack([B, C])
    else:
        diseno = B

    # 1) estandarizar: quitar media global y efecto de la covariable, dividir por varianza agrupada
    beta = np.linalg.lstsq(diseno, X.T, rcond=None)[0]       # p x genes
    media_global = (n_por_lote / n) @ beta[:k]
    var_agrupada = ((X - (diseno @ beta).T) ** 2).mean(axis=1)
    media_estandar = np.tile(media_global[:, None], (1, n))
    if diseno.shape[1] > k:
        tmp = diseno.copy()
        tmp[:, :k] = 0
        media_estandar += (tmp @ beta).T
    Z = (X - media_estandar) / np.sqrt(var_agrupada)[:, None]

    # 2) estimadores por lote: gamma (aditivo) y delta (multiplicativo)
    gamma_hat = np.linalg.solve(B.T @ B, B.T @ Z.T)          # k x genes
    delta_hat = np.vstack([Z[:, B[:, i] == 1].var(axis=1, ddof=1) for i in range(k)])

    # 3) Bayes empírico: se "encoge" cada estimador hacia el comportamiento de todos los genes
    gamma_star, delta_star = np.empty_like(gamma_hat), np.empty_like(delta_hat)
    for i in range(k):
        g_bar, t2 = gamma_hat[i].mean(), gamma_hat[i].var(ddof=1)
        a, b = _prior_gamma(delta_hat[i])
        Zi = Z[:, B[:, i] == 1]
        ni = n_por_lote[i]
        g_old, d_old = gamma_hat[i].copy(), delta_hat[i].copy()
        for _ in range(max_iter):
            g_new = (t2 * ni * gamma_hat[i] + d_old * g_bar) / (t2 * ni + d_old)
            suma2 = ((Zi - g_new[:, None]) ** 2).sum(axis=1)
            d_new = (0.5 * suma2 + b) / (ni / 2 + a - 1)
            cambio = max(np.max(np.abs(g_new - g_old) / np.abs(g_old).clip(1e-12)),
                         np.max(np.abs(d_new - d_old) / d_old.clip(1e-12)))
            g_old, d_old = g_new, d_new
            if cambio < tolerancia:
                break
        gamma_star[i], delta_star[i] = g_old, d_old

    # 4) quitar el efecto del lote y volver a la escala original
    ajustado = Z.copy()
    for i in range(k):
        cols = B[:, i] == 1
        ajustado[:, cols] = (Z[:, cols] - gamma_star[i][:, None]) / np.sqrt(delta_star[i])[:, None]
    ajustado = ajustado * np.sqrt(var_agrupada)[:, None] + media_estandar
    return pd.DataFrame(ajustado, index=datos.index, columns=datos.columns)
