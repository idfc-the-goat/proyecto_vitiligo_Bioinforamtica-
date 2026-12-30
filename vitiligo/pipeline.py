"""Orquestador: ejecuta todas las etapas del diagrama de flujo en orden.

Lo usan tanto la interfaz (app.py) como la línea de comandos (ejecutar_analisis.py)."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from . import anotacion as an
from . import estadistica as est
from . import integracion as integ
from . import preprocesamiento as pre
from .datos import ConjuntoDatos


@dataclass
class Parametros:
    fraccion_filtro: float = 0.20      # genes con menor expresión media que se descartan
    fdr: float = 0.05
    lfc: float = 1.0
    metodo: str = "moderada"           # "moderada" (estilo limma) o "pareada" (t de Student)
    n_heatmap: int = 50


@dataclass
class ResultadoConjunto:
    nombre: str
    log_aplicado: bool
    sondas_descartadas: int
    log2: pd.DataFrame                 # sondas x muestras (pares) tras log2
    normalizado: pd.DataFrame          # sondas x muestras tras cuantiles
    genes: pd.DataFrame                # gen x muestras
    calidad: pd.DataFrame
    anotacion: pd.DataFrame            # solo pares completos
    lote: pd.Series | None = None      # lote de cada muestra (subgrupos si el procesamiento difiere)
    deg: pd.DataFrame | None = None    # análisis del conjunto por separado


@dataclass
class Resultados:
    parametros: Parametros
    conjuntos: dict[str, ResultadoConjunto] = field(default_factory=dict)
    unida: pd.DataFrame | None = None
    unida_filtrada: pd.DataFrame | None = None
    corregida: pd.DataFrame | None = None
    lote: pd.Series | None = None
    condicion: pd.Series | None = None
    anotacion: pd.DataFrame | None = None
    diferencias: pd.DataFrame | None = None
    deg: pd.DataFrame | None = None
    log: list = field(default_factory=list)


def preprocesar_conjunto(cd: ConjuntoDatos, tabla_anot: pd.DataFrame) -> ResultadoConjunto:
    pares = an.pares_completos(tabla_anot)
    if pares.empty:
        raise ValueError(f"{cd.nombre}: no hay pares lesional/no lesional. "
                         f"Revise config/anotacion_{cd.nombre}.csv (columnas condicion y paciente).")
    expr = cd.expresion[pares.index]
    log2, aplicado, fondo = pre.transformar_log2(expr)
    log2, descartadas = pre.quitar_sondas_incompletas(log2)
    # si dentro del conjunto hay muestras con y sin fondo restado, se tratan como dos lotes
    if 0 < fondo.sum() < len(fondo):
        lote = fondo.map({True: f"{cd.nombre} (fondo restado)", False: f"{cd.nombre} (sin restar)"})
        norm = pd.concat([pre.normalizar_cuantiles(log2[g.index]) for _, g in lote.groupby(lote)], axis=1)[log2.columns]
    else:
        lote = pd.Series(cd.nombre, index=log2.columns)
        norm = pre.normalizar_cuantiles(log2)
    genes = pre.sondas_a_genes(norm, cd.sonda_gen)
    return ResultadoConjunto(cd.nombre, aplicado, descartadas, log2, norm, genes,
                             pre.resumen_calidad(norm), pares, lote=lote)


def ejecutar(conjuntos: dict[str, ConjuntoDatos], anotaciones: dict[str, pd.DataFrame],
             p: Parametros | None = None) -> Resultados:
    p = p or Parametros()
    r = Resultados(p)

    # Etapas 1-3: por conjunto
    for nombre, cd in conjuntos.items():
        rc = preprocesar_conjunto(cd, anotaciones[nombre])
        r.conjuntos[nombre] = rc
        r.log.append(f"{nombre}: {rc.anotacion['paciente'].nunique()} pacientes pareados, "
                     f"{cd.expresion.shape[0]} sondas -> {rc.genes.shape[0]} genes; "
                     f"log2 {'aplicado' if rc.log_aplicado else 'no necesario (ya en log2)'}; "
                     f"{rc.sondas_descartadas} sondas con valores faltantes descartadas"
                     + (f"; {rc.lote.nunique()} subgrupos de procesamiento: "
                        + ", ".join(f"{k} = {v}" for k, v in rc.lote.value_counts().items())
                        if rc.lote.nunique() > 1 else "") + ".")

    # Etapa 4: integración + filtro + ComBat
    r.unida, _ = integ.unir_conjuntos({n: rc.genes for n, rc in r.conjuntos.items()})
    r.lote = pd.concat([rc.lote for rc in r.conjuntos.values()]).loc[r.unida.columns].rename("lote")
    r.anotacion = pd.concat([rc.anotacion.assign(paciente=rc.anotacion["paciente"].astype(str).radd(n + "_"))
                             for n, rc in r.conjuntos.items()])
    r.condicion = r.anotacion["condicion"].loc[r.unida.columns]
    r.unida_filtrada = pre.filtrar_poco_expresados(r.unida, p.fraccion_filtro)
    r.corregida = integ.combat(r.unida_filtrada, r.lote, r.condicion)
    r.log.append(f"Integración: {r.unida.shape[0]} genes comunes, {r.unida_filtrada.shape[0]} tras filtrar "
                 f"el {p.fraccion_filtro:.0%} menos expresado; {r.unida.shape[1]} muestras "
                 f"({r.anotacion['paciente'].nunique()} pacientes).")

    # Etapas 5-6: expresión diferencial pareada + FDR
    r.diferencias = est.diferencias_pareadas(r.corregida, r.anotacion.loc[r.corregida.columns])
    r.deg = est.clasificar(est.expresion_diferencial(r.diferencias, p.metodo), p.fdr, p.lfc)
    n_up = (r.deg["regulacion"] == "sobreexpresado").sum()
    n_down = (r.deg["regulacion"] == "subexpresado").sum()
    r.log.append(f"Expresión diferencial ({r.deg.attrs['metodo']}, n = {r.deg.attrs['n_pacientes']} pares): "
                 f"{n_up} sobreexpresados y {n_down} subexpresados (FDR < {p.fdr}, |log2FC| >= {p.lfc}).")

    # Comprobación de robustez: cada conjunto por separado
    for nombre, rc in r.conjuntos.items():
        g = rc.genes.loc[rc.genes.index.intersection(r.corregida.index)]
        dif = est.diferencias_pareadas(g, rc.anotacion)
        rc.deg = est.clasificar(est.expresion_diferencial(dif, p.metodo), p.fdr, p.lfc)
    r.deg = est.marcar_consistencia(r.deg, {n: rc.deg for n, rc in r.conjuntos.items()})
    cons = r.deg[r.deg["consistente"]]
    lfc_a, lfc_b = (r.deg[f"log2FC_{n}"] for n in list(r.conjuntos)[:2])
    r.log.append(f"Consistencia: {len(cons)} DEG cambian en el mismo sentido y con p < 0,05 en ambos conjuntos "
                 f"({(cons['log2FC'] > 0).sum()} sobreexpresados, {(cons['log2FC'] < 0).sum()} subexpresados); "
                 f"correlación del log2FC entre conjuntos = {lfc_a.corr(lfc_b):.2f}.")
    return r


def genes_top(r: Resultados, n: int) -> list[str]:
    sig = r.deg[r.deg["regulacion"] != "no significativo"]
    base = sig if len(sig) >= 2 else r.deg
    return base.nsmallest(n, "p_valor").index.tolist()
