"""Etapa 8 - Interpretación funcional con g:Profiler (Gene Ontology y KEGG).

Requiere conexión a internet (servicio web de la Universidad de Tartu)."""
from __future__ import annotations

import pandas as pd


def enriquecer(genes: list[str], fuentes=("GO:BP", "KEGG"), universo: list[str] | None = None) -> pd.DataFrame:
    from gprofiler import GProfiler

    if not genes:
        return pd.DataFrame()
    gp = GProfiler(return_dataframe=True, user_agent="UNSAAC-bioinformatica-vitiligo")
    kwargs = dict(organism="hsapiens", query=list(genes), sources=list(fuentes),
                  user_threshold=0.05, significance_threshold_method="fdr", no_evidences=False)
    if universo:
        kwargs.update(background=list(universo), domain_scope="custom")
    res = gp.profile(**kwargs)
    if res.empty:
        return res
    columnas = ["source", "native", "name", "p_value", "term_size", "intersection_size", "intersections"]
    res = res[[c for c in columnas if c in res.columns]].copy()
    if "intersections" in res:
        res["intersections"] = res["intersections"].map(lambda g: ", ".join(g) if isinstance(g, list) else g)
    return res.sort_values("p_value")
