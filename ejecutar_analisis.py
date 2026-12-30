"""Ejecuta todo el análisis sin interfaz y guarda figuras y tablas en resultados/.

Uso:
    python ejecutar_analisis.py            # datos reales desde GEO (requiere internet la 1.ª vez)
    python ejecutar_analisis.py --demo     # datos simulados (prueba sin internet)
    python ejecutar_analisis.py --sin-enriquecimiento --metodo pareada --lfc 1 --fdr 0.05
"""
from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd

from vitiligo import anotacion as an
from vitiligo import pipeline as pl
from vitiligo import visualizacion as vz
from vitiligo.datos import descargar_geo


def guardar(fig, ruta):
    fig.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  figura:", ruta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="usar datos simulados")
    ap.add_argument("--salida", default="resultados")
    ap.add_argument("--fdr", type=float, default=0.05)
    ap.add_argument("--lfc", type=float, default=1.0)
    ap.add_argument("--filtro", type=float, default=0.20)
    ap.add_argument("--metodo", choices=["moderada", "pareada"], default="moderada")
    ap.add_argument("--sin-enriquecimiento", action="store_true")
    a = ap.parse_args()

    sal = os.path.join(a.salida, "demo" if a.demo else "geo")
    os.makedirs(sal, exist_ok=True)

    if a.demo:
        from vitiligo.simulador import simular
        conjuntos = simular()
        anotaciones = {n: an.anotar(cd.muestras) for n, cd in conjuntos.items()}
        print("AVISO: datos simulados, los resultados no son biológicos.")
    else:
        conjuntos, anotaciones = {}, {}
        for gse in ("GSE65127", "GSE75819"):
            print(f"Descargando / leyendo {gse} ...")
            conjuntos[gse] = descargar_geo(gse)
            tabla, de_archivo = an.cargar_o_anotar(gse, conjuntos[gse].muestras)
            if not de_archivo:
                ruta = an.guardar(gse, tabla)
                print(f"  anotación automática guardada en {ruta}: REVÍSELA antes de confiar en los resultados")
            anotaciones[gse] = tabla

    p = pl.Parametros(fraccion_filtro=a.filtro, fdr=a.fdr, lfc=a.lfc, metodo=a.metodo)
    r = pl.ejecutar(conjuntos, anotaciones, p)
    print("\n".join(r.log))

    # Figuras de control de calidad (por conjunto)
    for n, rc in r.conjuntos.items():
        cond = rc.anotacion["condicion"]
        guardar(vz.diagrama_cajas(rc.log2, cond, f"{n}: log2 antes de normalizar"), f"{sal}/01_cajas_{n}_antes.png")
        guardar(vz.diagrama_cajas(rc.normalizado, cond, f"{n}: después de normalizar por cuantiles"),
                f"{sal}/02_cajas_{n}_despues.png")
        rc.calidad.to_csv(f"{sal}/calidad_{n}.csv")
    guardar(vz.grafico_pca(r.unida_filtrada, r.condicion, r.lote, "PCA antes de ComBat"), f"{sal}/03_pca_antes_combat.png")
    guardar(vz.grafico_pca(r.corregida, r.condicion, r.lote, "PCA después de ComBat"), f"{sal}/04_pca_despues_combat.png")
    guardar(vz.volcano(r.deg, p.fdr, p.lfc, titulo="Volcano plot: lesional vs. no lesional (25 pares)"),
            f"{sal}/05_volcano.png")
    guardar(vz.heatmap(r.corregida, pl.genes_top(r, p.n_heatmap), r.condicion, r.lote,
                       f"Top {p.n_heatmap} genes diferencialmente expresados"), f"{sal}/06_heatmap.png")
    conj = {n: set(rc.deg.index[rc.deg["regulacion"] != "no significativo"]) for n, rc in r.conjuntos.items()}
    conj["Integrado"] = set(r.deg.index[r.deg["regulacion"] != "no significativo"])
    guardar(vz.venn_conjuntos(conj), f"{sal}/07_venn.png")
    guardar(vz.concordancia(r.deg, list(r.conjuntos)), f"{sal}/09_concordancia.png")

    with pd.ExcelWriter(f"{sal}/resultados_DEG.xlsx") as xl:
        r.deg.to_excel(xl, sheet_name="integrado")
        r.deg[r.deg["consistente"]].sort_values("p_valor").to_excel(xl, sheet_name="consistentes")
        for n, rc in r.conjuntos.items():
            rc.deg.to_excel(xl, sheet_name=n)
    r.corregida.to_csv(f"{sal}/matriz_integrada_combat.csv")
    r.deg.to_csv(f"{sal}/deg_python.csv")
    r.anotacion.to_csv(f"{sal}/anotacion_pares.csv")
    with open(f"{sal}/resumen.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(r.log) + "\n")

    if not a.sin_enriquecimiento:
        from vitiligo.enriquecimiento import enriquecer
        for reg in ("sobreexpresado", "subexpresado"):
            genes = r.deg.index[r.deg["regulacion"] == reg].tolist()
            try:
                res = enriquecer(genes, universo=r.corregida.index.tolist())
            except Exception as e:  # sin internet o servicio caído
                print(f"  enriquecimiento {reg}: no disponible ({e.__class__.__name__})")
                continue
            res.to_csv(f"{sal}/enriquecimiento_{reg}.csv", index=False)
            if len(res):
                guardar(vz.barras_enriquecimiento(res, f"GO/KEGG: genes {reg}s"), f"{sal}/08_enriq_{reg}.png")
    print("Listo. Resultados en", sal)


if __name__ == "__main__":
    main()
