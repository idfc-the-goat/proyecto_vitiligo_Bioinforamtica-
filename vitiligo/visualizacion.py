"""Etapa 7 - Gráficos: diagramas de caja, PCA, volcano plot, heatmap, Venn y enriquecimiento."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA

from .preprocesamiento import zscore_filas

COLORES_COND = {"lesional": "#C0392B", "no_lesional": "#2E86C1", "perilesional": "#E67E22",
                "control": "#27AE60", "sin_asignar": "#7F8C8D"}
COLORES_REG = {"sobreexpresado": "#C0392B", "subexpresado": "#2E86C1", "no significativo": "#BDBDBD"}
MARCADORES_LOTE = ["o", "^", "s", "D"]


def _estilo():
    sns.set_theme(style="whitegrid", context="notebook", font_scale=0.95)


def diagrama_cajas(expresion: pd.DataFrame, condicion: pd.Series, titulo: str):
    _estilo()
    orden = condicion.loc[expresion.columns].sort_values().index
    fig, ax = plt.subplots(figsize=(max(8, 0.22 * len(orden) + 2), 4.2))
    datos = [expresion[c].values for c in orden]
    caja = ax.boxplot(datos, patch_artist=True, showfliers=False, widths=0.7)
    for parche, m in zip(caja["boxes"], orden):
        parche.set_facecolor(COLORES_COND.get(condicion[m], "#999"))
        parche.set_alpha(0.75)
    ax.set_xticks(range(1, len(orden) + 1))
    ax.set_xticklabels(orden, rotation=90, fontsize=6)
    ax.set_ylabel("Expresión (log2)")
    ax.set_title(titulo)
    for cond, color in COLORES_COND.items():
        if cond in set(condicion.loc[orden]):
            ax.plot([], [], "s", color=color, label=cond.replace("_", " "))
    ax.legend(loc="upper right", fontsize=7, frameon=True)
    fig.tight_layout()
    return fig


def grafico_pca(expresion: pd.DataFrame, condicion: pd.Series, lote: pd.Series | None, titulo: str):
    _estilo()
    X = expresion.T.values
    X = X - X.mean(axis=0)
    pca = PCA(n_components=2).fit(X)
    pcs = pca.transform(X)
    var = pca.explained_variance_ratio_ * 100
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    lotes = list(dict.fromkeys(lote.loc[expresion.columns])) if lote is not None else [None]
    for i, l in enumerate(lotes):
        for cond in dict.fromkeys(condicion.loc[expresion.columns]):
            mask = (condicion.loc[expresion.columns] == cond).to_numpy(copy=True)
            if l is not None:
                mask &= (lote.loc[expresion.columns] == l).values
            if mask.any():
                etiqueta = cond.replace("_", " ") + (f" · {l}" if l is not None else "")
                ax.scatter(pcs[mask, 0], pcs[mask, 1], c=COLORES_COND.get(cond, "#999"),
                           marker=MARCADORES_LOTE[i % 4], s=42, edgecolor="white", linewidth=0.6,
                           label=etiqueta, alpha=0.9)
    ax.set_xlabel(f"PC1 ({var[0]:.1f} %)")
    ax.set_ylabel(f"PC2 ({var[1]:.1f} %)")
    ax.set_title(titulo)
    ax.legend(fontsize=7, loc="best", frameon=True)
    fig.tight_layout()
    return fig


def volcano(tabla: pd.DataFrame, fdr: float, lfc: float, n_etiquetas: int = 15, titulo: str = "Volcano plot"):
    _estilo()
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    y = -np.log10(tabla["p_valor"].clip(lower=1e-300))
    for reg, color in COLORES_REG.items():
        m = tabla["regulacion"] == reg
        ax.scatter(tabla.loc[m, "log2FC"], y[m], s=9 if reg == "no significativo" else 16,
                   c=color, alpha=0.6 if reg == "no significativo" else 0.85, linewidth=0,
                   label=f"{reg} ({m.sum()})")
    ax.axvline(lfc, ls="--", c="#555", lw=0.8)
    ax.axvline(-lfc, ls="--", c="#555", lw=0.8)
    sig = tabla[tabla["FDR"] < fdr]
    if len(sig):
        ax.axhline(-np.log10(sig["p_valor"].max()), ls="--", c="#555", lw=0.8)
    top = tabla[tabla["regulacion"] != "no significativo"].nsmallest(n_etiquetas, "p_valor")
    for gen, fila in top.iterrows():
        ax.annotate(gen, (fila["log2FC"], -np.log10(max(fila["p_valor"], 1e-300))),
                    fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("log2FC (lesional vs. no lesional)")
    ax.set_ylabel("-log10(p)")
    ax.set_title(titulo)
    ax.legend(fontsize=8, loc="upper center", frameon=True)
    fig.tight_layout()
    return fig


def heatmap(expresion: pd.DataFrame, genes: list[str], condicion: pd.Series, lote: pd.Series | None,
            titulo: str = "Heatmap"):
    _estilo()
    z = zscore_filas(expresion.loc[genes]).clip(-3, 3)
    colores_col = pd.DataFrame({"condición": condicion.loc[z.columns].map(COLORES_COND)})
    if lote is not None:
        paleta = dict(zip(dict.fromkeys(lote), ["#8E44AD", "#F1C40F", "#16A085", "#34495E"]))
        colores_col["lote"] = lote.loc[z.columns].map(paleta)
    g = sns.clustermap(z, cmap="RdBu_r", center=0, col_colors=colores_col, method="average",
                       metric="correlation", figsize=(10, max(6, 0.16 * len(genes) + 2.5)),
                       xticklabels=False, yticklabels=len(genes) <= 80, cbar_kws={"label": "Z-score"},
                       dendrogram_ratio=(0.12, 0.1))
    g.ax_heatmap.set_ylabel("")
    g.ax_heatmap.set_xlabel("")
    g.ax_heatmap.tick_params(axis="y", labelsize=6)
    g.fig.suptitle(titulo, y=1.01)
    return g.fig


def venn_conjuntos(conjuntos: dict[str, set]):
    from matplotlib_venn import venn2, venn3

    _estilo()
    fig, ax = plt.subplots(figsize=(5, 4))
    nombres = list(conjuntos)
    if len(nombres) == 2:
        venn2([conjuntos[n] for n in nombres], set_labels=nombres, ax=ax)
    else:
        venn3([conjuntos[n] for n in nombres[:3]], set_labels=nombres[:3], ax=ax)
    ax.set_title("DEG por conjunto de datos")
    fig.tight_layout()
    return fig


def barras_enriquecimiento(tabla: pd.DataFrame, titulo: str, n: int = 15):
    _estilo()
    top = tabla.nsmallest(n, "p_value").iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, max(3, 0.32 * len(top) + 1)))
    colores = top["source"].map({"GO:BP": "#2E86C1", "KEGG": "#C0392B"}).fillna("#7F8C8D")
    ax.barh(top["name"].str.slice(0, 60), -np.log10(top["p_value"]), color=colores)
    ax.set_xlabel("-log10(p ajustado)")
    ax.set_title(titulo)
    fig.tight_layout()
    return fig


def concordancia(deg: pd.DataFrame, nombres: list[str], n_etiquetas: int = 10):
    """log2FC de un conjunto vs. el otro; resalta los DEG consistentes."""
    _estilo()
    a, b = f"log2FC_{nombres[0]}", f"log2FC_{nombres[1]}"
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    fondo = deg[deg["regulacion"] == "no significativo"]
    ax.scatter(fondo[a], fondo[b], s=6, c="#C8C8C8", alpha=0.5, linewidth=0, label="no significativo")
    solo = deg[(deg["regulacion"] != "no significativo") & ~deg["consistente"]]
    ax.scatter(solo[a], solo[b], s=16, c="#E59866", linewidth=0, alpha=0.9,
               label=f"DEG no consistente ({len(solo)})")
    cons = deg[deg["consistente"]]
    for signo, color, nombre in ((1, "#C0392B", "sobreexpresado"), (-1, "#2E86C1", "subexpresado")):
        sub = cons[np.sign(cons["log2FC"]) == signo]
        ax.scatter(sub[a], sub[b], s=22, c=color, edgecolor="white", linewidth=0.4,
                   label=f"consistente {nombre} ({len(sub)})")
    # etiquetas: los genes con mayor cambio en AMBOS conjuntos (el menor de los dos |log2FC|)
    minimo = cons[[a, b]].abs().min(axis=1).sort_values(ascending=False)
    for gen in minimo.head(n_etiquetas).index:
        ax.annotate(gen, (cons.loc[gen, a], cons.loc[gen, b]), fontsize=7, xytext=(4, 2), textcoords="offset points")
    lim = np.nanmax(np.abs(deg[[a, b]].values)) * 1.05
    ax.plot([-lim, lim], [-lim, lim], ls="--", c="#777", lw=0.8)
    ax.axhline(0, c="#999", lw=0.6)
    ax.axvline(0, c="#999", lw=0.6)
    r = deg[a].corr(deg[b])
    ax.set_xlabel(f"log2FC en {nombres[0]}")
    ax.set_ylabel(f"log2FC en {nombres[1]}")
    ax.set_title(f"Concordancia entre conjuntos (r = {r:.2f})")
    ax.legend(fontsize=7, loc="upper left", frameon=True)
    fig.tight_layout()
    return fig
