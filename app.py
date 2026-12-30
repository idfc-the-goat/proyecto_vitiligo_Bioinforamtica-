"""Aplicación: Genes diferencialmente expresados en vitiligo (GSE65127 + GSE75819).

Ejecutar con:   streamlit run app.py
"""
from __future__ import annotations

import io

import pandas as pd
import streamlit as st

from vitiligo import DATASETS
from vitiligo import anotacion as an
from vitiligo import pipeline as pl
from vitiligo import visualizacion as vz

st.set_page_config(page_title="DEG en vitiligo", page_icon="🧬", layout="wide")

ETAPAS = ["1. Datos", "2. Anotación de muestras", "3. Control de calidad y normalización",
          "4. Integración (ComBat)", "5. Expresión diferencial", "6. Visualización",
          "7. Enriquecimiento GO/KEGG", "8. Exportar"]

ss = st.session_state
ss.setdefault("conjuntos", None)
ss.setdefault("anotaciones", {})
ss.setdefault("resultados", None)
ss.setdefault("demo", False)


@st.cache_resource(show_spinner=False)
def cargar_geo(gse: str):
    from vitiligo.datos import descargar_geo
    return descargar_geo(gse)


@st.cache_resource(show_spinner=False)
def cargar_demo():
    from vitiligo.simulador import simular
    return simular()


def requiere(clave: str, mensaje: str) -> bool:
    if not ss.get(clave):
        st.info(mensaje)
        return False
    return True


# ---------------- barra lateral ----------------
st.sidebar.title("🧬 DEG en vitiligo")
st.sidebar.caption("Bioinformática 2026-II · UNSAAC")
etapa = st.sidebar.radio("Etapa del análisis", ETAPAS)
st.sidebar.divider()
st.sidebar.subheader("Parámetros")
fdr = st.sidebar.number_input("FDR máximo", 0.001, 0.25, 0.05, 0.005, format="%.3f")
lfc = st.sidebar.number_input("|log2FC| mínimo", 0.0, 4.0, 1.0, 0.1)
filtro = st.sidebar.slider("Descartar genes poco expresados (%)", 0, 50, 20, 5) / 100
metodo = st.sidebar.selectbox("Prueba estadística", ["moderada", "pareada"],
                              format_func=lambda m: "t moderada (estilo limma)" if m == "moderada" else "t pareada (Student)")
n_heat = st.sidebar.slider("Genes en el heatmap", 10, 100, 50, 5)
params = pl.Parametros(fraccion_filtro=filtro, fdr=fdr, lfc=lfc, metodo=metodo, n_heatmap=n_heat)
if ss.demo:
    st.sidebar.warning("Modo demostración: datos SIMULADOS.")

st.title(etapa)

# ---------------- 1. Datos ----------------
if etapa == ETAPAS[0]:
    st.write("Se integran dos conjuntos públicos de GEO-NCBI con biopsias **pareadas** "
             "(piel lesional y no lesional del mismo paciente).")
    st.table(pd.DataFrame(DATASETS).T)
    c1, c2 = st.columns(2)
    if c1.button("Descargar desde GEO-NCBI", type="primary"):
        conjuntos = {}
        for gse in DATASETS:
            with st.spinner(f"Descargando {gse} (la primera vez puede tardar varios minutos)..."):
                conjuntos[gse] = cargar_geo(gse)
        ss.conjuntos, ss.demo, ss.resultados, ss.anotaciones = conjuntos, False, None, {}
    if c2.button("Usar datos simulados (demostración sin internet)"):
        ss.conjuntos, ss.demo, ss.resultados, ss.anotaciones = cargar_demo(), True, None, {}
    if ss.conjuntos:
        for n, cd in ss.conjuntos.items():
            st.subheader(f"{n} · {cd.plataforma}")
            st.write(f"{cd.expresion.shape[0]:,} sondas × {cd.expresion.shape[1]} muestras; "
                     f"{cd.sonda_gen.nunique():,} genes anotados.")
            st.dataframe(cd.expresion.iloc[:8, :8])
            for nota in cd.notas:
                st.warning(nota)

# ---------------- 2. Anotación ----------------
elif etapa == ETAPAS[1]:
    if requiere("conjuntos", "Primero cargue los datos en la etapa 1."):
        st.write("La condición y el paciente se asignan automáticamente a partir del texto de GEO. "
                 "**Revise y corrija** la tabla; solo se analizan pacientes con muestra lesional y no lesional.")
        for n, cd in ss.conjuntos.items():
            st.subheader(n)
            if n not in ss.anotaciones:
                tabla, de_archivo = (an.anotar(cd.muestras), False) if ss.demo else an.cargar_o_anotar(n, cd.muestras)
                ss.anotaciones[n] = tabla
                if de_archivo:
                    st.caption(f"Cargada desde {an.ruta_anotacion(n)}")
            editada = st.data_editor(
                ss.anotaciones[n], key=f"ed_{n}", use_container_width=True,
                column_config={"condicion": st.column_config.SelectboxColumn(
                    options=["lesional", "no_lesional", "perilesional", "control", "sin_asignar"])})
            ss.anotaciones[n] = editada
            pares = an.pares_completos(editada)
            st.write(f"Pacientes con par completo: **{pares['paciente'].nunique()}** · "
                     f"conteo: {editada['condicion'].value_counts().to_dict()}")
            if not ss.demo and st.button(f"Guardar anotación de {n}", key=f"g_{n}"):
                st.success(f"Guardada en {an.guardar(n, editada)}")
            with st.expander("Texto original de GEO"):
                st.dataframe(cd.muestras)

# ---------------- 3-5: ejecutar pipeline ----------------
elif etapa in ETAPAS[2:5]:
    if requiere("conjuntos", "Primero cargue los datos en la etapa 1.") and \
            requiere("anotaciones", "Revise la anotación de muestras en la etapa 2."):
        if st.button("Ejecutar / actualizar análisis", type="primary") or ss.resultados is None:
            with st.spinner("Procesando..."):
                ss.resultados = pl.ejecutar(ss.conjuntos, ss.anotaciones, params)
        r = ss.resultados
        for linea in r.log:
            st.write("• " + linea)

        if etapa == ETAPAS[2]:
            for n, rc in r.conjuntos.items():
                st.subheader(n)
                cond = rc.anotacion["condicion"]
                c1, c2 = st.columns(2)
                c1.pyplot(vz.diagrama_cajas(rc.log2, cond, "log2, antes de normalizar"))
                c2.pyplot(vz.diagrama_cajas(rc.normalizado, cond, "después de normalizar por cuantiles"))
                st.pyplot(vz.grafico_pca(rc.genes, cond, None, f"PCA de {n}"), use_container_width=False)
                st.dataframe(rc.calidad.style.format(precision=3))
                if rc.calidad["posible_atipica"].any():
                    st.warning("Muestras marcadas como posibles atípicas: "
                               + ", ".join(rc.calidad.index[rc.calidad["posible_atipica"]]))

        elif etapa == ETAPAS[3]:
            c1, c2 = st.columns(2)
            c1.pyplot(vz.grafico_pca(r.unida_filtrada, r.condicion, r.lote, "PCA antes de ComBat"))
            c2.pyplot(vz.grafico_pca(r.corregida, r.condicion, r.lote, "PCA después de ComBat"))
            st.caption("Antes de ComBat las muestras se separan por plataforma (lote); después deben "
                       "separarse por condición.")

        else:
            deg = r.deg
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Sobreexpresados", int((deg["regulacion"] == "sobreexpresado").sum()))
            c2.metric("Subexpresados", int((deg["regulacion"] == "subexpresado").sum()))
            c3.metric("Consistentes en ambos conjuntos", int(deg["consistente"].sum()))
            c4.metric("Genes evaluados", len(deg))
            filtro_vista = st.radio("Mostrar", ["Significativos", "Solo consistentes", "Todos"], horizontal=True)
            vista = {"Significativos": deg[deg["regulacion"] != "no significativo"],
                     "Solo consistentes": deg[deg["consistente"]], "Todos": deg}[filtro_vista]
            st.dataframe(vista.style.format({"log2FC": "{:.3f}", "p_valor": "{:.2e}", "FDR": "{:.2e}",
                                             "p_pareada": "{:.2e}", "p_moderada": "{:.2e}",
                                             "FDR_pareada": "{:.2e}", "FDR_moderada": "{:.2e}",
                                             "t_pareada": "{:.2f}", "t_moderada": "{:.2f}", "sd_dif": "{:.3f}"}),
                         use_container_width=True)
            gen = st.selectbox("Ver un gen", deg.index[:500])
            if gen:
                dif = r.diferencias.loc[gen]
                st.bar_chart(dif.rename("lesional − no lesional (log2)"))

# ---------------- 6. Visualización ----------------
elif etapa == ETAPAS[5]:
    if requiere("resultados", "Ejecute el análisis (etapas 3 a 5) primero."):
        r = ss.resultados
        c1, c2 = st.columns([1, 1])
        c1.pyplot(vz.volcano(r.deg, fdr, lfc, titulo="Volcano plot: lesional vs. no lesional"))
        conj = {n: set(rc.deg.index[rc.deg["regulacion"] != "no significativo"]) for n, rc in r.conjuntos.items()}
        conj["Integrado"] = set(r.deg.index[r.deg["regulacion"] != "no significativo"])
        c2.pyplot(vz.venn_conjuntos(conj))
        st.pyplot(vz.concordancia(r.deg, list(r.conjuntos)), use_container_width=False)
        st.pyplot(vz.heatmap(r.corregida, pl.genes_top(r, n_heat), r.condicion, r.lote,
                             f"Top {n_heat} genes diferencialmente expresados"))

# ---------------- 7. Enriquecimiento ----------------
elif etapa == ETAPAS[6]:
    if requiere("resultados", "Ejecute el análisis (etapas 3 a 5) primero."):
        r = ss.resultados
        st.write("Consulta el servicio web g:Profiler (requiere internet). Universo: genes evaluados.")
        if st.button("Ejecutar enriquecimiento", type="primary"):
            from vitiligo.enriquecimiento import enriquecer
            for reg in ("sobreexpresado", "subexpresado"):
                genes = r.deg.index[r.deg["regulacion"] == reg].tolist()
                st.subheader(f"Genes {reg}s ({len(genes)})")
                try:
                    res = enriquecer(genes, universo=r.corregida.index.tolist())
                except Exception as e:
                    st.error(f"No se pudo consultar g:Profiler: {e}")
                    continue
                ss[f"enr_{reg}"] = res
                if res.empty:
                    st.write("Sin términos significativos.")
                else:
                    st.pyplot(vz.barras_enriquecimiento(res, f"GO/KEGG · {reg}s"))
                    st.dataframe(res, use_container_width=True)

# ---------------- 8. Exportar ----------------
elif etapa == ETAPAS[7]:
    if requiere("resultados", "Ejecute el análisis primero."):
        r = ss.resultados
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xl:
            r.deg.to_excel(xl, sheet_name="integrado")
            r.deg[r.deg["consistente"]].sort_values("p_valor").to_excel(xl, sheet_name="consistentes")
            for n, rc in r.conjuntos.items():
                rc.deg.to_excel(xl, sheet_name=n)
            r.anotacion.to_excel(xl, sheet_name="muestras")
            for reg in ("sobreexpresado", "subexpresado"):
                if f"enr_{reg}" in ss and not ss[f"enr_{reg}"].empty:
                    ss[f"enr_{reg}"].to_excel(xl, sheet_name=f"GO_KEGG_{reg[:5]}", index=False)
        st.download_button("Descargar resultados (Excel)", buf.getvalue(), "resultados_DEG_vitiligo.xlsx")
        st.download_button("Descargar matriz integrada (CSV)", r.corregida.to_csv().encode(),
                           "matriz_integrada_combat.csv")
        st.download_button("Descargar anotación de pares (CSV)", r.anotacion.to_csv().encode(), "anotacion_pares.csv")
        st.caption("La matriz y la anotación sirven para validar con limma en R: scripts/validacion_limma.R")
#cd E:\BIOINFORMATICA\proyecto_vitiligo
#python -m venv venv
#venv\Scripts\activate
#pip install -r requirements.txt
#---------------
#venv\Scripts\python.exe -m ensurepip --upgrade
#venv\Scripts\python.exe -m pip install --upgrade pip
#venv\Scripts\python.exe -m pip install -r requirements.txt
#venv\Scripts\python.exe -m streamlit run app.py