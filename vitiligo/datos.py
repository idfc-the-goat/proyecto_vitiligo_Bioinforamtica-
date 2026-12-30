"""Etapa 1 - Obtención de datos desde GEO-NCBI y anotación de sondas.


Cada conjunto de datos se representa con la clase ``ConjuntoDatos``:
    expresion : DataFrame sondas x muestras (valores tal como vienen de GEO)
    sonda_gen : Series  sonda -> símbolo del gen
    muestras  : DataFrame con una fila por muestra (título, fuente, características)
"""
from __future__ import annotations


import os
import re
import urllib.request
from dataclasses import dataclass, field


import numpy as np
import pandas as pd


# Columnas donde las plataformas guardan el símbolo del gen
COLUMNAS_SIMBOLO = ["Gene Symbol", "Symbol", "ILMN_Gene", "GENE_SYMBOL", "gene_symbol",
                    "Gene symbol", "SYMBOL"]




@dataclass
class ConjuntoDatos:
    nombre: str
    plataforma: str
    expresion: pd.DataFrame
    sonda_gen: pd.Series
    muestras: pd.DataFrame
    notas: list = field(default_factory=list)




def _simbolo_limpio(valor) -> str | None:
    """'TYR /// TYRL' -> 'TYR'; vacíos y valores no válidos -> None."""
    if valor is None or (isinstance(valor, float) and np.isnan(valor)):
        return None
    texto = str(valor).strip()
    if not texto or texto in {"---", "nan", "NA"}:
        return None
    texto = re.split(r"\s*///\s*|\s*//\s*|;|,", texto)[0].strip()
    return texto or None




def anotar_sondas(tabla_plataforma: pd.DataFrame) -> pd.Series:
    """Devuelve la serie sonda -> símbolo a partir de la tabla de la plataforma (GPL)."""
    columna = next((c for c in COLUMNAS_SIMBOLO if c in tabla_plataforma.columns), None)
    if columna is None:
        raise ValueError("La plataforma no tiene una columna de símbolo de gen reconocida: "
                         f"{list(tabla_plataforma.columns)[:15]}")
    serie = tabla_plataforma.set_index("ID")[columna].map(_simbolo_limpio)
    serie.index = serie.index.astype(str)
    return serie.dropna()










def _url_https_geo(gse_id: str) -> str:
    """Construye la URL HTTPS oficial de NCBI GEO para <GSE_ID>_family.soft.gz."""
    gse_upper = gse_id.strip().upper()
    # Ej: GSE75819 -> grupo GSE75nnn
    grupo = f"{gse_upper[:-2]}nnn" if len(gse_upper) > 5 else gse_upper
    return (
        f"https://ftp.ncbi.nlm.nih.gov/geo/series/{grupo}/{gse_upper}/soft/"
        f"{gse_upper}_family.soft.gz"
    )




def _descargar_https(url: str, destino: str, timeout: int = 120) -> None:
    """Descarga un archivo por HTTPS escribiendo en un temporal y moviendo al final."""
    temporal = f"{destino}.part"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(temporal, "wb") as out:
            while True:
                bloque = resp.read(1024 * 256)
                if not bloque:
                    break
                out.write(bloque)
        if os.path.getsize(temporal) == 0:
            raise OSError("El archivo descargado está vacío (0 bytes).")
        os.replace(temporal, destino)
    except Exception:
        if os.path.exists(temporal):
            os.remove(temporal)
        raise




def descargar_geo(gse_id: str, carpeta: str = "datos/geo") -> ConjuntoDatos:
    """Descarga (o lee de la caché local) un GSE y lo convierte a ConjuntoDatos."""
    import GEOparse  # import diferido: solo se necesita con datos reales


    os.makedirs(carpeta, exist_ok=True)
    ruta_local = os.path.join(carpeta, f"{gse_id}_family.soft.gz")


    if not os.path.isfile(ruta_local) or os.path.getsize(ruta_local) == 0:
        url_https = _url_https_geo(gse_id)
        try:
            _descargar_https(url_https, ruta_local)
        except Exception:
            # Si falla HTTPS, limpia cualquier archivo parcial y deja que GEOparse intente
            if os.path.exists(ruta_local):
                os.remove(ruta_local)
            gse = GEOparse.get_GEO(geo=gse_id, destdir=carpeta, silent=True)
        else:
            gse = GEOparse.get_GEO(filepath=ruta_local, silent=True)
    else:
        gse = GEOparse.get_GEO(filepath=ruta_local, silent=True)


    expresion = gse.pivot_samples("VALUE")
    expresion.index = expresion.index.astype(str)
    expresion = expresion.apply(pd.to_numeric, errors="coerce")


    gpl_id, gpl = next(iter(gse.gpls.items()))
    sonda_gen = anotar_sondas(gpl.table)


    filas = []
    for gsm_id, gsm in gse.gsms.items():
        meta = gsm.metadata
        caracteristicas = meta.get("characteristics_ch1", [])
        fila = {
            "muestra": gsm_id,
            "titulo": " ".join(meta.get("title", [])),
            "fuente": " ".join(meta.get("source_name_ch1", [])),
            "caracteristicas": " | ".join(caracteristicas),
        }
        for c in caracteristicas:  # "patient: 3" -> columna "patient"
            if ":" in c:
                clave, valor = c.split(":", 1)
                fila[clave.strip().lower()] = valor.strip()
        filas.append(fila)
    muestras = pd.DataFrame(filas).set_index("muestra")
    muestras = muestras.loc[[m for m in expresion.columns if m in muestras.index]]


    return ConjuntoDatos(gse_id, gpl_id, expresion[muestras.index], sonda_gen, muestras)