# Genes diferencialmente expresados en vitiligo (GSE65127 + GSE75819)

Proyecto semestral de Bioinformática 2026-II (UNSAAC). La aplicación integra dos conjuntos públicos de
microarrays de piel con vitiligo (25 pacientes con biopsia lesional y no lesional) e identifica los genes
diferencialmente expresados.

## Instalación

```bash
python -m venv venv
venv\Scripts\activate          # Windows  (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
```

## Uso

```bash
streamlit run app.py                     # interfaz gráfica (se abre en el navegador)
python ejecutar_analisis.py              # análisis completo con datos reales -> resultados/geo/
python ejecutar_analisis.py --demo       # prueba sin internet con datos SIMULADOS -> resultados/demo/
```

La primera ejecución descarga los archivos de GEO (unos cientos de MB) en `datos/geo/`; luego se leen
de esa carpeta.

### Importante: revisar la anotación de muestras

La condición (lesional / no lesional) y el paciente de cada muestra se asignan automáticamente a partir
del texto de GEO, que no tiene un formato fijo. **Antes de interpretar resultados:**

1. Ejecute una vez `python ejecutar_analisis.py` (o la etapa 2 de la interfaz).
2. Abra `config/anotacion_GSE65127.csv` y `config/anotacion_GSE75819.csv` y verifique las columnas
   `condicion` (`lesional`, `no_lesional`, `perilesional`, `control`) y `paciente`.
3. Corrija lo necesario y vuelva a ejecutar. El archivo corregido tiene prioridad sobre las reglas.

Deben quedar 10 pares en GSE65127 y 15 en GSE75819.

## Validación con limma (opcional, R)

```bash
Rscript scripts/validacion_limma.R resultados/geo
```

Compara el log2FC y los p-valores de Python con los de limma.

## Estructura

| Archivo | Contenido |
|---|---|
| `vitiligo/datos.py` | Descarga con GEOparse y anotación de sondas |
| `vitiligo/anotacion.py` | Condición y paciente de cada muestra; pares completos |
| `vitiligo/preprocesamiento.py` | log2, control de calidad, cuantiles, sondas a genes, filtro |
| `vitiligo/integracion.py` | Unión de plataformas y ComBat |
| `vitiligo/estadistica.py` | t pareada, t moderada (limma), Benjamini-Hochberg |
| `vitiligo/visualizacion.py` | Cajas, PCA, volcano, heatmap, Venn |
| `vitiligo/enriquecimiento.py` | GO/KEGG con g:Profiler |
| `vitiligo/pipeline.py` | Orquestador |
| `vitiligo/simulador.py` | Datos simulados para pruebas |
| `app.py` | Interfaz Streamlit |
| `ejecutar_analisis.py` | Análisis sin interfaz |
