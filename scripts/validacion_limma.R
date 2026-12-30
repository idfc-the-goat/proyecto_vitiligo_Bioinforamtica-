# Validación con limma (R) de los resultados de la aplicación en Python.
# Requiere: install.packages("BiocManager"); BiocManager::install("limma")
# Uso (desde la carpeta del proyecto):  Rscript scripts/validacion_limma.R resultados/geo
args <- commandArgs(trailingOnly = TRUE)
carpeta <- if (length(args) > 0) args[1] else "resultados/geo"

suppressPackageStartupMessages(library(limma))
expr <- as.matrix(read.csv(file.path(carpeta, "matriz_integrada_combat.csv"), row.names = 1, check.names = FALSE))
anot <- read.csv(file.path(carpeta, "anotacion_pares.csv"), row.names = 1)
anot <- anot[colnames(expr), ]

paciente  <- factor(anot$paciente)
condicion <- factor(anot$condicion, levels = c("no_lesional", "lesional"))
diseno <- model.matrix(~ paciente + condicion)          # diseño pareado por paciente

ajuste <- eBayes(lmFit(expr, diseno))
tabla <- topTable(ajuste, coef = "condicionlesional", number = Inf, adjust.method = "BH")
write.csv(tabla, file.path(carpeta, "limma_R.csv"))

sig <- subset(tabla, adj.P.Val < 0.05 & abs(logFC) >= 1)
cat("limma (R):", sum(sig$logFC > 0), "sobreexpresados y", sum(sig$logFC < 0), "subexpresados\n")

# Comparación con la tabla de Python
py <- read.csv(file.path(carpeta, "deg_python.csv"), row.names = 1)
comunes <- intersect(rownames(py), rownames(tabla))
cat("Correlación log2FC Python vs R:", round(cor(py[comunes, "log2FC"], tabla[comunes, "logFC"]), 4), "\n")
cat("Correlación -log10(p) Python vs R:",
    round(cor(-log10(py[comunes, "p_valor"]), -log10(tabla[comunes, "P.Value"])), 4), "\n")
