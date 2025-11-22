library(readxl)
library(tidyr)
library(dplyr)
library(randomForest)
library(caret)
library(ggplot2)
library(stringr)

data <- read_excel("C:\\Users\\leoni\\Downloads\\base-de-datos-violencia-intrafamiliar-ano-2024_v3.xlsx")

df_model <- data %>%
  select(
    HEC_RECUR_DENUN,    # Variable objetivo
    VIC_EDAD,
    AGR_EDAD,
    VIC_SEXO,
    AGR_SEXO,
    VIC_GRUPET,
    HEC_DEPTO,
    HEC_AREA,
    VIC_TRABAJA,
    AGR_TRABAJA,
    VIC_EST_CIV,
    AGR_EST_CIV,
    HEC_TIPAGRE,
    VIC_ESCOLARIDAD,
    AGR_ESCOLARIDAD,
    VIC_REL_AGR,
    TOTAL_HIJOS
  )

df_model <- df_model %>%
  mutate(across(-HEC_RECUR_DENUN, ~ na_if(., 99))) %>%
  mutate(across(-HEC_RECUR_DENUN, ~ na_if(., 9)))

# Filtrar solo casos donde HEC_RECUR_DENUN es 1 o 2
df_model <- df_model %>%
  filter(HEC_RECUR_DENUN %in% c(1, 2)) %>%
  drop_na()

cat("Registros después de limpieza:", nrow(df_model), "\n")


df_final <- df_model %>%
  mutate(
    # Variable objetivo binaria
    ES_RECURRENTE = as.factor(ifelse(HEC_RECUR_DENUN == 1, 
                                     "RECURRENTE", "PRIMERA_VEZ")),
    
    # GAP de edad
    GAP_EDAD = as.numeric(AGR_EDAD) - as.numeric(VIC_EDAD),
    
    # Extraer tipos de agresión del código HEC_TIPAGRE
    CODIGO_STR = str_pad(as.character(HEC_TIPAGRE), 4, pad = "0"),
    ES_FISICA = substr(CODIGO_STR, 1, 1) == "1",
    ES_PSICOLOGICA = substr(CODIGO_STR, 2, 2) == "1",
    ES_SEXUAL = substr(CODIGO_STR, 3, 3) == "1",
    ES_PATRIMONIAL = substr(CODIGO_STR, 4, 4) == "1",
    
    # Tipo de relación
    ES_PAREJA = ifelse(VIC_REL_AGR %in% c(1, 2, 3), 1, 0)
  ) %>%
  # Convertir a factores
  mutate(
    VIC_SEXO = as.factor(VIC_SEXO),
    AGR_SEXO = as.factor(AGR_SEXO),
    HEC_AREA = as.factor(HEC_AREA),
    VIC_TRABAJA = as.factor(VIC_TRABAJA),
    AGR_TRABAJA = as.factor(AGR_TRABAJA),
    HEC_DEPTO = as.factor(HEC_DEPTO),
    VIC_GRUPET = as.factor(VIC_GRUPET),
    VIC_EST_CIV = as.factor(VIC_EST_CIV),
    AGR_EST_CIV = as.factor(AGR_EST_CIV)
  ) %>%
  # Seleccionar variables finales
  select(
    ES_RECURRENTE,
    GAP_EDAD, VIC_EDAD, AGR_EDAD,
    VIC_SEXO, AGR_SEXO, HEC_AREA,
    VIC_TRABAJA, AGR_TRABAJA,
    HEC_DEPTO, VIC_GRUPET,
    VIC_EST_CIV, AGR_EST_CIV,
    ES_FISICA, ES_PSICOLOGICA, ES_SEXUAL, ES_PATRIMONIAL,
    VIC_ESCOLARIDAD, AGR_ESCOLARIDAD,
    ES_PAREJA, TOTAL_HIJOS
  )

# Mostrar distribución de la variable objetivo
cat("\nDistribución de la variable objetivo:\n")
print(table(df_final$ES_RECURRENTE))
print(prop.table(table(df_final$ES_RECURRENTE)))



# TEST
set.seed(555)
index <- createDataPartition(df_final$ES_RECURRENTE, p = 0.8, list = FALSE)
train_data <- df_final[index, ]
test_data <- df_final[-index, ]

cat("\nDatos de entrenamiento:", nrow(train_data), "\n")
cat("Datos de prueba:", nrow(test_data), "\n")


# ENTRENAMIENTO DEL MODELO RANDOM FOREST
cat("\n=== ENTRENANDO MODELO RANDOM FOREST ===\n")
rf_model <- randomForest(
  ES_RECURRENTE ~ .,
  data = train_data,
  ntree = 400,
  mtry = sqrt(ncol(train_data) - 1),
  importance = TRUE,
  maxnodes = 100,
  nodesize = 5
)

print(rf_model)

# EVALUACIÓN DEL MODELO

# Predicciones
predictions <- predict(rf_model, test_data)

# Matriz de confusión
cat("\n=== MATRIZ DE CONFUSIÓN ===\n")
cm <- confusionMatrix(predictions, test_data$ES_RECURRENTE)
print(cm)

# Accuracy
accuracy <- cm$overall['Accuracy']
cat("\nPrecisión (Accuracy):", round(accuracy, 4), 
    "(", round(accuracy * 100, 2), "%)\n")

# IMPORTANCIA DE VARIABLES

cat("\n=== IMPORTANCIA DE VARIABLES ===\n")

# Obtener importancia
importance_df <- as.data.frame(importance(rf_model))
importance_df$Variable <- rownames(importance_df)
importance_df <- importance_df %>%
  arrange(desc(MeanDecreaseGini)) %>%
  select(Variable, MeanDecreaseGini, MeanDecreaseAccuracy)

cat("\nTop 15 variables más importantes:\n")
print(head(importance_df, 15))

# Gráfico de importancia
varImpPlot(rf_model, main = "Importancia de Variables")



# ERROR VS NÚMERO DE ÁRBOLES

cat("\n=== CALCULANDO ERROR VS NÚMERO DE ÁRBOLES ===\n")

# Probar diferentes números de árboles
n_trees_list <- c(10, 25, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500)
train_errors <- c()
test_errors <- c()

for (n_trees in n_trees_list) {
  rf_temp <- randomForest(
    ES_RECURRENTE ~ .,
    data = train_data,
    ntree = n_trees,
    mtry = sqrt(ncol(train_data) - 1),
    maxnodes = 100,
    nodesize = 5
  )
  
  # Error de entrenamiento
  train_pred <- predict(rf_temp, train_data)
  train_error <- 1 - sum(train_pred == train_data$ES_RECURRENTE) / 
    nrow(train_data)
  train_errors <- c(train_errors, train_error)
  
  # Error de prueba
  test_pred <- predict(rf_temp, test_data)
  test_error <- 1 - sum(test_pred == test_data$ES_RECURRENTE) / 
    nrow(test_data)
  test_errors <- c(test_errors, test_error)
  
  cat(sprintf("Árboles: %3d | Error Train: %.4f | Error Test: %.4f\n",
              n_trees, train_error, test_error))
}



# GRÁFICO DE ÁRBOLES VS ERROR

# Crear dataframe para el gráfico
error_df <- data.frame(
  n_trees = rep(n_trees_list, 2),
  error = c(train_errors, test_errors),
  tipo = rep(c("Entrenamiento", "Prueba"), each = length(n_trees_list))
)

# Crear gráfico
ggplot(error_df, aes(x = n_trees, y = error, color = tipo, group = tipo)) +
  geom_line(size = 1.2) +
  geom_point(size = 3) +
  labs(
    title = "Random Forest: Error vs Número de Árboles",
    subtitle = "Predicción de Recurrencia de Denuncias",
    x = "Número de Árboles",
    y = "Tasa de Error",
    color = "Tipo de Error"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(size = 16, face = "bold", hjust = 0.5),
    plot.subtitle = element_text(size = 12, hjust = 0.5),
    axis.title = element_text(size = 12, face = "bold"),
    legend.position = "top"
  ) +
  scale_color_manual(values = c("Entrenamiento" = "#2E86AB", 
                                "Prueba" = "#A23B72"))

# Guardar gráfico
ggsave("grafico_arboles_vs_error.png", width = 10, height = 6, dpi = 300)

cat("\n=== ANÁLISIS COMPLETADO ===\n")
cat("Gráfico guardado como 'grafico_arboles_vs_error.png'\n")