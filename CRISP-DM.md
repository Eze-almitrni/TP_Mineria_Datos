# El proyecto según CRISP-DM

**Tema:** recomendación de cultivos a partir de suelo y clima, complementada con el rendimiento real.

CRISP-DM organiza un proyecto de minería de datos en seis etapas. No son una secuencia rígida: en este trabajo los hallazgos de la limpieza y del modelado obligaron varias veces a volver a etapas anteriores. A continuación se describe cómo se aplicó cada una.

## 1. Comprensión del problema

Un productor que elige qué sembrar suele basarse en su experiencia y no en las mediciones de su parcela. Si el cultivo no es el adecuado, rinde menos, necesita más insumos o se pierde la cosecha. El objetivo es **recomendar el cultivo más adecuado** a partir de 7 mediciones de suelo y clima, lo que es un problema de **clasificación supervisada multiclase** con 22 cultivos.

La decisión que se apoya es qué sembrar en la próxima campaña. Las audiencias son el productor, que necesita una recomendación simple; el asesor técnico, que necesita entender por qué; y la cátedra, que evalúa el rigor. El modelo es una herramienta **de apoyo**: no incorpora precios ni costos. Como referencia mínima se usa un clasificador trivial, que acierta el 4,5 %.

## 2. Comprensión de los datos

Se usaron dos fuentes complementarias:

- **Dataset A** (Kaggle): 2.200 parcelas con 7 variables y 22 cultivos. No tiene nulos ni duplicados y trae 100 casos por cultivo. El EDA mostró que las clases se separan bien incluso proyectadas en 2 dimensiones con PCA, y que los valores extremos de potasio y lluvia corresponden a cultivos reales (uva, manzana, arroz). Por eso **no se eliminaron**.
- **Dataset B** (Ministerio de Agricultura de India): 246.091 registros de área y producción por distrito entre 1997 y 2015. Se incorporó porque trae los problemas de calidad propios de un dato real: espacios en el 100 % de las filas de `Season`, typos y sinónimos de cultivos, 880 filas de totales mezcladas con el detalle, 3.730 producciones faltantes y cultivos medidos en unidades en lugar de toneladas.

## 3. Preparación de los datos

**Dataset A:** se definió `label` como variable objetivo y se hizo una partición 80/20 **estratificada** con semilla fija (1.760 parcelas de train y 440 de test). No se aplicó PCA al modelado, porque con 7 variables poco correlacionadas se perdería interpretabilidad sin ganar nada.

**Dataset B:**

- Se normalizó el texto y se unificaron las categorías con un diccionario de dominio (124 → 114 cultivos).
- Se eliminaron los totales.
- Las producciones en cero se marcaron, pero no se borraron.
- Se calculó el rendimiento (`Yield = Production / Area`).
- Se marcaron las unidades incompatibles.
- Se diagnosticó que los faltantes son **MAR**: dependen del estado (χ², p ≈ 0) y del tamaño de la parcela.
- Para imputar se eligió el método con un **experimento de enmascaramiento** sobre 4.760 valores conocidos. Ganó "área × rendimiento típico del cultivo en ese estado", con un error mediano del 20 %, contra el 99 % de la mediana global.
- Cada valor imputado quedó marcado con una bandera.

El resultado son 245.169 filas limpias con trazabilidad completa y un cruce con los 22 cultivos del dataset A.

## 4. Modelado

- **Clasificación:** se compararon seis algoritmos (Naïve Bayes, Random Forest, SVM, árbol de decisión, KNN y regresión logística) con validación cruzada de 5 particiones sobre train. Los modelos que lo necesitan tienen el escalado ajustado dentro de un `Pipeline`, para evitar *data leakage*.
- **Regresión del rendimiento:** se usó Gradient Boosting sobre 231.251 registros confiables del dataset B, con **partición temporal**: entrenamiento en 1997–2010 y prueba en 2011–2015.
- **No supervisado:** se aplicaron PCA, K-Means, jerárquico (Ward) y mezcla gaussiana sobre las parcelas sin etiqueta, y K-Means sobre la canasta de cultivos de cada estado de India.

## 5. Evaluación

| Prueba | Resultado en test |
|---|---|
| Random Forest (elegido) | 99,5 % de acierto · F1 macro 0,995 · Top-3 100 % |
| Naïve Bayes / SVM / Árbol / KNN / Reg. logística | 99,5 % / 99,1 % / 98,2 % / 98,0 % / 97,3 % |
| Referencia: clase más frecuente | 4,5 % |
| Regresión del rendimiento | R² global 0,90 · solo con el cultivo, 0,69 · dentro de cada cultivo, 0,33–0,63 |
| Agrupamiento (ARI) | K-Means 0,68 · jerárquico 0,70 · mezcla gaussiana 0,94 |

Lluvia, humedad y potasio son las variables que más pesan, pero ninguna decide sola. El 99 % de acierto se explica en buena parte porque el dataset A es muy limpio y está muy separado, como confirma que la mezcla gaussiana recupere los cultivos sin etiquetas: **no se repetiría en el campo**. El R² global de la regresión también engaña, porque viene sobre todo de saber qué cultivo es.

## 6. Presentación y posible aplicación

La entrega incluye los tres notebooks ejecutados, esta documentación, la memoria y un *data storytelling* en dos formatos: la página interactiva "La parcela de Don Ramón" y las diapositivas "Del suelo a la decisión". La propuesta de uso es una recomendación **Top-3** ordenada por rendimiento real, para que el productor reciba opciones y no una única sentencia.

No se implementó en un caso real. Antes de hacerlo habría que conseguir datos locales (por ejemplo, INTA en San Luis), incorporar precios y costos, y validar con nuevas campañas.
