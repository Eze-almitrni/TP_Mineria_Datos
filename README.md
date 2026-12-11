# 🌾 Scoring de crédito para pequeños productores del NOA

**AgroNoa Cía. Financiera** · Proyecto de Ciencia de Datos (Tecnicatura en Ciencias de Datos)

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TU_USUARIO/TU_REPO/blob/main/proyecto_scoring_agronoa.ipynb)

> Reemplazá `TU_USUARIO/TU_REPO` por tu usuario y el nombre de tu repositorio de GitHub.

## 🎯 Problema
Una fintech quiere prestarle a pequeños productores del NOA (Tucumán, Salta, Santiago del Estero) que no tienen historial bancario. **No existe una variable "pagó / no pagó"** (un *target sin target*).

## 💡 Solución
En lugar de predecir directamente el default, predecimos la **capacidad de repago**:

```
Cobertura de repago = (ingreso − costo propio − gasto familiar) ÷ cuota (capital + interés)
```

1. **Etapa 1 – Regresión:** predice `log(cobertura)` con superficie, NDVI, antigüedad, tenencia, cultivo e intensidad de insumos.
2. **Etapa 2 – Calibración:** una regresión logística convierte la cobertura prevista (y los atrasos con proveedores) en **PD** y luego en **score 1–1000**.
3. **Decisión:** el punto de corte sale de los costos de negocio: `PD < margen / (margen + pérdida) = 11,8 %`.

## 📌 Definiciones de negocio
| Pregunta | Respuesta |
|---|---|
| ¿A quién? | Productores del NOA con hasta 50 ha |
| ¿Cuánto? | 50 % del costo directo de la campaña (capital de trabajo, no tierra) |
| ¿Default? | Mora > 90 días o castigo |
| Costo del default | 60 % del monto prestado (LGD) |
| Costo del rechazo | 8 % del monto (margen perdido) |
| Moneda | USD, con conversión a pesos (`TC_ARS`, editable) |

## 📊 Resultados (año de prueba = el más seco)
| Métrica | Valor |
|---|---|
| AUC scorecard (financiados / rechazados) | ≈ 0,85 / 0,86 |
| AUC Gradient Boosting (control) | ≈ 0,81 |
| Default real vs. PD predicha en año seco | 19,4 % vs. 10,4 % (el modelo ordena bien pero subestima el nivel) |
| Resultado económico: aprobar a todos | USD −466 mil |
| Resultado económico: scorecard | USD +194 mil |

> ⚠️ Estos números corresponden a una corrida con **clima simulado** (sin internet). Al correr el notebook con internet se usa clima real de NASA POWER y los valores cambian levemente.

## ⚠️ Honestidad sobre los datos
| Dato | Origen |
|---|---|
| Clima (lluvia, temperatura) | **Real** – NASA POWER (si hay internet) |
| Rendimientos zonales | **Real, opcional** – `rendimientos_magyp.csv` (datosagro.magyp.gob.ar) |
| Productores, NDVI y flujo de caja | **Simulados** (el dato bancario no es público) |
| Precios, costos y rendimientos base | **Supuestos ilustrativos** (reemplazar con INTA / Márgenes Agropecuarios) |

Como los datos de productores son simulados, **el AUC está inflado**: el modelo "descubre" las reglas que escribimos nosotros. Con datos reales se espera un desempeño menor.

## 🗂️ Contenido del repositorio
| Archivo | Qué es |
|---|---|
| `proyecto_scoring_agronoa.ipynb` | Notebook principal, paso a paso, con gráficos |
| `scoring_agro_noa_v3.py` | Misma lógica como script ejecutable |
| `requirements.txt` | Librerías necesarias |
| `informe_proyecto` | Explicación del proyecto en lenguaje simple |

## ▶️ Cómo ejecutarlo
**En Google Colab (recomendado):** abrí el notebook con el botón de arriba y ejecutá `Entorno de ejecución → Ejecutar todas`.

**En tu computadora:**
```bash
pip install -r requirements.txt
python scoring_agro_noa_v3.py
```

## ⚖️ Limitaciones y ética
- Sesgo de selección: solo se observa el pago de quienes recibieron crédito.
- Riesgo sistémico: una sequía eleva el default de toda la zona a la vez.
- Equidad: Tucumán y Santiago del Estero quedan por debajo de la regla del 80 % de aprobación respecto de Salta. Hay que discutir si es riesgo real o discriminación por proxy (cultivo/clima).

## 🚀 Próximos pasos
Rendimientos reales (MAGyP), NDVI satelital (Sentinel-2/MODIS), precios de mercado, un piloto de microcrédito para obtener datos reales de pago y monitoreo del modelo.
