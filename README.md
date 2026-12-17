.# Credit Scoring Minorista — Contexto Argentino (Nivel Junior)

Modelo de probabilidad de default (`PD`) a 12 meses y política de originación para **préstamos personales minoristas en pesos constantes**, adaptado a variables reales del mercado financiero argentino (**Situación BCRA, RCI, tipo de empleo, cuenta sueldo, uso de tarjetas y cheques rechazados**).

> **Aviso de transparencia sobre datos:** Al no existir microdatos públicos de préstamos minoristas en Argentina, se construyó un dataset **100% sintético** y reproducible (`20.000` solicitudes únicas + `50` duplicados intencionales para práctica de limpieza) con correlaciones financieras coherentes, valores faltantes típicos y *policy knock-out*.

## Resumen de Resultados (Test evaluable, N = 5.690 | Mora base: 8,15%)

| Modelo | CV AUC (5-Fold) | CV KS | Test AUC | Test Gini | Test KS | Test Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Regresión Logística (Principal)** | **0,8732 ± 0,0132** | **0,6053** | **0,8814** | **0,7628** | **0,6084** | **0,05540** |
| Random Forest (`max_depth=6`) | 0,8633 ± 0,0168 | 0,5889 | 0,8723 | 0,7446 | 0,5868 | 0,05813 |

* **Definición de default:** Caer en **Situación 3 o peor en el BCRA** (mora mayor a 90 días) en los siguientes 12 meses.
* **Regla dura previa (*Policy Knock-Out*):** Rechazo automático para Situación 4–5 o `2+` cheques rechazados (**1.034 casos, 5,17% del total, mora real 72,34%**).
* **Impacto de negocio en `Score ≥ 850` (`PD ≤ 15%`):**
  * Sin modelo (100% aprob. del segmento evaluable): mora **8,15%**, resultado ilustrativo **ARS 389,5M**.
  * Con `Score ≥ 850` (**83,9% aprob. evaluable / 79,6% del total**): mora **3,20%**, **67,0%** de defaults evitados y resultado **ARS 563,4M (+ARS 173,9M / +44,6%)**.

*(Supuestos P&L ilustrativos en moneda constante base dic-2025: ticket `ARS 1.000.000`, margen neto `15%`, `LGD = 85%` → punto de equilibrio analítico `PD* = 15,0%`.)*

![Tasa de default por situación BCRA](reports/figures/01_mora_por_bcra.png)

![Curvas ROC y KS en Test](reports/figures/05_roc_y_ks_test.png)

## Política de Crédito y Bandas de Score (0–1.000)

Escala lineal intuitiva: `Score = round((1 − PD) × 1.000)` (mayor score = menor riesgo).

| Banda de Riesgo | Solicitudes | % Cartera | Defaults | PD Pred. (%) | Mora Real (%) | % Defaults Tot. | Decisión Sugerida |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Bajo (950–1000)** | 3.716 | 65,31% | 53 | 1,62% | 1,43% | 11,4% | Aprobar directo (tasa pref. / línea estándar) |
| **Medio-Bajo (900–949)** | 742 | 13,04% | 58 | 7,13% | 7,82% | 12,5% | Aprobar estándar (controlar RCI ≤ 35%) |
| **Medio-Alto (800–899)** | 527 | 9,26% | 74 | 14,43% | 14,04% | 15,9% | Revisión manual / menor monto o tasa mayor |
| **Alto (0–799)** | 705 | 12,39% | 279 | 40,79% | 39,57% | 60,1% | Rechazar |

![Bandas de Score 0-1000 y mora real](reports/figures/08_bandas_score_y_mora.png)

![Trade-off aprobación vs mora](reports/figures/09_tradeoff_aprobacion_vs_mora.png)

## Decisiones Metodológicas Clave

* **Prevención de *data leakage*:** Deduplicación y *split* estratificado **70% Train / 30% Test** antes de cualquier imputación, codificación o escalado (`Pipeline` + `ColumnTransformer` de `scikit-learn`).
* **Manejo de nulos con señal de negocio:** En lugar de solo imputar con la mediana, se agregaron las banderas `ingreso_no_declarado` (`OR = 1,553`) y `sin_tarjeta` (`OR = 1,233`).
* **Control de inflación:** Montos expresados en pesos constantes (base dic-2025) y prioridad a ratios adimensionales (`rci_total` y `monto_sobre_ingreso`).
* **Validación de *outliers*:** No se eliminaron extremos reales; los `49` casos con `rci_total > 0,90` concentran **44,90% de mora** (5,5× la media evaluable).
* **Sin `class_weight="balanced"`:** Permite mantener probabilidades calibradas (`PD` media predicha `8,38%` vs. mora real `8,15%`) y controlar el desbalance mediante el umbral de decisión.
* **Principales drivers (`Odds Ratio`):** `peor_situacion_bcra_12m` (`1,713`), `rci_total` (`1,711`), `tipo_empleo_Informal` (`1,593`), `ingreso_no_declarado` (`1,553`) y `uso_limite_tarjeta` (`1,419`) vs. factores protectores `Rel. Dep. Público` (`0,275`), `Rel. Dep. Privado` (`0,528`) y `tiene_cuenta_sueldo` (`0,733`).
* **Por qué el *knock-out* es obligatorio:** Al extrapolar el modelo sobre `knockout_ar.csv`, un `2,90%` (≈30 casos) superó `Score ≥ 850` (máx. `984`), confirmando que no se debe delegar al score casos fuera del dominio de entrenamiento.

## Estructura del Repositorio

```text
credit-scoring-ar/
├── README.md
├── data/
│   ├── credit_scoring_ar.csv      # Dataset sintético generado
│   ├── train_ar.csv               # 13.276 filas (70% evaluable)
│   ├── test_ar.csv                # 5.690 filas (30% evaluable)
│   ├── knockout_ar.csv            # 1.034 filas rechazadas por política
│   ├── predicciones_test_ar.csv
│   └── modelo_logit_ar.joblib
├── src/
│   ├── generar_dataset_ar.py      # Simulación sintética calibrada a AR
│   ├── 01_eda_limpieza.py         # Deduplicación, knock-out, split 70/30 y EDA
│   ├── 02_features_modelo.py      # Pipeline, VIF, Logit vs. RF, CV 5-Fold y umbrales
│   └── 03_score_y_politica.py     # Score 0-1.000, bandas, P&L y trade-off
└── reports/
    ├── tabla_bandas_ar.csv
    ├── tabla_corte_ar.csv
    └── figures/                   # 9 gráficos PNG listos
```

## Cómo Reproducir

```bash
pip install pandas numpy scikit-learn matplotlib joblib
python src/generar_dataset_ar.py
python src/01_eda_limpieza.py
python src/02_features_modelo.py
python src/03_score_y_politica.py
```

## Limitaciones y Próximos Pasos

* **Datos sintéticos lineales en *log-odds*:** Favorece naturalmente a la Regresión Logística frente a modelos de árboles; sobre datos reales conviene comparar también *Gradient Boosting*.
* **Escala lineal:** Comprime la distribución superior (`P50 = 975`, `P75 = 991`); migrar a escala **PDO (*log-odds*)** permitiría mayor granularidad comercial en clientes de bajo riesgo.
* **VIF de dummies:** Al usar `Autonomo` (clase minoritaria) como categoría base, `Relacion_Dep_Privado` marcó `VIF = 5,73`. Cambiar la referencia a la clase mayoritaria baja los VIF por debajo de 5 sin alterar las predicciones.
* **Mejoras futuras:** Validación *Out-of-Time* por cosechas mensuales, incorporación de variables macroeconómicas reales (IPC/tasa/desempleo) y ajuste de `LGD` por segmento...
