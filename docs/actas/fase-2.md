# Acta de la fase 2 — AODE

Desarrollo de BayesNet 2.0.0 (plan: nota 26 de la vault, «Plan de desarrollo BayesNet 2.0.0», §5 fase 2).

- **Fecha**: 2026-12-18.
- **Estado**: **puerta pasada** el 2026-12-18. `XA1DE` con la estimación m es el A1DE de Weka en los 80 folds de la auditoría, reproduce el AODE normalizado de la auditoría y, con `additive(1/N)`, la serie S1 de la segunda ejecución, fold a fold.
- **Código de producción**: `bayesnet/ensembles/Xaode.hpp`, `XA1DE.{h,cc}` y `ExpClf.h`.

## Commit probado y plataformas

| | Linux | macOS |
|---|---|---|
| Plataforma | x86-64, Fedora 44, GCC 16.2.1, 32 hilos | arm64, macOS 27.2.1, Apple clang 21.0.0 |
| Commit | `ea63c58`, el del paso 2.4; `main` tras fusionarlo es `9129766`, con el mismo árbol | `ea63c58` |
| Suite (`make test`) | `All tests passed (475644 assertions in 234 test cases)` | `All tests passed (475637 assertions in 234 test cases)` |
| Sanitizadores (`make test-asan`) | Lo mismo, en 13 min 45 s, sin ningún informe de ASan ni de UBSan | Lo mismo, en 10 min 49 s (`detect_leaks=0`), sin ningún informe |
| Estado | Ejecutado | Ejecutado, en una sesión de Claude Code abierta por Ricardo en el Mac |

## Resultado por paso

| Paso | PR | Verificación del plan | Resultado |
|---|---|---|---|
| 2.1 Validación de hiperparámetros | #75 (incidencia #74, `751cdba`) | Prueba de rechazo; red idéntica | `ExpClf::setHyperparameters` tenía el cuerpo vacío. Ahora rechaza lo que no conoce. La prueba falló antes (no se lanzaba la excepción). Red en verde sin regenerar |
| 2.2 Pesos normalizados | — | — | **Retirado** con la decisión I5 (Ricardo, 2026-12-18): con la regla de escala del paso 1.3, normalizar los pesos de `XA1DE` no cambia nada |
| 2.3 Motor en logaritmos | #77 (incidencia #76, `8497ad0`) | Mismas predicciones que tras el paso 1.4. Invariantes (D). AODE igual a la suma de sus `XSpode` (E). Casos límite (J) | `Xaode` guarda logaritmos y normaliza una vez la suma de conjuntas. Fallaban antes 7 aserciones: subdesbordamiento (todas las clases a 0) y NaN sin suavizado. `golden_XA1DE.json` sale idéntico al regenerarlo. Invariantes, casos límite y cada SPODE del motor contra su `XSpode`, en verde. **Conteos en `double`, no enteros** (desviación aceptada por Ricardo el 2026-12-18): los enteros quedan para el motor de `XA2DE` |
| 2.4 Umbral de frecuencia | #79 (incidencia #78, `ea63c58`) | Con `M_ESTIMATE`, mismas predicciones que el A1DE de Weka y diferencia ≤ 1e-9 en los folds guardados (C) | Hiperparámetro `min_frequency`, 1 por defecto. `XA1DE` coincide con Weka en los siete folds guardados, también con umbrales de 30 y de 1.000.000 (naive Bayes), para los que `tests/data/weka` gana las respuestas de Weka. A mano y contra el oráculo con varios umbrales y pesos no uniformes |

## Diferencias de la red de regresión

Ninguna en esta fase: la red pasa sin regenerar ningún valor en los tres pasos.

Fuera de la red, una línea nueva del registro (§6 del plan):

| Registro | Qué cambia | Cómo se recupera |
|---|---|---|
| R9 | `XA1DE` aplica el umbral de frecuencia 1 por defecto: el superpadre cuyo valor no aparece en train no participa, y sin ninguno válido responde naive Bayes | `min_frequency: 0`. En los 1.000 folds del nivel 2 el acierto es el mismo con y sin umbral |

## Pruebas de nivel 2

Puerta: A1DE de Weka en los 80 folds de los 40 datasets; AODE normalizado igual, fold a fold, a `evidencia/contrafactual`; la 1.5.1 idéntica a S1 con `additive(1.0 / N)`.

- **Programas**: `tests/level2` (`README.md`). `protocol` repite el protocolo del experimento con la biblioteca de este árbol; `run_aode.sh` y `compare_aode.py` ejecutan y comparan las variantes de `XA1DE`; `weka_a1de.py` vuelca cada fold en ARFF, ajusta el A1DE de Weka 3.9.3 (paquete AnDE 1.2.1, opciones por defecto) y compara instancia a instancia.
- **Biblioteca**: `main` en `9129766`, compilada en Release.
- **Dónde**: en la máquina de Linux (32 hilos, 61 GB), **no en WareWulf**. No hay trabajo de Slurm.
- **Datasets**: los 40 de la segunda ejecución. `dna` y `mfeat-karhunen` se leen de `old/datasets_retired` del experimento.
- Salida completa en `docs/actas/fase-2-nivel2.txt`.

| Comprobación | Cómo | Resultado |
|---|---|---|
| A1DE de Weka | `XA1DE` con `M_ESTIMATE` m = 1 y `min_frequency` 1, por la interfaz de vectores (double), en los folds de la auditoría: semilla 42 fold 0 y semilla 1024 fold 4 | **80 folds, 298.323 instancias** (las mismas que midió la auditoría): **0 predicciones distintas**, diferencia máxima de probabilidad 9,7e-13. Weka no falla ni da NaN en ninguno |
| AODE normalizado (H) | `XA1DE` con `ADDITIVE` α = 1 y `min_frequency` 0, frente a `XA1DE_norm` de `tests/data/audit/contrafactual-aode.json` | **1.000 de 1.000 folds** con el mismo acierto |
| La 1.5.1 frente a S1 | `XA1DE` con `additive(1 / N)`, N el train de cada fold, y `min_frequency` 0, frente a `scores_test` de los JSON de S1 | **1.000 de 1.000 folds** idénticos. El plan pedía una muestra; se han hecho los 40 datasets |
| Efecto del umbral por defecto | `XA1DE` con `ADDITIVE` α = 1 y `min_frequency` 1, frente a la variante sin umbral | 1.000 de 1.000 folds con el mismo acierto |

Además, contra Weka en los dos sustitutos del 2026-12-18, `codon-usage` y `fabert`: 4 folds, 8.502 instancias, 0 predicciones distintas.

Tiempos: las tres variantes en los 40 datasets, 27 minutos; Weka, unos 3 minutos los 33 datasets ligeros y unos 4 los nueve pesados (con `-Xmx50g`).

## Observaciones

- **Prueba L (subdesbordamiento con muchas variables)**: `cnae-9` (856 variables), `isolet` (617) y `har` (561) dan distribuciones válidas e iguales a las de Weka. Era el caso que el motor en espacio lineal podía perder.
- **Los folds guardados en `tests/data/weka` no ejercitan el umbral 1**: ninguna instancia de test tiene un valor ausente del train. Por eso el paso 2.4 añadió referencias con umbrales 30 y 1.000.000.
- **El oráculo tenía un defecto**: con un umbral mayor que el número de instancias descartaba también naive Bayes. Corregido en el paso 2.4; es código de pruebas.
- **#62 sigue abierta en parte**: desaparece el NaN de `XA1DE` sin suavizado, pero una excepción dentro de un hilo de predicción (una instancia fuera de rango, por ejemplo) sigue terminando el programa.
- **#73 sigue abierta**: `predict_proba(vector)` de `XA1DE` y `XA2DE` a través de `BaseClassifier*`. `protocol` usa el tipo concreto para el volcado de Weka.
- El número de versión del proyecto sigue en 1.5.1 hasta la fase 7.

## Abierto

| | Qué | Quién |
|---|---|---|
| 1 | Fusionar el PR con esta acta y los programas de nivel 2 | Ricardo |
| 2 | La parte de #62 que queda (excepciones dentro de los hilos de predicción) y #73 no tienen paso asignado en el plan | Ricardo decide |
