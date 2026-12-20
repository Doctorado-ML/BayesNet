# Acta de la fase 4 — Agregación de Webb y umbral

Desarrollo de BayesNet 2.0.0 (plan: nota 26 de la vault, «Plan de desarrollo BayesNet 2.0.0», §5 fase 4).

- **Fecha**: 2026-12-20.
- **Estado**: **puerta pasada** el 2026-12-20. `XA2DE` es el A2DE de Webb que midió la auditoría (950 de 950 folds) y el A2DE de Weka (48 folds, 225.287 instancias, ninguna predicción distinta); con `aggregation: "posterior"` y `min_frequency: 0` sigue siendo la 1.5.1 (950 de 950 folds de S2); y `har` da, fold a fold, lo que dio el trabajo 294010 de la auditoría, con un pico de 233,2 GiB.
- **Código de producción**: `bayesnet/ensembles/Xa2de.hpp` y `XA2DE.{h,cc}`.

## Commit probado y plataformas

| | Linux | macOS |
|---|---|---|
| Plataforma | x86-64, Fedora 44, GCC 16.2.1 (`make test`); clúster WareWulf, GCC 14.3.0 de conda-forge (sanitizadores y nivel 2) | arm64, macOS 27.2.1, Apple clang 21.0.0 |
| Commit | `4ed223c`, el del paso 4.2; `main` tras fusionarlo es `28bb93b` | `4ed223c` |
| Suite (`make test`) | `All tests passed (614732 assertions in 267 test cases)` | `All tests passed (614725 assertions in 267 test cases)` |
| ASan y UBSan (`make test-asan`) | Clúster, trabajo 312624: lo mismo, sin ningún informe, 31 min 26 s | No se ejecuta: las pruebas pesadas del Mac, al mínimo (decisión de Ricardo del 2026-12-19) |
| ThreadSanitizer (`make test-tsan`) | Clúster, trabajo 312625, con `tests/level2/tsan-libomp.supp`: lo mismo, sin ningún informe, 17 min 56 s | No se ejecuta |
| Estado | Ejecutado | Ejecutado, en una sesión de Claude Code abierta por Ricardo en el Mac |

## Resultado por paso

| Paso | PR | Verificación del plan | Resultado |
|---|---|---|---|
| 4.1 Suma de conjuntas | #99 (incidencia #98, `55d2372` y `64c149e`) | Con `"posterior"`, red idéntica a la fase 3. A2DE igual a la suma de conjuntas de sus `XSp2de` (E). Casos a mano (A) y oráculo (B) | Hiperparámetro `aggregation`: `"joint"` (por defecto) o `"posterior"`. Las conjuntas se suman desde sus logaritmos. Con `"posterior"` reproduce los valores de la 1.5.1, guardados en `tests/data/golden/v151_XA2DE.json`. Contra el oráculo en seis datasets y cuatro suavizados, a 1e-9; a mano (521/539 y 18/539); contra las conjuntas de cada `XSp2de`. Las pruebas no compilaban antes |
| 4.2 Umbral y selección de padres | #101 (incidencia #100, `4ed223c`) | Con `M_ESTIMATE`, mismas predicciones que el A2DE de Weka y diferencia ≤ 1e-9 en los folds guardados (C) | Hiperparámetro `min_frequency`, 1 por defecto. Un SP2DE participa solo si los valores de sus dos superpadres aparecen juntos en al menos ese número de instancias; sin ninguno, responde AODE con el mismo umbral y después naive Bayes (comprobado en el código fuente de `A2DE.java`). `XA2DE` con sus valores por defecto coincide con Weka en los siete folds guardados, y también con umbrales 30, 150 y 1.000.000, para los que `tests/data/weka` gana las respuestas de Weka. Las pruebas no compilaban antes |

## Diferencias de la red de regresión

Las de la línea R2 del registro (§6 del plan), y ninguna más:

| Registro | Qué cambia | Cómo se recupera |
|---|---|---|
| R2 | `XA2DE` suma conjuntas en lugar de promediar posteriores. Aciertos sobre el train: diabetes 681 → 676, ecoli 302 → 301, glass 177 → 173, spambase 4237 → 4367; heart-statlog, iris y liver-disorders conservan los suyos. Regenerado en un commit propio (`64c149e`) | `aggregation: "posterior"` |
| R10 (nueva, 2026-12-19) | `XA2DE` aplica el umbral de frecuencia 1 por defecto. Cambia la respuesta de las instancias de test con algún par de valores no visto en train. La red predice sobre el train y no se mueve | `min_frequency: 0` |

En macOS la red pasa contra los valores de Linux, sin fichero propio de la plataforma.

## Decisiones tomadas en la fase

| | Decisión | Quién |
|---|---|---|
| 1 | La 1.5.1 de `XA2DE` es `aggregation: "posterior"` con `min_frequency: 0` | Consecuencia de R2 y R10 |
| 2 | Con la agregación `"posterior"` y umbral, cuando no queda ningún par el respaldo es el AODE de Weka (suma de conjuntas). El plan no lo especificaba | Claude, en el paso 4.2; comunicada a Ricardo |
| 3 | Los sanitizadores de cada PR se ejecutan en el clúster (`tests/level2/job_sanitizers.sh`, PR #97) | Ricardo, 2026-12-19 |
| 4 | `har` se pide sin exclusiva, con la memoria que necesita | Ricardo, 2026-12-20 |

## Pruebas de nivel 2

Puerta: A2DE de Weka en los 24 datasets en los que Weka no se desborda (225.287 instancias en la auditoría); A2DE de Webb igual, fold a fold, a `evidencia/contrafactual` (H); `har` con el mismo acierto que el trabajo 294010 (0,9657 con `ADDITIVE`, 0,9784 con `M_ESTIMATE`) y un pico en torno a 240 GiB.

- **Programas**: `tests/level2` (`README.md`). `run_a2de.sh` ejecuta `XA2DE` en tres variantes (`VARIANT`) y `compare_a2de.py` las compara; `weka_ande.py` (antes `weka_a1de.py`) compara con Weka instancia a instancia; `job_a2de.sh`, `job_weka.sh` y `job_har.sh` son los trabajos de Slurm; `compare_har.py` compara `har` con `tests/data/audit/har-a2de.json`.
- **Biblioteca**: `main` en `28bb93b`, con la fase 4 completa, compilada en Release dentro de cada trabajo con GCC 14.3.0 de conda-forge.
- **Dónde**: **clúster WareWulf**. Todo `ADDITIVE` α = 1 salvo donde se dice.
- **Java**: los nodos de cómputo no tienen. `job_weka.sh` usa una copia del Java 8 del nodo de acceso, los jar de Weka y `WekaAnDE.class` ya compilada, en una carpeta de trabajo.
- Salida completa en `docs/actas/fase-4-nivel2.txt`.

| Comprobación | Cómo | Resultado |
|---|---|---|
| La 1.5.1 frente a S2 | `XA2DE` con `aggregation: "posterior"` y `min_frequency: 0`, 38 datasets por 25 folds (trabajo 312626, n008, 1 h 50 min) | **950 de 950 folds idénticos** a la segunda ejecución |
| A2DE de Webb (H) | `XA2DE` con `min_frequency: 0` frente a `suma_conjuntas` de `tests/data/audit/contrafactual-a2de.json` (trabajo 312627, n009, 2 h) | **950 de 950 folds idénticos** |
| Efecto del umbral por defecto | `XA2DE` sin hiperparámetros frente a la variante anterior (trabajo 312628, n010, 1 h 50 min) | 950 de 950 folds con el mismo acierto: el umbral 1 no cambia ninguno |
| A2DE de Weka | `XA2DE` con `M_ESTIMATE` m = 1 y sus valores por defecto frente al A2DE de Weka 3.9.3 (AnDE 1.2.1, `-F 1 -M 1.0`), en los folds de la auditoría: semilla 42 fold 0 y semilla 1024 fold 4 de 24 datasets (trabajo 312631, n011, 28 min) | **48 folds, 225.287 instancias** (las mismas que midió la auditoría): **0 predicciones distintas**, diferencia máxima de probabilidad 2,3e-13 |
| `har`, suma de conjuntas | `XA2DE` con `min_frequency: 0`, 25 folds de uno en uno (trabajo 312769, n012, 64 CPU) | **25 de 25 folds idénticos** a `suma_conjuntas` del trabajo 294010. Acierto 0,9657. Pico 244.497.496 kB = 233,2 GiB |
| `har`, como Weka | `XA2DE` con `M_ESTIMATE` m = 1 y sus valores por defecto, en el mismo trabajo | **25 de 25 folds idénticos** a `weka_a2de` del trabajo 294010. Acierto 0,9784. Pico 244.536.740 kB = 233,2 GiB |

Los 24 datasets de Weka son aquellos en los que su A2DE ni se desborda ni se queda sin memoria en la auditoría; quedan fuera `gas-drift` y `musk` (sin memoria), `meta_stream_intervals` (no puede normalizar) y `semeion` (`NaN`).

Memoria de `XA2DE` en el resto: `madelon`, 26,0 GiB con un fold a la vez, igual que en la fase 3.

## Observaciones

- **`har` ocupa menos que en la auditoría**: 233,2 GiB frente a 240,4 GiB (252.085.304 kB) del motor de la auditoría. El plan decía «en torno a 240 GiB».
- **Los tiempos de `har` no se comparan con los de la auditoría**: 82 min por pasada con 64 CPU de `n012` compartido, frente a 35 min con 192 hilos y `n013` en exclusiva. El plan pedía exclusiva; se pidió solo la memoria porque los dos nodos estaban ocupados por trabajos de otros usuarios y la espera se alargaba. El acierto y la memoria, que es lo que comprueba la puerta, no dependen de eso.
- **El umbral de frecuencia no cambia ningún fold** de los 38 datasets, como ya había medido la auditoría. Se implementa porque el A2DE debe ser el de Webb.
- **Ninguna instancia de `har` se queda sin pares** en la auditoría (`sin_padres` 0 en los 25 folds), así que allí no actúa el respaldo en AODE. El respaldo está comprobado contra Weka en el nivel 1 (umbral 150 en `glass` y `diabetes`).
- **Dos compiladores**: el nivel 1 se ejecutó con GCC 16.2.1 y Apple clang 21; el nivel 2 y los sanitizadores, con GCC 14.3.0.
- El número de versión del proyecto sigue en 1.5.1 hasta el paso 7.3.

## Abierto

| | Qué | Quién |
|---|---|---|
| 1 | Fusionar el PR con esta acta y los programas de nivel 2 | Ricardo |
| 2 | El paso 7.5 repite estas puertas sobre el commit candidato; `har` necesita otra vez `n013` o `n012` | Claude, con el clúster libre |
