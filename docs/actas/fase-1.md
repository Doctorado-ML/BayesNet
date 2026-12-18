# Acta de la fase 1 — Suavizado

Desarrollo de BayesNet 2.0.0 (plan: nota 26 de la vault, «Plan de desarrollo BayesNet 2.0.0», §5 fase 1).

- **Fecha**: 2026-12-18.
- **Estado**: **puerta pasada** el 2026-12-18. Con `ADDITIVE` α = 1 la biblioteca da lo que daba la 1.5.1 salvo en `XA1DE`, y una muestra de 1.800 folds de S3–S8 es idéntica a la segunda ejecución.
- **Código de producción**: `bayesnet/network/Smoothing.{h,cc}`, las firmas de `fit` de toda la biblioteca, `Network.cc` y los cuatro motores X (`Xaode.hpp`, `Xaode2de.hpp`, `XSPODE.cc`, `XSP2DE.cc`).

## Commit probado y plataformas

| | Linux | macOS |
|---|---|---|
| Plataforma | x86-64, Fedora 44, GCC 16.2.1, 32 hilos | arm64, macOS 27.2.1, Apple clang 21.0.0 |
| Commit | `74ad0f7`, el del paso 1.4; `main` tras fusionarlo es `31500bc`, con el mismo árbol | `74ad0f7` |
| Suite (`make test`) | `All tests passed (418111 assertions in 224 test cases)` | `All tests passed (418104 assertions in 224 test cases)` |
| Sanitizadores (`make test-asan`) | Lo mismo, en 11 min 23 s, sin ningún informe de ASan ni de UBSan | Lo mismo, en 7 min 2 s (`detect_leaks=0`), sin ningún informe |
| Estado | Ejecutado | Ejecutado, en una sesión de Claude Code abierta por Ricardo en el Mac |

La diferencia de 7 aserciones entre plataformas es la de la fase 0 (comprobaciones condicionadas a la plataforma) y se ha mantenido constante en los cuatro pasos.

## Resultado por paso

Cada paso tuvo su incidencia, su rama y su PR, con la prueba escrita antes que el código y vista fallar.

| Paso | PR | Verificación del plan | Resultado |
|---|---|---|---|
| 1.1 Interfaz | #58 (incidencia #57, `2ad791c`) | Red de regresión idéntica en todos los modelos. Pruebas unitarias del objeto | `TestSmoothing.cc` (`[Smoothing]`, 13 casos, 387 aserciones) no compilaba antes de la clase. Red en verde sin regenerar ningún valor. `Smoothing_t` eliminado; los cinco `switch` piden la pseudocuenta al objeto |
| 1.2 Regla de escala en `Network` | #64 (incidencia #63, `9197aad`) | Red idéntica con pesos normalizados. Caso a mano con cada suavizado. Mismo resultado con pesos que suman 1 y que suman N. Red construida a mano | Seis casos nuevos de `[Network]` fallaban antes (17 aserciones) y pasan. Red en verde sin regenerar; diferencia de último bit declarada (R7) |
| 1.3 Regla de escala en los motores | #68 (incidencia #65, `2a3c3d2` y `1a174ed`) | Red idéntica en `XA2DE`, `XBAODE`, `XBA2DE`, `XSpode` y `XSp2de`. Cambio declarado en `XA1DE`, regenerado en commit aparte. Invariancia a la escala en los cuatro motores | Tres casos nuevos de `[Oracle][Smoothing]` fallaban antes (84 aserciones) y pasan. Los ficheros de `XSPODE`, `XSP2DE`, `XA2DE`, `XBAODE` y `XBA2DE` salen idénticos byte a byte. `XA1DE` regenerado en `1a174ed` (R1) |
| 1.4 `M_ESTIMATE` en la familia AnDE | #70 (incidencia #69, `74ad0f7`) | `XSpode` y `XSp2de` frente al oráculo a 1e-9; casos a mano; con pesos uniformes, igual que Weka sobre un solo superpadre | Tres casos nuevos de `[Oracle][Smoothing]` fallaban antes (113 aserciones) y pasan: los cuatro motores frente al oráculo (1e-9, con m = 1 y 3 y tres juegos de pesos), casos a mano (1e-12) y Weka (1e-9; `Xaode` contra su A1DE, y `XSpode` y `XSp2de` contra un solo superpadre sin hijos, en siete folds). Red en verde sin regenerar |

Fuera de la tabla del plan, encontrado en el paso 1.3 y corregido en su propio PR (#67, incidencia #66, `60aca51`): `XSpode`, `XSp2de` y `XA1DE` acumulaban los conteos del ajuste anterior al reajustar el mismo objeto. Prueba nueva `TestRefit.cc` (`[Refit]`). Los conjuntos crean un modelo nuevo en cada iteración y no cambian.

## Diferencias de la red de regresión

| Registro (§6 del plan) | Qué se mueve | Dónde quedó |
|---|---|---|
| R1 | `XA1DE`: el suavizado por defecto pasa de 1/N de instancia por celda a una instancia. Aciertos en entrenamiento: diabetes 642 → 630, ecoli 303 → 299, glass 176 → 171, heart-statlog 232 → 230, mfeat-factors 2000 → 1997, spambase 4388 → 4335; iris y liver-disorders no cambian | `golden_XA1DE.json` regenerado en `1a174ed`. La 1.5.1 se recupera con `Smoothing::additive(1.0 / N)` (medido: con ese valor la red pasa contra los valores de la 1.5.1) |
| R7 | Último bit de `predict_proba` en TAN, KDB, SPODE, SPnDE, TANLd, KDBLd y SPODELd: hasta 2,8e-16, sin ninguna predicción, acierto, contador, grafo ni nota distintos | No se regenera: tolerancia de 1e-9. Aceptado por Ricardo el 2026-12-18 |

Fuera de la red, que solo usa `ADDITIVE`:

| Registro | Qué cambia | Dónde se ve |
|---|---|---|
| R5 | `LAPLACE` y `CESTNIK` desaparecen; eran `additive(N)` y `mEstimate(N)` con pesos que suman 1 | `TestSmoothing.cc` comprueba las equivalencias |
| R6 | `Network::fit` con pesos que no suman 1 suaviza distinto; con pesos de 1, lo que daba `ORIGINAL` es `additive(1.0 / N)` | `TestBayesNetwork.cc` |
| R8 | Con `M_ESTIMATE`, la familia AnDE estima la raíz como conjunta; `mEstimate(N)` deja de ser el `CESTNIK` de la 1.5.1 en `XSpode` y `XSp2de` y no se recupera | Dos valores esperados de `TestXSPODE.cc` (acierto 0,966667 → 0,946667) y `TestXSPnDE.cc` (0,866667 → 0,8), sobre iris |

## Cambios del plan durante la fase

- **I5 y el paso 2.2, retirados** (decisión de Ricardo del 2026-12-18). Con la regla de escala, normalizar los pesos de `XA1DE` no cambia nada, así que `normalize_weights` no habría tenido efecto. La 1.5.1 de `XA1DE` se alcanza con `additive(1.0 / N)`, y la comparación con S1 de la puerta de la fase 2 se hace con el programa de nivel 2, que conoce el N de cada fold (`LEGACY_1_OVER_N`).
- **Referencia de Weka ampliada**: `tests/data/weka` lleva además, en cada fold, las respuestas de Weka con un solo superpadre (`spode_root`, `sp2de_root`). Las que había salen idénticas.

## Pruebas de nivel 2

Puerta: una muestra de folds de S3–S8 idéntica a la segunda ejecución.

- **Programa**: `tests/level2/protocol`, nuevo en esta fase (`tests/level2/README.md`). Repite el protocolo del experimento (5 semillas × 5 folds estratificados, `pkilog` ajustado con el train de cada fold) con la biblioteca compilada de este árbol y con `Dataset.cpp` y `Discretization.cpp` de Platform sin modificar. `src/common` de Platform es idéntico en el commit de la segunda ejecución (`948693d`) y en el usado (`5527037`).
- **Biblioteca**: `main` en `31500bc`, compilada en Release. Suavizado `ADDITIVE` α = 1.
- **Dónde**: en la máquina de Linux (32 hilos, 61 GB), **no en WareWulf**: los datasets, los resultados de E2 y los fuentes de Platform están en ella y la muestra cabe. No hay trabajo de Slurm.
- **Muestra**: 12 datasets por las 6 series, 1.800 folds. Son los más baratos de cada banda según los tiempos de E2. Banda A: `qsar-biodeg`, `kr-vs-kp`, `steel-plates-fault`, `cardiotocography`, `spambase`, `splice`, `texture`, `satimage`. Banda B: `hill-valley`, `jasmine`, `semeion`, `scene`.
- **Comparación**: `tests/level2/compare.py`, igualdad exacta del acierto de cada fold con `scores_test` del JSON de E2 de la serie, en el mismo orden de semilla y fold.
- **Resultado**: `1800 of 1800 folds identical to the second execution`. Las 72 parejas de serie y dataset dan 25 de 25 y diferencia máxima 0. Salida completa en `docs/actas/fase-1-nivel2.txt`.

La salida dice `bayesnet 1.5.1` porque el número de versión del proyecto no se cambia hasta la fase 7.

## Observaciones

- **Lo que la muestra no cubre**: los datasets pesados (de `connect-4` en adelante por coste), que son los que necesitarían WareWulf. La auditoría midió el 2026-12-17, con una copia parcheada de la 1.5.1, que `ADDITIVE` reproduce `ORIGINAL` en los 40 datasets de S3 y S4; el paso 7.5 repite todas las puertas de nivel 2 sobre el commit candidato.
- **`dna` y `mfeat-karhunen`** no están en la muestra: se retiraron de la carpeta de datasets el 2026-12-18 (siguen en `old/datasets_retired`).
- **S7** (`order=rand`) sigue reproduciéndose porque la semilla fija 173 no se toca hasta la fase 6.
- **`XA1DE` sin suavizado aborta en glass** («Can't normalize array. Sum is NaN», excepción dentro de un hilo de predicción): incidencia #62, abierta. La parte del NaN encaja en el paso 2.3.
- **`predict_proba(vector)` de `XA1DE` y `XA2DE` a través de un `BaseClassifier*`** lanza «Ensemble has no models to predict with»: las dos clases declaran la versión de vectores con `const` y sin `override`, y por la base se llama a la de `Ensemble`. Incidencia #73, abierta.

## Abierto

| | Qué | Quién |
|---|---|---|
| 1 | Fusionar el PR con `tests/level2` y esta acta | Ricardo |
| 2 | Si la muestra de nivel 2 se amplía a datasets pesados en WareWulf antes de la fase 7 | Ricardo decide |
| 3 | ~~Abrir incidencia para `predict_proba(vector)` a través de `BaseClassifier*` en `XA1DE` y `XA2DE`~~. Abierta el 2026-12-18: #73. Sin paso del plan asignado | Hecho |
| 4 | Ramas remotas ya fusionadas sin borrar: `test/golden-regression`, `feat/smoothing-object`, `feat/smoothing-scale-network`, `fix/x-engines-refit`, `feat/smoothing-scale-engines`, `feat/m-estimate-joint-root` | Ricardo decide |
