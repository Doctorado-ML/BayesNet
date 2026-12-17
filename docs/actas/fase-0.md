# Acta de la fase 0 — Red de seguridad

Desarrollo de BayesNet 2.0.0 (plan: nota 26 de la vault, «Plan de desarrollo BayesNet 2.0.0», §5 fase 0).

- **Fecha**: 2026-12-16.
- **Estado**: **puerta pasada** el 2026-12-16: la red de regresión está en verde sobre la 1.5.1 en Linux y en macOS. Queda fusionar el PR 56 (ver «Abierto»).
- **Código de producción**: sin cambios. `bayesnet/` es el de `main` (`0fb155b`, versión 1.5.1).

## Commit probado y plataformas

| | Linux | macOS |
|---|---|---|
| Plataforma | x86-64, Fedora 44, GCC 16.2.1, 32 hilos | arm64, macOS 27.2.1, Apple clang 21.0.0 |
| Commit | `1db567c` (rama `test/golden-regression`: `2e578c8` red de regresión, `493e34c` oráculo y datos, `3e8e4c4` sanitizadores, sobre `0fb155b`) | `899e1b8` (el anterior más los dos ficheros de diferencias de macOS) |
| Estado | Ejecutado | Ejecutado, en una sesión de Claude Code abierta por Ricardo en el Mac |

## Resultado por paso

| Paso | Verificación del plan | Resultado |
|---|---|---|
| 0.1 Punto de partida | `make test` pasa en las dos plataformas; se anota el número de casos y aserciones | Linux: `All tests passed (267052 assertions in 184 test cases)` sobre `0fb155b`. `tooling/conan-upload` ya estaba fusionada (PR 54). macOS: la suite anterior a la red pasa entera (ver 0.2) |
| 0.2 Red de regresión | La red pasa sobre la 1.5.1 en las dos plataformas; diferencias entre plataformas con su tolerancia documentada | Linux: `All tests passed (180 assertions in 3 test cases)` con `[Golden]`. Dos generaciones seguidas dan ficheros idénticos byte a byte. macOS: contra la referencia de Linux fallan 2 de las 180 entradas y nada más (`193 passed, 1 failed` de 194 casos); con sus dos ficheros de diferencias, `All tests passed (282212 assertions in 194 test cases)` |
| 0.3 Datos de la auditoría | Cada fichero con su SHA-256 y su procedencia en `tests/README.md` | Hecho: 7 folds con las salidas de Weka (`tests/data/weka`) y 4 ficheros de la auditoría (`tests/data/audit`), con SHA-256 y procedencia. Casos a mano escritos como pruebas. Con una desviación (ver abajo) |
| 0.4 Oráculo de fuerza bruta | Coincide con las salidas de Weka guardadas en 0.3 a 1e-9; es independiente de los motores | Hecho: `All tests passed (14987 assertions in 7 test cases)` con `[Oracle]`. Mismas predicciones y diferencia ≤ 1e-9 con el A1DE de Weka en 7 folds y con el A2DE en 6 |
| 0.5 Sanitizadores | La suite pasa limpia sobre la 1.5.1, o los avisos quedan inventariados | Linux: `make test-asan` da `All tests passed (282219 assertions in 194 test cases)` en 10 min 56 s, **sin ningún aviso** de ASan, de LeakSanitizer ni de UBSan (UBSan sin recuperación: un aviso habría abortado). El binario enlaza `libasan.so.8` y `libubsan.so.1`; solo está instrumentado el código compilado aquí, no libtorch. macOS (sin detección de fugas, que no existe en arm64): `All tests passed (282212 assertions in 194 test cases)` en 6 min 57 s, sin ningún aviso |

Suite completa en Linux con todo lo anterior: `All tests passed (282219 assertions in 194 test cases)`, 2 min 15 s (antes, unos 30 s: la red añade 75 s y el oráculo 8 s).

## Detalle

### 0.2 Red de regresión

- **Qué compara**, para 18 modelos: aciertos, predicciones (las 20 primeras y un hash de todas), 10 filas de `predict_proba` con todos sus dígitos (tolerancia 1e-9; 1e-6 si el modelo devuelve float32), contadores de tamaño, hash del grafo, notas y estado. Además, 14 variantes de hiperparámetros del *boosting* (9 en `XBA2DE`) y 6 de otros modelos. Descripción completa en `tests/README.md`.
- **Se ha visto fallar**: con la pseudocuenta de `Network` multiplicada por 1,001, se ponen en rojo los 11 modelos sobre `Network` cuyas probabilidades son medias, y siguen en verde los modelos X, que no la usan. El cambio se deshizo.
- **Rama `v2/phase-0-golden-tests`: se descarta** (decisión que el plan dejaba a este paso). Está 88 commits por detrás de `main`, sus valores son de la 1.2.x, omite la comparación fuera de Linux y arrastra reescrituras de la suite que `main` ya resolvió de otra forma. Se ha reutilizado el diseño de su `TestGolden.cc`. La rama remota sigue donde estaba: borrarla es decisión de Ricardo.
- **Plataformas**: la referencia es la de Linux en todas. Una plataforma con diferencias guarda solo las entradas que cambian en `golden_<modelo>.<plataforma>.json`.
- **Diferencias en macOS arm64**: 2 entradas de 180, las dos en la discretización local de `glass`; el grafo coincide en ambas.

  | Entrada | Qué cambia | Qué no cambia |
  |---|---|---|
  | `KDBLd`, `glass` | `states` 63 → 59; aciertos 185 → 186; una predicción; las 60 probabilidades guardadas, hasta 3,9e-02 | Grafo, nodos, aristas y notas |
  | `AODELd`, `glass` | `states` 469 → 467 | Todo lo demás: predicciones, probabilidades (diferencia 0), grafo y notas |

  La de `KDBLd` es la ya estudiada en `analisis_portabilidad_tests.md` (§7.quinquies). La de `AODELd` no constaba: la suite anterior no comprueba su número de estados. Ninguna toca a los modelos de la 2.0.0 (`XA1DE`, `XA2DE`, `XSpode`, `XSp2de`, `XBAODE`, `XBA2DE`), que coinciden en las dos plataformas dentro de la tolerancia.
- **El número de aserciones difiere entre plataformas** (282.219 en Linux, 282.212 en macOS) con los mismos 194 casos: hay comprobaciones condicionadas a la plataforma, como las de afinidad de `TestThreadLimit`.

### 0.3 Datos — desviación respecto al plan

El plan decía «copiar» los folds discretizados y las salidas de Weka de la auditoría. **No existen como ficheros**: `tests/weka_comparar.py` de la auditoría los genera en una carpeta temporal y solo guarda el resumen por fold. Lo hecho:

- **Folds y salidas de Weka generados de nuevo** para siete datasets de `tests/data` (iris, glass, ecoli, diabetes, heart-statlog, liver-disorders, spambase), con Weka 3.9.3 y el paquete AnDE 1.2.1, las mismas versiones y opciones que la auditoría. Generador: `tests/weka/generate.sh`.
- **Copiados de la auditoría** (commit `56488d1`), como referencia de las pruebas de nivel 2: `contrafactual-aode.json`, `contrafactual-a2de.json`, `weka-a1de.json` y `weka-a2de.json`.
- Los folds del experimento (40 datasets) no se han copiado: las pruebas de nivel 2 los generan en WareWulf con el programa de prueba de cada fase.

### 0.4 Oráculo

`tests/AnDEOracle.h`, portado de `referencia/ande.py`, con lo que le faltaba para las fases 1 a 4: estimación m con la raíz como conjunta, regla de escala W/N, umbral de frecuencia y respaldo de Weka (A2DE → AODE → naive Bayes). Tres comprobaciones independientes de él:

- casos calculados a mano con fracciones exactas, a 1e-12 (los dos suavizados, dos valores de cada parámetro, pesos no uniformes, valor no visto, umbral y respaldo);
- propiedades del algoritmo, a 1e-12;
- Weka, a 1e-9 y con las mismas predicciones.

Y ya se usa sobre la biblioteca: `XSpode`, `XSp2de` y `XA2DE` de la 1.5.1 con `ORIGINAL` coinciden a 1e-9 con el oráculo con `ADDITIVE` α = 1. Es la equivalencia que la nota 24 §10.3 da por supuesta y que la fase 1 tiene que conservar.

## Observaciones

- **`AODELd` devuelve votos**, no una media de probabilidades: su `predict_proba` no se mueve con cambios pequeños de las estimaciones y la red lo ve peor que al resto. Sus modelos base quedan cubiertos por `SPODELd`.
- **`kdd_JapaneseVowels` no sirve como está**: su clase no es el último atributo y `RawDatasets` toma como clase un atributo continuo, con miles de valores. No se usa en la red. No se ha tocado.
- **La comparación con el oráculo hay que hacerla por la interfaz de vectores**: por la de tensores, `XSpode`, `XSp2de` y `XA2DE` devuelven float32 y la diferencia es del orden de 1e-8.
- **`XA2DE` en `spambase`** (57 variables) es el caso más lento de la red: 13 s.

## Diferencias de la red de regresión

Ninguna: la red se ha generado en esta fase y no hay cambios de cálculo. El registro de cambios numéricos (§6 del plan) no tiene entradas aplicadas.

## Pruebas de nivel 2

No hay en esta fase.

## Abierto

| | Qué | Quién |
|---|---|---|
| 3 | Los pasos 0.2 a 0.5 van en una sola rama (`test/golden-regression`, subida), con un commit por paso y un solo PR, y no en una rama por paso como pide la regla 2 del plan. Incidencia: #55 | Ricardo decide si se separa |
| 4 | **Fusionar el PR** de la fase | Ricardo |
| 5 | ~~Borrar la rama remota `v2/phase-0-golden-tests`~~. Borrada el 2026-12-17 por decisión de Ricardo; su último commit era `377587e` | Hecho |
| 6 | ~~`plan_2_0.md` sigue con su nombre~~. Renombrado el 2026-12-17 a `plan_refactorizacion_api.md`, con un aviso en la cabecera, por decisión de Ricardo. Actualizar su contenido sigue siendo de la fase 7 | Hecho |
