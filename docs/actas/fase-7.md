# Acta de la fase 7 — Entrega: acta final

Desarrollo de BayesNet 2.0.0 (plan: nota 26 de la vault, «Plan de desarrollo BayesNet 2.0.0», §5 fase 7).

- **Fecha**: 2026-12-20.
- **Estado**: **todas las puertas de nivel 2 pasadas sobre el commit candidato** (`947a213`, versión 2.0.0). Quedan dos pasos, que no cambian código de la biblioteca: subir el paquete a Cimmeria (7.4) y la etiqueta `v2.0.0` (7.6).
- **Código de producción de la fase**: el de la incidencia #60 (`Xaode.hpp`, `XSPODE.{h,cc}`, `XSP2DE.{h,cc}`) y el número de versión. El resto es documentación, empaquetado y pruebas.

## Commit probado y plataformas

| | Linux | macOS |
|---|---|---|
| Plataforma | x86-64, Fedora 44, GCC 16.2.1 (`make test`, cobertura, paquete); clúster WareWulf, GCC 14.3.0 de conda-forge (sanitizadores y nivel 2) | arm64, macOS 27.2.1, Apple clang 21.0.0 |
| Suite (`make test`) | `a5be93a`: `All tests passed (615406 assertions in 280 test cases)` | `a5be93a`: `All tests passed (615399 assertions in 280 test cases)` |
| ASan y UBSan (`make test-asan`) | `a5be93a`, clúster, trabajo 314463: sin ningún informe | `0c0f221`: sin ningún informe, 13 min 14 s |
| ThreadSanitizer (`make test-tsan`) | `a5be93a`, clúster, trabajo 314464, con `tests/level2/tsan-libomp.supp`: sin ningún informe | `0c0f221`: sin ningún informe, 29 min 43 s, sin supresiones |
| Cobertura (`make coverage`) | `a5be93a`: 96,9 % de líneas (4248 de 4384) | `0c0f221`: 96,4 % |
| Nivel 2 | `947a213`, clúster: todas las puertas (abajo) | No se ejecuta: las pruebas pesadas del Mac, al mínimo (decisión de Ricardo del 2026-12-19) |

El candidato es `947a213`, el `main` tras fusionar los PR #119 y #121. Respecto a `a5be93a`, el commit sobre el que corrieron la suite y los sanitizadores, solo cambia el `Makefile` (`536561a`, PR #121: las carpetas de compilación caducadas); ni la biblioteca ni las pruebas. La constante de 7 aserciones entre plataformas es la de todas las fases. En el Mac se ejecutaron sanitizadores y cobertura por petición expresa de Ricardo para el candidato.

## Resultado por paso

| Paso | PR | Verificación del plan | Resultado |
|---|---|---|---|
| 7.1 Notas de versión y guía de migración | #112 (incidencia #111, `58adb0c`) | Cada línea del registro §6 aparece en las dos | `CHANGELOG.md` abre la sección 2.0.0 con la tabla de cambios incompatibles; `docs/MIGRATION_2.0.md` (nueva). R1 a R10 en las dos |
| 7.2 Cobertura y paquetes | #114 (incidencia #113, `326c0e5`) | `make coverage` funciona | La opción de Conan pasaba `CODE_COVERAGE` y CMake espera `ENABLE_COVERAGE`. Corregido |
| Incidencia #60, tablas de más de 2^31 celdas | #115 (`6c690ad`, `85a1b52`) | Fuera del plan; decidida por Ricardo | Tamaños e índices de 64 bits en `Xaode`, `XSpode` y `XSp2de`. Un modelo que no cabe en la memoria física lanza `std::runtime_error` antes de reservar. Documentado en la guía de migración y en el README. Aquí el arreglo se escribió antes que las pruebas; después se retiró para verlas fallar |
| 7.3 Versión 2.0.0 | #119 (incidencia #118, `0c0f221`, `a5be93a`) | Suite, sanitizadores y cobertura en las dos plataformas | La tabla de arriba. Cobertura del código nuevo 96,65 % frente a 96,94 % del resto: 20 líneas de caminos de fallo inalcanzables desde la suite. Diferencia aceptada por Ricardo |
| Carpetas de compilación caducadas | #121 (incidencia #120, `536561a`) | Fuera del plan | `make coverage`, `test-asan` y `test-tsan` vuelven a preparar su carpeta si falta o si `conanfile.py` es más nuevo que ella |
| 7.4 Paquete Conan | #123 (incidencia #122, `562c334`), abierto | `make conan-create` y `make sample` contra el paquete | Desde un `main` limpio: paquetes Release y Debug de `bayesnet/2.0.0` en la caché local; `make sample` imprime `BayesNet library version: 2.0.0` y `Score: 0.973333` (`TANLd`, `iris`). `sample/conanfile.txt` pedía todavía la 1.5.1. **Sin subir a Cimmeria** |
| 7.5 Todas las puertas de nivel 2 | este | Acta final con cada salida | Abajo |
| 7.6 Etiqueta `v2.0.0` | — | Sobre el commit probado | Pendiente |

## Pruebas de nivel 2 sobre el candidato

- **Biblioteca**: `947a213`, compilada en Release dentro de cada trabajo con GCC 14.3.0 de conda-forge. Cada trabajo, en una copia propia del árbol (los nodos de cómputo no tienen git; la copia se comprobó igual al árbol local por suma de comprobación).
- **Dónde**: clúster WareWulf, ocho trabajos de Slurm lanzados a la vez el 2026-12-20. `ADDITIVE` α = 1 salvo donde se dice.
- **Programas**: `tests/level2` (`README.md`, sección «Every gate at once»). Las puertas de las fases 1 y 2, que en su día corrieron en la máquina de Linux, tienen ahora trabajo de Slurm: `job_boosting.sh` y `job_aode.sh`; `job_weka.sh` acepta `MODEL=XA1DE`.
- Salida completa en `docs/actas/fase-7-nivel2.txt`.

| Puerta | Comprobación | Trabajo | Resultado | En su fase |
|---|---|---|---|---|
| Fase 1 | Series de *boosting* S3, S4, S5, S6 y S8 en la muestra de 12 datasets, frente a la segunda ejecución | 314521, n008, 48 min | **1500 de 1500 folds idénticos** | 1500 de 1500 |
| Fase 2 | `XA1DE` `legacy` (α = 1/N, sin umbral) frente a S1, 40 datasets | 314522, n009, 35 min | **1000 de 1000 folds idénticos** | 1000 de 1000 |
| Fase 2 | `XA1DE` `norm` (sin umbral) frente al AODE de pesos normalizados de la auditoría | el mismo | **1000 de 1000 folds idénticos** | 1000 de 1000 |
| Fase 2 | `XA1DE` por defecto frente a `norm` | el mismo | 1000 de 1000 folds con el mismo acierto | lo mismo |
| Fase 2 | `XA1DE` con `M_ESTIMATE` frente al A1DE de Weka, dos folds de 40 datasets | 314523, n010, 11 min | **80 folds, 298.323 instancias, 0 predicciones distintas**; diferencia máxima de probabilidad 9,7e-13 | 0 distintas |
| Fase 3 | `XA2DE` con `aggregation: "posterior"` y `min_frequency: 0` frente a S2, 38 datasets | 314525, n010, 1 h 46 min | **950 de 950 folds idénticos** | 950 de 950 |
| Fase 4 | `XA2DE` con `min_frequency: 0` frente al A2DE de Webb de la auditoría | 314526, n011, 1 h 47 min | **950 de 950 folds idénticos** | 950 de 950 |
| Fase 4 | `XA2DE` por defecto frente a la anterior | 314527, n009, 2 h 3 min | 950 de 950 folds con el mismo acierto | lo mismo |
| Fase 4 | `XA2DE` con `M_ESTIMATE` frente al A2DE de Weka, dos folds de 24 datasets | 314524, n011, 29 min | **48 folds, 225.287 instancias, 0 predicciones distintas**; diferencia máxima 2,3e-13 | lo mismo, 2,3e-13 |
| Fase 4 | `har`, suma de conjuntas, 25 folds de uno en uno | 314528, n012, 64 CPU sin exclusiva, 3 h 5 min | **25 de 25 folds idénticos** al trabajo 294010 de la auditoría. Acierto 0,9657. Pico 244.512.980 kB = 233,2 GiB | 25 de 25, 233,2 GiB |
| Fase 4 | `har`, como Weka (`M_ESTIMATE`, valores por defecto) | el mismo | **25 de 25 folds idénticos**. Acierto 0,9784. Pico 244.508.824 kB = 233,2 GiB | 25 de 25, 233,2 GiB |

Memoria de `XA2DE` en `madelon`, con un fold a la vez: 27.313.064 kB = 26,0 GiB, como en las fases 3 y 4.

Ningún trabajo falló ni hubo que repetir ninguno. Las fases 5 y 6 no tienen puerta de nivel 2: la 5 quedó sin objeto (pasos 5.2 y 5.3 retirados, incidencia #106) y la 6 no puede compararse con la segunda ejecución (R4).

## Observaciones

- **La serie S7 no se repite**: `order: "rand"` exige semilla desde la fase 6 y no puede dar lo que dio la segunda ejecución (R4).
- **La puerta de la fase 1 es la muestra de 12 datasets**, como entonces, no los 40.
- **`XA2DE` cubre 38 datasets** (los de S2) más `har` aparte; el A2DE de Weka, 24, porque en el resto se desborda o se queda sin memoria.
- **`har` volvió a pedirse sin exclusiva**, así que sus tiempos (99 y 83 min por pasada) no se comparan con los de la auditoría.
- **Tres compiladores**: GCC 16.2.1 y Apple clang 21 en el nivel 1; GCC 14.3.0 en el nivel 2 y en los sanitizadores de Linux.
- **La fecha de `CHANGELOG.md`** para la 2.0.0 es 2026-12-21, el día de la etiqueta. Se corrigió en el último commit antes de etiquetar (era 2026-12-20, el día del candidato); ese commit solo cambia esa fecha y esta línea.

## Abierto

| | Qué | Quién |
|---|---|---|
| 1 | Fusionar el PR #123 (`sample` pide `bayesnet/2.0.0`) y el de esta acta | Ricardo |
| 2 | Paso 7.6: etiqueta `v2.0.0` sobre el `main` resultante. Esos dos PR no tocan la biblioteca ni la suite: solo `sample/conanfile.txt`, `tests/level2` y `docs` | Ricardo decide; Claude la crea |
| 3 | Paso 7.4: `make conan-create` y `make conan-upload` desde el commit etiquetado. La receta exporta `tests/`, así que la revisión del paquete depende del commit. Es una publicación: con confirmación de Ricardo | Claude, tras la etiqueta |
| 4 | Incidencias que quedan para después de la 2.0.0: #106, #61, #49, #20, #17 | Ricardo |
| 5 | La nota 25 sigue con PyClassifiers 2.0.0, Platform 2.0.0 y las pruebas de aceptación P1 a P9, fuera de este repositorio | — |
