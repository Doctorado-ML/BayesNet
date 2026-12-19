# Acta de la fase 3 — Motor de A2DE

Desarrollo de BayesNet 2.0.0 (plan: nota 26 de la vault, «Plan de desarrollo BayesNet 2.0.0», §5 fase 3).

- **Fecha**: 2026-12-19.
- **Estado**: **puerta pasada** el 2026-12-19. `XA2DE` sobre el motor nuevo da, en los 950 folds de la serie S2, el mismo resultado que la segunda ejecución, y `madelon` se ajusta con un pico de 26,0 GiB.
- **Código de producción**: `bayesnet/ensembles/TripleCounts.hpp`, `Xa2de.hpp`, `XA2DE.{h,cc}`, `ExpClf.{h,cc}`, `bayesnet/utils/Parallel.h` y `Memory.h`. `Xaode2de.hpp` sale de la biblioteca.

## Commit probado y plataformas

| | Linux | macOS |
|---|---|---|
| Plataforma | x86-64, Fedora 44, GCC 16.2.1, 32 hilos | arm64, macOS, Apple clang |
| Commit | `4b55bdd`, el del paso 3.5; `main` tras fusionarlo es `c70d170`, con el mismo árbol (`git diff 4b55bdd c70d170` vacío) | `4b55bdd` |
| Suite (`make test`) | `All tests passed (525914 assertions in 254 test cases)` | `All tests passed (525907 assertions in 254 test cases)` |
| ASan y UBSan (`make test-asan`) | Lo mismo, en 44 min 4 s (máquina ocupada), sin ningún informe | Lo mismo, en 10 min 58 s (`detect_leaks=0`), sin ningún informe |
| ThreadSanitizer (`make test-tsan`) | `[Counts]`, `[XA2DE]` y `[Threads]` en el árbol de la puerta: `All tests passed (51316 assertions in 31 test cases)`, sin informes. Batería completa en `38236f0` (#62), 16 min 20 s, sin informes | Batería completa en `d1f2a78` (paso 3.3), 25 min 1 s, y `[Threads]` en `38236f0` (#62): sin informes. No repetido en `4b55bdd`, por decisión de Ricardo de reducir al mínimo las pruebas pesadas en el Mac |
| Estado | Ejecutado | Ejecutado, en una sesión de Claude Code abierta por Ricardo en el Mac |

## Resultado por paso

| Paso | PR | Verificación del plan | Resultado |
|---|---|---|---|
| 3.1 Conteos | #83 (incidencia #82, `4fab1aa`) | Conteos iguales a los de `Xaode2de` en datasets pequeños. Cambio de tipo en 65.534, 65.535 y 65.536 instancias (K) | `TripleCounts` guarda `N(x_i, x_j, x_k, c)` una vez por terna `i < j < k`, en enteros de 16 bits hasta 65.535 instancias y de 32 a partir de ahí: 1/12 de la memoria de `Xaode2de`, o 1/6. Pruebas escritas antes que la clase: cada celda contra el conteo instancia a instancia, el cambio de ancho en los tres tamaños, pocas variables, segundo `fit` y valores fuera de rango |
| 3.2 Predicción | #85 (incidencia #84, `eb04026`) | Mismas predicciones que `XA2DE` 1.5.1 en la red; probabilidades a 1e-9 (R3). Invariantes (D). Sin `NaN` ni vectores nulos con muchas variables (L) | `XA2DE` corre sobre `Xa2de`: conteos enteros y tablas de logaritmos indexadas por el conteo; predecir es consultar y sumar. Sigue la media de posteriores de la 1.5.1. `golden_XA2DE.json` sale idéntico sin regenerarlo; el motor coincide con `Xaode2de` y con el oráculo a 1e-9 |
| 3.3 `fit` paralelo | #87 (incidencia #86, `d1f2a78`) | Mismo resultado con 1, 4 y 12 hilos. Limpio con sanitizador de hilos | Reparto por pares `j < k` con el semáforo del proceso; cada tarea escribe en bloques que no toca ninguna otra. Tablas y predicciones idénticas, valor a valor, con 1, 4 y 12 hilos. Batería completa con ThreadSanitizer sin informes en las dos plataformas. Nuevo `make test-tsan`. Contar 200 variables de 3 valores en 3.000 instancias: 1,83 s con 1 hilo, 0,50 con 4, 0,22 con 12 y 0,18 con 30 |
| 3.4 Pesos no uniformes | #91 (incidencia #90, `88b9301`) | — | **Retirado** por decisión de Ricardo del 2026-12-19, a propuesta de Claude: `XA2DE` nunca ha usado los pesos que recibe, tampoco en la 1.5.1. En su lugar `Xaode2de.hpp` sale de la biblioteca y queda en `tests/` como referencia de la 1.5.1. La prueba I no aplica. Ningún resultado cambia |
| 3.5 Memoria | #93 (incidencia #92, `4b55bdd`) | Estimador dentro del 5 % de la memoria residente (M) | `Xa2de::estimateBytes` da lo que ocupa el motor ajustado, al byte, y `estimateFitBytes` lo que pide el ajuste. `fit` lo compara con un límite antes de reservar y lanza `std::runtime_error` con la forma de los datos, la memoria necesaria y el límite. Prueba M (tabla más abajo): dentro del 5 % en todos los casos y del 0,1 % desde 1 GiB |

Fuera del plan, dentro de la fase:

| PR | Qué | Resultado |
|---|---|---|
| #88 (incidencia #73, `425b3b6`) | `predict_proba(vector)` de `XA1DE` y `XA2DE` a través de `BaseClassifier*` lanzaba «Ensemble has no models to predict with» | `ExpClf` y `XA2DE` sobrescriben la firma de la base. La prueba falló antes con ese mensaje. Cerrada |
| #89 (incidencia #62, `38236f0`) | Una excepción dentro de un hilo de trabajo terminaba el proceso con `std::terminate` | Los ocho bucles con hilos de la biblioteca pasan a `parallelChunks` (`bayesnet/utils/Parallel.h`), que guarda la primera excepción, espera a todos los hilos, devuelve los turnos del semáforo y la relanza en el hilo de quien llama. La prueba abortaba antes con SIGABRT. Cerrada |

### Prueba M: el estimador frente a la memoria residente

`tests/level2/memory.cc`, datos sintéticos, 12 hilos. La memoria residente es lo que crece el proceso al ajustar.

| Plataforma | Variables | Instancias | Valores | Estimado (GiB) | Residente (GiB) | Estimado / residente |
|---|---|---|---|---|---|---|
| Linux | 60 | 20.000 | 5 | 0,0172 | 0,0180 | 0,9568 |
| Linux | 100 | 70.000 (32 bits) | 3 | — | — | 0,9599 |
| Linux | 120 | 3.000 | 4 (3 clases) | — | — | 0,9927 |
| Linux | 200 | 2.000 | 3 | — | — | 0,9944 |
| Linux | 300 | 5.000 | 4 | 1,1091 | 1,1100 | 0,9992 |
| Linux | 500 | 2.000 | 4 | 5,1297 | 5,1306 | 0,9998 |
| Linux | 500 | 2.080 | 7 | 26,7299 | 26,7308 | 1,0000 |
| macOS | 300 | 5.000 | 4 | 1,1091 | 1,1103 | 0,9989 |
| macOS | 500 | 2.000 | 4 | 5,1297 | 5,1319 | 0,9996 |

## Diferencias de la red de regresión

Ninguna en esta fase: la red pasa sin regenerar ningún valor en todos los pasos.

Del registro (§6 del plan) solo aplica R3, ya prevista: el denominador de un hijo es el conteo del par en lugar de la suma de las celdas del hijo, la misma cantidad con otro redondeo en el último bit. No llega a cambiar ningún valor de la red ni ningún fold del nivel 2.

## Decisiones tomadas en la fase

| | Decisión | Quién |
|---|---|---|
| 1 | El paso 3.4 se retira y `Xaode2de` sale de la biblioteca | Ricardo, 2026-12-19, a propuesta de Claude |
| 2 | `XA2DE` gana el hiperparámetro `max_memory_gb` (0, por defecto, es la memoria física de la máquina), como el de `XBA2DE`. No estaba en la lista de la interfaz del plan | Claude, en el paso 3.5; comunicada a Ricardo, sin objeción |
| 3 | Las pruebas pesadas de Linux (nivel 2) se ejecutan en el clúster WareWulf; en el Mac, las mínimas | Ricardo, 2026-12-19 |

## Pruebas de nivel 2

Puerta: los 950 folds de S2 con predicciones idénticas a la segunda ejecución (F); `madelon` en torno a 27 GB.

- **Programas**: `tests/level2` (`README.md`). `run_a2de.sh` ejecuta la serie S2 con `protocol` (`XA2DE` sin hiperparámetros, `ADDITIVE` α = 1), con menos folds a la vez en los datasets cuyo modelo ocupa varios GiB, y anota el pico de memoria residente del proceso; `job_a2de.sh` es el trabajo de Slurm que compila y lo lanza; `compare.py` compara cada fold con el JSON de la segunda ejecución.
- **Biblioteca**: `4b55bdd` (el árbol de `main` en `c70d170`), compilada en Release dentro del trabajo, con GCC 14.3.0 de conda-forge.
- **Dónde**: **clúster WareWulf**, trabajo de Slurm **312480**, nodo n008 (partición `cpu-2023.1`), 56 CPU y 115.000 MB pedidos. Duración: 1 h 53 min 56 s. `MaxRSS` del trabajo: 30,2 GiB.
- **Datasets**: los 38 de S2, leídos de la copia del clúster. Los cuatro cuyo md5 se comparó con la copia local (`madelon`, `dna`, `mfeat-karhunen` y `kr-vs-kp`) son idénticos.
- Salida completa en `docs/actas/fase-3-nivel2.txt`.

| Comprobación | Cómo | Resultado |
|---|---|---|
| S2 de la segunda ejecución (F) | `XA2DE` con `ADDITIVE` α = 1, 5 semillas por 5 folds, frente a `scores_test` de los JSON de S2 | **950 de 950 folds idénticos**, diferencia máxima 0 en los 38 datasets. Ningún `FAILED` |
| Memoria de `madelon` | Pico de memoria residente (`VmHWM`) del proceso, con un fold a la vez | **27.288.692 kB = 26,0 GiB**. El estimador da 26,73 GiB para un dataset sintético de su tamaño |
| Otros picos | Lo mismo, con los folds a la vez que indica `run_a2de.sh` | `cnae-9` 28,2 GiB (2 folds), `indian-pines` 27,3 (2), `volkert` 27,1 (4), `usps` 22,9 (1), `scene` 22,2 (4), `mfeat-factors` 21,6 (2) |

Tiempos más largos, suma de los 25 folds: `cnae-9` 45 min, `volkert` 16 min, `usps` y `madelon` 9 min cada uno, `bioresponse` 6 min.

Antes de pasar la puerta al clúster se había ejecutado en la máquina de Linux (GCC 16.2.1) una parte, 34 de los 38 datasets: 850 de 850 folds idénticos. Entre las dos, la puerta se ha visto con dos compiladores.

## Observaciones

- **Prueba L (muchas variables)**: `cnae-9` (856 variables), `madelon` (500) e `indian-pines` dan los resultados de la segunda ejecución, sin `NaN`.
- **`XA2DE` ignora los pesos de `fit`**, igual que `XA1DE`. Ya era así en la 1.5.1 y queda escrito en las dos cabeceras.
- **El pico medido incluye todos los folds que corren a la vez** en el proceso: los límites de `run_a2de.sh` están puestos para que quepan en los 115.000 MB del trabajo.
- **Los picos de unos pocos kB** de la salida (`cardiotocography`, `spambase`, `phishing-websites`) no son una medida: son de datasets que terminan en menos de un segundo, y lo probable es que el proceso acabara antes de la primera lectura de `VmHWM`.
- **Diferencia constante de 7 aserciones** entre Linux y macOS en la suite, la misma en todos los pasos de la fase.
- El número de versión del proyecto sigue en 1.5.1 hasta la fase 7.

## Abierto

| | Qué | Quién |
|---|---|---|
| 1 | Fusionar el PR con esta acta y los programas de nivel 2 | Ricardo |
| 2 | Incidencias abiertas sin paso asignado en el plan: #61, #60, #49, #20 y #17 | Ricardo decide |
