# Acta de la fase 6 — Semilla de `order=rand`

Desarrollo de BayesNet 2.0.0 (plan: nota 26 de la vault, «Plan de desarrollo BayesNet 2.0.0», §5 fase 6; diseño en la nota 24 §9; hallazgo CC-05 de la auditoría).

- **Fecha**: 2026-12-20.
- **Estado**: **fase terminada**. El plan no le pone puerta de nivel 2: la serie S7 no se puede comparar con la segunda ejecución, porque el cambio es justo que deje de usar una única permutación.
- **Código de producción**: `bayesnet/utils/Fingerprint.h` (nuevo), `bayesnet/ensembles/Boost.{h,cc}`, y una línea en `BoostAODE.cc`, `BoostA2DE.cc`, `XBAODE.cc` y `XBA2DE.cc`.

## Commit probado y plataformas

| | Linux | macOS |
|---|---|---|
| Plataforma | x86-64, Fedora 44, GCC 16.2.1 (`make test`); clúster WareWulf, GCC 14.3.0 de conda-forge (sanitizadores) | arm64, macOS 27.2.1, Apple clang 21.0.0 |
| Commit | `342a847`, el del paso 6.2; `main` tras fusionarlo es `e2ec2f9` | `342a847` |
| Suite (`make test`) | `All tests passed (614939 assertions in 275 test cases)` | `All tests passed (614932 assertions in 275 test cases)` |
| ASan y UBSan (`make test-asan`) | Clúster, trabajo 312727: lo mismo, sin ningún informe, 33 min 3 s | No se ejecuta: las pruebas pesadas del Mac, al mínimo (decisión de Ricardo del 2026-12-19) |
| ThreadSanitizer (`make test-tsan`) | Clúster, trabajo 312728, con `tests/level2/tsan-libomp.supp`: lo mismo, sin ningún informe, 18 min 38 s | No se ejecuta |
| Estado | Ejecutado | Ejecutado, en una sesión de Claude Code abierta por Ricardo en el Mac |

## Resultado por paso

| Paso | PR | Verificación del plan | Resultado |
|---|---|---|---|
| 6.1 Huella del train | #105 (incidencia #103, `d58af2b`) | Mismo valor en macOS y Linux para los mismos datos; distinto al cambiar una instancia | `bayesnet::fingerprint`: FNV-1a de 64 bits sobre las dimensiones, `X` e `y`, byte a byte y en orden fijo; no `std::hash`. Los valores esperados de las pruebas vienen de otra implementación (Python): un caso a mano y los folds guardados de `iris`, `glass` y `spambase`. `[Fingerprint]` da `55 assertions in 3 test cases` en las dos plataformas, con los mismos valores. Cambia con un valor, una etiqueta, el orden de dos instancias, una instancia menos u otra forma. Las pruebas no compilaban antes |
| 6.2 Hiperparámetro `seed` | #108 (incidencia #107, `5841fb4` y `342a847`) | Error si falta con `order=rand` o si sobra con otro `order`. Misma semilla y mismos datos, misma permutación; folds distintos, permutaciones distintas. Semilla efectiva en `getNotes`. Red idéntica con los demás valores de `order`; la semilla 271 de `convergence` no cambia | Todo ello, en los cuatro conjuntos (`BoostAODE`, `BoostA2DE`, `XBAODE`, `XBA2DE`). Se baraja con `randomOrderSeed(seed, fingerprint)`, y la huella es la de los datos que recibe `fit`, antes de la partición de validación de `convergence`. La nota es `Random order: seed <seed>, fingerprint of the training data <16 dígitos hexadecimales>, shuffled with <número>`. Una llamada rechazada no cambia ni el orden ni la semilla. `[Seed]`: `149 assertions in 5 test cases` en las dos plataformas. Las pruebas no compilaban antes |

## Diferencias de la red de regresión

Las previstas en la línea R4 del registro (§6 del plan), y ninguna más:

| Registro | Qué cambia | Cómo se recupera |
|---|---|---|
| R4 | `order=rand` exige `seed` y baraja distinto en cada conjunto de entrenamiento. La variante `order_rand` de la red pasa a ser `{"order": "rand", "seed": 1}` en los cuatro modelos. Aciertos sobre el train, semilla 173 de la 1.5.1 → semilla 1: `BoostAODE` y `XBAODE` (diabetes) 654 → 660; `BoostA2DE` (glass) 179 → 178; `XBA2DE` (glass) 176 → 177. Las notas ganan la línea de la semilla | No se recupera: la semilla fija 173 desaparece, y `seed: 173` no da su orden |

- Regeneradas en un commit propio (`342a847`), con `GOLDEN_MODEL` en Linux. **El resto de las entradas de esos cuatro ficheros sale idéntico.**
- **En macOS pasan contra los valores de Linux**, sin fichero propio de la plataforma: la discretización de `glass` y `diabetes` que hacen las pruebas, la huella y la permutación coinciden en las dos máquinas.
- Cuatro valores esperados de `TestXBA2DE.cc`, `TestXBAODE.cc`, `TestBoostA2DE.cc` y `TestBoostAODE.cc` (el acierto con `order=rand`) cambian por lo mismo.

## Corregido de paso

Las notas de los conjuntos de *boosting* se acumulaban de un ajuste al siguiente: un modelo ajustado dos veces daba las notas de los dos ajustes. `Boost` empieza ahora cada ajuste sin notas y con el estado `NORMAL`. Hacía falta para que la nota de la semilla no saliera duplicada. No tenía incidencia; va en el PR #108 y en el `CHANGELOG`.

## Pruebas de nivel 2

La fase no tiene puerta de nivel 2 en el plan.

- `tests/level2/run_boosting.sh` deja de ejecutar S7: con `seed` obligatorio y una permutación por conjunto de entrenamiento, la S7 de la segunda ejecución no se puede reproducir, y no debe.
- Las demás series de *boosting* (S3 a S6 y S8) no usan `order=rand` y la fase no las toca; se repiten enteras en el paso 7.5, sobre el commit candidato.

## Observaciones

- **La semilla que baraja es de 32 bits**, la que toma `std::mt19937`: los 64 bits de la combinación se pliegan. `seed` admite enteros de hasta 64 bits.
- **Dos conjuntos de entrenamiento con los mismos datos en otro orden tienen huellas distintas**, y por tanto permutaciones distintas. Es lo buscado: la huella identifica lo que recibe `fit`, no el contenido como conjunto.
- **La huella está disponible** para quien la quiera (`bayesnet::fingerprint`), pero nada más la usa.
- **La semilla de S7 para la tercera ejecución** la fija la enmienda 4 del experimento, no la biblioteca.
- El número de versión del proyecto sigue en 1.5.1 hasta la fase 7.

## Abierto

| | Qué | Quién |
|---|---|---|
| 1 | Fusionar el PR con esta acta | Ricardo |
| 2 | Fijar en la enmienda 4 el valor de `seed` de S7 (nota 25) | Ricardo |
