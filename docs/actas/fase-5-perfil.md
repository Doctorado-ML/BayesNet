# Paso 5.1 — Perfil de `XBA2DE`

Desarrollo de BayesNet 2.0.0 (plan: nota 26 de la vault, §5 fase 5). El paso mide dónde se va el tiempo de `XBA2DE` y decide si los pasos 5.2 (`XSp2de` guarda logaritmos) y 5.3 (una sola tabla en lugar de conteos y probabilidades) merecen la pena.

- **Fecha**: 2026-12-19.
- **Conclusión**: la hipótesis del plan se confirma. **Entre el 56 % y el 90 % del tiempo de `XBA2DE` se va en el ranking de pares** (`Metrics::SelectKPairs`: entropías condicionadas con `torch::bincount`), y casi todo lo demás en la maquinaria de libtorch que ese ranking mueve. **`XSp2de` entero (ajuste y predicción) no llega al 1 %.**
- **Decisión** (Ricardo, 2026-12-19, a propuesta de Claude): **los pasos 5.2 y 5.3 se retiran**, y el coste del ranking de pares queda en la incidencia #106, para después de la 2.0.0.

## Cómo se ha medido

- **Programa**: `build_Level2/protocol` (`tests/level2`), que repite el protocolo del experimento: 5 semillas por 5 folds, discretización `pkilog` en cada fold. Serie S4: `XBA2DE` sin hiperparámetros, `ADDITIVE` α = 1.
- **Biblioteca**: `main` en `28bb93b`, compilada en Release (`-Ofast`).
- **Máquina**: la de Linux, AMD Ryzen 9 7950X3D, GCC 16.2.1. Un fold a la vez.
- **Perfil**: `perf record -e cpu-clock:u -F 499`, 150 segundos por dataset, los cuatro a la vez. Muestrea todos los hilos del proceso, solo en espacio de usuario (la máquina no permite más), y sin pila de llamadas: el reparto es por función, no por quién la llama.
- **Datasets**: cuatro formas distintas del problema.

| Dataset | Variables | Instancias | Modelos por fold (T) | Tiempo de ajuste por fold en la segunda ejecución | Folds que caben en 150 s |
|---|---|---|---|---|---|
| `optdigits` | 64 | 5.620 | 77,3 | 19,5 s | Unos 7 |
| `cnae-9` | 856 | 1.080 | 12,6 | 50,7 s | Unos 3 |
| `bioresponse` | 419 | 3.434 | 61,4 | 149,8 s | Menos de 1 |
| `dota2` | 116 | 102.944 | 40,0 | 273,5 s | Menos de 1 |

## Resultado

Porcentaje de las muestras (unas 60.000 a 74.000 por dataset), agrupadas por función:

| Dataset | Ranking de pares | `XSp2de` | `XBA2DE`, `Boost`, `Ensemble` | Resto |
|---|---|---|---|---|
| `optdigits` | 58,0 % | 0,8 % | 0,0 % | 41,1 % |
| `cnae-9` | 55,7 % | 0,1 % | 0,0 % | 44,0 % |
| `bioresponse` | 83,1 % | 0,1 % | 0,0 % | 16,4 % |
| `dota2` | 90,5 % | 0,8 % | 0,0 % | 8,3 % |

- **Ranking de pares**: las dos sobrecargas de `Metrics::conditionalEntropy`, `_bincount_cpu_template` de libtorch y los `max`/`min` que `bincount` hace sobre el tensor.
- **Resto**: casi todo es libtorch, `libc10` y el asignador de memoria (`OperatorEntry::lookup`, `TensorImpl`, `_empty_generic`, `malloc`, `free`): el coste de crear y despachar tensores pequeños. No hay pila de llamadas para atribuirlo con certeza, pero quien crea tensores a ese ritmo en `XBA2DE` es el propio ranking; `XSp2de` trabaja con vectores.
- **`XSp2de`**: en `optdigits`, donde la muestra cubre folds enteros, `predict_proba` 0,33 % + 0,08 %, `addSample` 0,21 %, `computeProbabilities` 0,09 %, `trainModel` 0,09 %.

Las doce funciones más caras de cada dataset:

```

== optdigits ==
    51.08%  protocol               [.] bayesnet::Metrics::conditionalEntropy(at::Tensor const&, at::Tensor const&, at::Tensor const&, at::Tensor const
     3.71%  libtorch_cpu.so        [.] at::Tensor at::native::(anonymous namespace)::_bincount_cpu_template<int, double>(at::Tensor const&, at::Tensor
     2.23%  protocol               [.] bayesnet::Metrics::conditionalEntropy(at::Tensor const&, at::Tensor const&, at::Tensor const&)
     2.10%  libc10.so              [.] c10::SymInt::maybe_as_int() const
     1.39%  libc.so.6              [.] _int_malloc
     1.32%  libstdc++.so.6.0.36    [.] std::_Rb_tree_insert_and_rebalance(bool, std::_Rb_tree_node_base*, std::_Rb_tree_node_base*, std::_Rb_tree_node
     1.18%  libc.so.6              [.] cfree@GLIBC_2.2.5
     1.17%  libtorch_cpu.so        [.] c10::impl::OperatorEntry::lookup(c10::DispatchKeySet) const
     1.17%  libtorch_cpu.so        [.] at::native::copy_impl(at::Tensor&, at::Tensor const&, bool)
     1.14%  libc.so.6              [.] __memmove_avx512_unaligned_erms
     1.07%  libc.so.6              [.] malloc
     0.90%  libm.so.6              [.] __ieee754_log_fma

== cnae-9 ==
    27.95%  protocol               [.] bayesnet::Metrics::conditionalEntropy(at::Tensor const&, at::Tensor const&, at::Tensor const&, at::Tensor const
    11.64%  libtorch_cpu.so        [.] at::Tensor at::native::(anonymous namespace)::_bincount_cpu_template<int, double>(at::Tensor const&, at::Tensor
    10.31%  protocol               [.] bayesnet::Metrics::conditionalEntropy(at::Tensor const&, at::Tensor const&, at::Tensor const&)
     3.32%  libtorch_cpu.so        [.] c10::impl::OperatorEntry::lookup(c10::DispatchKeySet) const
     2.94%  libtorch_cpu.so        [.] at::native::(anonymous namespace)::max_all_kernel_impl(at::Tensor&, at::Tensor const&)
     2.62%  libtorch_cpu.so        [.] at::native::(anonymous namespace)::min_all_kernel_impl(at::Tensor&, at::Tensor const&)
     1.67%  libc.so.6              [.] malloc
     1.56%  libtorch_cpu.so        [.] at::TensorBase at::detail::_empty_generic<long>(c10::ArrayRef<long>, c10::Allocator*, c10::DispatchKeySet, c10:
     1.38%  libc.so.6              [.] cfree@GLIBC_2.2.5
     1.23%  ld-linux-x86-64.so.2   [.] __tls_get_addr
     1.04%  libc10.so              [.] c10::TensorImpl::TensorImpl(c10::Storage&&, c10::DispatchKeySet, caffe2::TypeMeta, std::optional<c10::Device>)
     0.74%  libtorch_cpu.so        [.] at::native::DispatchStubImpl::try_get_call_ptr(c10::DeviceType, void*, void*, void*)

== bioresponse ==
    62.13%  protocol               [.] bayesnet::Metrics::conditionalEntropy(at::Tensor const&, at::Tensor const&, at::Tensor const&, at::Tensor const
    10.54%  libtorch_cpu.so        [.] at::Tensor at::native::(anonymous namespace)::_bincount_cpu_template<int, double>(at::Tensor const&, at::Tensor
     7.13%  protocol               [.] bayesnet::Metrics::conditionalEntropy(at::Tensor const&, at::Tensor const&, at::Tensor const&)
     1.84%  libtorch_cpu.so        [.] at::native::(anonymous namespace)::max_all_kernel_impl(at::Tensor&, at::Tensor const&)
     1.37%  libtorch_cpu.so        [.] at::native::(anonymous namespace)::min_all_kernel_impl(at::Tensor&, at::Tensor const&)
     1.13%  libtorch_cpu.so        [.] c10::impl::OperatorEntry::lookup(c10::DispatchKeySet) const
     0.76%  libc.so.6              [.] malloc
     0.56%  libc.so.6              [.] cfree@GLIBC_2.2.5
     0.52%  libtorch_cpu.so        [.] at::TensorBase at::detail::_empty_generic<long>(c10::ArrayRef<long>, c10::Allocator*, c10::DispatchKeySet, c10:
     0.45%  libm.so.6              [.] __ieee754_log_fma
     0.41%  libstdc++.so.6.0.36    [.] std::_Rb_tree_insert_and_rebalance(bool, std::_Rb_tree_node_base*, std::_Rb_tree_node_base*, std::_Rb_tree_node
     0.34%  libc10.so              [.] c10::TensorImpl::TensorImpl(c10::Storage&&, c10::DispatchKeySet, caffe2::TypeMeta, std::optional<c10::Device>)

== dota2 ==
    55.96%  protocol               [.] bayesnet::Metrics::conditionalEntropy(at::Tensor const&, at::Tensor const&, at::Tensor const&, at::Tensor const
    17.42%  libtorch_cpu.so        [.] at::Tensor at::native::(anonymous namespace)::_bincount_cpu_template<int, double>(at::Tensor const&, at::Tensor
    14.33%  protocol               [.] bayesnet::Metrics::conditionalEntropy(at::Tensor const&, at::Tensor const&, at::Tensor const&)
     1.82%  libtorch_cpu.so        [.] at::native::(anonymous namespace)::max_all_kernel_impl(at::Tensor&, at::Tensor const&)
     0.98%  libtorch_cpu.so        [.] at::native::(anonymous namespace)::min_all_kernel_impl(at::Tensor&, at::Tensor const&)
     0.45%  libc.so.6              [.] __memmove_avx512_unaligned_erms
     0.44%  libtorch_cpu.so        [.] void c10::function_ref<void (char**, long const*, long, long)>::callback_fn<at::native::(anonymous namespace)::
     0.42%  protocol               [.] bayesnet::XSp2de::addSample(std::vector<int, std::allocator<int> > const&, double)
     0.37%  libc10.so              [.] c10::SymInt::maybe_as_int() const
     0.29%  libtorch_cpu.so        [.] at::native::copy_impl(at::Tensor&, at::Tensor const&, bool)
     0.26%  libtorch_cpu.so        [.] c10::impl::OperatorEntry::lookup(c10::DispatchKeySet) const
     0.26%  protocol               [.] bayesnet::XSp2de::trainModel(at::Tensor const&, bayesnet::Smoothing const&)
```

### Límites de la medida

- En `bioresponse` y `dota2` los 150 segundos no completan un fold: la muestra es sobre todo del principio del ajuste. En `optdigits` y `cnae-9` cubre varios folds enteros, con su predicción, y el reparto es el mismo.
- El ranking se repite en cada ronda de *boosting* (`SelectKPairs` dentro del bucle), sobre todos los pares de variables: por eso domina también en los folds completos.
- Es un perfil de tiempo. No se ha medido memoria.

## Qué ganarían los pasos 5.2 y 5.3

| Paso | Qué cambia | Qué ganaría | Riesgo |
|---|---|---|---|
| 5.2 Logaritmos | `XSp2de` guardaría logaritmos. Hoy ya predice sumando logaritmos (`std::log` de cada probabilidad guardada, y `log-sum-exp` al normalizar): no hay desbordamiento que corregir, solo llamadas a `std::log` que ahorrar | Una parte del 0,4 % del tiempo que hoy es la predicción de `XSp2de` | Mueve el último bit de las probabilidades de cada modelo. De ellas salen los α_t y, con ellos, la secuencia de pares y el número de modelos: la puerta exige que S3–S8 salgan idénticas, y si no salen, hay que repetir esas series |
| 5.3 Normalización en el sitio | Una tabla en lugar de dos durante el ajuste | Nada en tiempo. En memoria, el pico de **un** modelo mientras se ajusta; el conjunto guarda T modelos ya ajustados y solo uno está en ajuste a la vez | El mismo |

Ninguno de los dos toca el sitio donde está el tiempo.

## Dónde está el tiempo, y qué se propone

El coste está en `Metrics::SelectKPairs` y en las funciones que usa (`bayesnet/utils/BayesMetrics.cc`): para cada par de variables calcula entropías condicionadas con tensores de libtorch, y lo hace en cada ronda.

Mejorarlo queda **fuera de la 2.0.0**, por la misma razón que desaconseja el 5.2: cualquier cambio en cómo se suman esas entropías puede mover el último bit de la información mutua, cambiar un desempate del ranking y, con él, la secuencia de pares de S3–S8. Queda en la incidencia #106, para después de la 2.0.0, con este perfil como punto de partida.

## Decisión

Tomada por Ricardo el 2026-12-19, a propuesta de Claude:

| | Qué |
|---|---|
| 1 | Los pasos 5.2 (logaritmos en `XSp2de`) y 5.3 (normalización en el sitio) **se retiran** de la 2.0.0 |
| 2 | El coste del ranking de pares queda en la incidencia #106, para después de la 2.0.0 |

Con ello la fase 5 termina aquí: `XSp2de` y `XBA2DE` no cambian en la fase, y su puerta de nivel 2 (una muestra de folds de S3–S8 idéntica a la segunda ejecución) no tiene nada nuevo que comprobar. Esas series se repiten enteras en el paso 7.5, sobre el commit candidato. Este informe hace de acta de la fase.
