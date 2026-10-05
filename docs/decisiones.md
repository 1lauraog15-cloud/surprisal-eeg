# Registro de decisiones

## D1 — Corpus de entrenamiento de IDyOMpy para las melodías de Bach (2026-10-05)

### Decisión
- **Corpus principal (modelo de largo plazo, LTM):** `IDyOMpy/dataset/largeWestern/` (953 melodías).
- **Análisis de sensibilidad:** `IDyOMpy/dataset/largeWestern_wt_bach/` (772 melodías, el mismo corpus sin los corales de Bach).
- **Estímulos a evaluar (`-s`):** las 10 MIDI de Di Liberto et al. (2020). Por ahora, `IDyOMpy/stimuli/eLife/audio1–10.mid`. Pendiente: comprobar que son idénticas a las de Dryad (ver "Pendiente").

### Qué dice cada fuente
| Fuente | Qué dice del corpus | Estado |
|---|---|---|
| Di Liberto et al. 2020, *eLife* 9:e51784, Métodos ("IDyOM") | Dice *"a large corpus of Western music that did not include the stimuli"*, sin nombrar el corpus. IDyOM "unbounded" (órdenes hasta la longitud de la pieza), con LTM y STM combinados, y viewpoints de altura y onset | Leído (texto completo en Europe PMC, PMC7053998) |
| Marion et al. 2025, *J. Neurosci. Methods* 415:110347 (IDyOMpy), §3.3 y Fig. 5 | Repiten el análisis de Di Liberto 2020 con IDyOM Lisp y con IDyOMpy, ambos *"trained on the same large Western database"*, y no encuentran diferencias significativas en la predicción del EEG. Los corpus salen de KernScores/ESAC | Leído (PDF del autor) |
| Repo IDyOMpy (commit `64e006c`) | `largeWestern/` = 181 corales de Bach + 152 `nova` + 213 `kinder` + 119 `jugoslav` + 104 `oesterrh` + 93 `schweiz` + 91 `elsass`. `largeWestern_wt_bach/` contiene las mismas 772 canciones populares (idénticas byte a byte), sin los corales | Verificado |

**No verificado:** ni el artículo ni el repo dicen explícitamente que `largeWestern/` sea *el mismo* corpus que usaron Di Liberto 2020 o Marion 2025. Lo deduzco del nombre y del contexto: es el único corpus "Western" grande del repo, y el repo incluye los estímulos de eLife. Para confirmarlo habría que preguntar a los autores (G. Marion / G. Di Liberto).

Además, de memoria y sin comprobar: los 152 `nova` coinciden con el número de canciones de Nova Scotia (Canadá) del corpus clásico de Pearce (2005), y los corales llegan hasta el n.º 185 (aquí faltan los n.º 19, 38, 96 y 101).

### Por qué este corpus
1. **Comparabilidad.** Es el corpus más cercano al de la replicación publicada con IDyOMpy (Marion et al. 2025), y eso permite comparar con su resultado de EEG.
2. **Sin leakage.** Los estímulos son movimientos de partitas para violín y flauta, no corales. Lo comprobé buscando el fragmento de intervalos más largo que cada estímulo comparte con cualquier pieza del corpus: el máximo está entre 7 y 11 intervalos, en piezas de 300 a 1600 notas. Como control, contra un corpus sin relación (música de Shanxi, China) el máximo está entre 6 y 9. Son patrones genéricos (escalas, arpegios), no copias.
3. **Sensibilidad.** Incluir los corales mete estadística del *mismo compositor* (aunque de otro género). Por eso también entrenaré sin ellos (`largeWestern_wt_bach`). Si el resultado de EEG cambia mucho entre los dos corpus, lo contaré.

### Parámetros relacionados (a decidir en la Semana 2)
- Viewpoints: `pitch,length` (por defecto). Equivalen a altura + onset del artículo.
- Orden máximo: IDyOMpy usa `-m 20` por defecto, pero el artículo usó IDyOM "unbounded". Hay que probar un `-m` mayor y ver si cambia algo.
- Combinación de órdenes: IDyOMpy usa por defecto una mezcla ponderada por entropía. `-o 1` usa el PPM (método C) de la versión Lisp.
- Cuantización: `-q 24` (por defecto).

### Fidelidad de IDyOMpy respecto a IDyOM Lisp (aún sin comprobar)
- Marion et al. 2025 publican: correlación de la sorpresa (IC) nota a nota entre Lisp e IDyOMpy de r = 0.7 en corales de Bach; de la entropía, r = 0.31; y ninguna diferencia significativa al predecir el EEG.
- Un preprint posterior (GraphIDyOM, arXiv:2607.25787) dice que IDyOMpy se desvía más de Lisp que su propia implementación. Solo he visto un resumen: **no lo he leído**.
- Conclusión: IDyOMpy **no** es una réplica exacta de IDyOM Lisp. En la charla hablaré de "IDyOMpy", no de "IDyOM", salvo que compare las dos versiones directamente.

### Notas para la Semana 1
- `audio1.mid` y `audio3.mid` tienen momentos con 2 notas sonando a la vez (probablemente solapes de legato). Hay que revisarlo, porque IDyOM asume melodías monofónicas.
- `pretty_midi` avisa de que hay eventos de tempo en pistas que no son la primera, así que los tiempos que calcula podrían estar mal. Para alinear con el EEG usaré los vectores de onsets de `dataStim.mat`, que ya están a 64 Hz, y los compararé con lo que salga de las MIDI.

### Pendiente
- Descargar `diliBach_midi_4dryad.zip` (Dryad) y comprobar que sus MIDI son idénticas a `stimuli/eLife/`.
