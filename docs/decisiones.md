# Registro de decisiones

## D1 — Corpus de entrenamiento de IDyOMpy para las melodías de Bach

### Decisión
- **Corpus principal (modelo de largo plazo, LTM):** `IDyOMpy/dataset/largeWestern/` (953 melodías).
- **Análisis de sensibilidad:** `IDyOMpy/dataset/largeWestern_wt_bach/` (772 melodías, el mismo corpus sin los corales de Bach).
- **Estímulos a evaluar (`-s`):** las 10 MIDI **de Dryad** (`data/raw/midi/`), **no** las de `IDyOMpy/stimuli/eLife/`. Ver D2.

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


## D2 — Qué MIDI usar como estímulos: las de Dryad

`src/prepare_data.py` compara las MIDI de Dryad con las que trae IDyOMpy. Resultado: 8 son idénticas y **2 no**.

| Pieza | Diferencia (Dryad → IDyOMpy) | Contra los onsets del experimento (`dataStim.mat`, `stim.data{2,·}`) |
|---|---|---|
| `audio9` | 338 → 336 notas: 3 alturas cambiadas y varias notas que faltan (en torno a los segundos 25, 58 y 76) | Dryad encaja **perfectamente** (0 notas sin pareja, con ±20 ms de margen). IDyOMpy: 2 notas de la MIDI sin pareja en el experimento y 4 del experimento sin pareja en la MIDI |
| `audio2` | 891 → 888 notas: a IDyOMpy le faltan 3 notas hacia el segundo 58; además el archivo está reescrito (1 pista en vez de 17) | **Ninguna de las dos encaja bien** (unas 72 notas sin pareja en ambas), así que no sirve para elegir |

**Decisión:** uso las MIDI de Dryad. Dryad las presenta como *"the original MIDI files used for the experiment"*, y en `audio9` lo confirman los datos.

**Pendiente (Semana 1):**
- `audio2`: averiguar por qué no encaja (¿deriva de tempo? ¿los 17 pistas con `smpte_offset` y cambios de tempo?).
- Entre el tiempo 0 de cada MIDI y el inicio del estímulo hay un desfase distinto en cada pieza: unos −0,16 s en `audio1`, −0,91 s en `audio2` y −2,23 s en `audio9` (medido con los onsets). Para alinear con el EEG hay que estimarlo pieza a pieza o usar directamente los vectores de onsets de `dataStim.mat`.

## D3 — Alineamiento MIDI ↔ estímulo

`src/align_midi.py` empareja las alturas de cada MIDI con la lista de notas del experimento (`stim.data{3,·}`: la altura MIDI en la muestra de inicio, a 64 Hz). Después ajusta `t_estímulo = a·t_midi + b`. Resultados en `results/midi_alignment.csv`:

- **Tempo:** a = 1,0000 en 9 piezas y 0,9998 en `audio4`. No hay cambio de tempo.
- **Desfase:** b va de −0,004 s (`audio3`, `audio6`) a −2,73 s (`audio8`). En `audio2` es −1,50 s; la estimación anterior (−0,91 s, en D2) era un error de mi método aproximado.
- **Error del ajuste:** mediana de 0–4 ms (menos de una muestra a 64 Hz, que dura 15,6 ms). El máximo es de 31 ms, en 2 notas de `audio7`.
- **Notas sin pareja:** 7 de 7.839. `audio2`: 4, en una frase repetida (segundos ~16,5 y ~56,1 del estímulo), donde la MIDI tiene si→la y el experimento una sola nota, si. `audio5`: la primera nota. `audio7`: 2 notas atípicas.

**Decisión:** para los regresores de surprisal se usan **todas** las notas de la MIDI, colocadas con el ajuste lineal (IDyOMpy necesita la secuencia completa como contexto). La columna `matched` de `data/derived/notes/audioK.csv` marca las 7 notas dudosas.
**Queda resuelto** el pendiente de D2 sobre `audio2`: con el desfase correcto encaja igual que las demás piezas.

## D4 — Cómo se ejecuta IDyOMpy: MIDI sin solapes, un viewpoint cada vez y un parche

**1. MIDI sin solapes (`src/make_mono_midi.py` → `data/derived/midi_mono/`).** IDyOMpy descarta **en silencio** cualquier MIDI en la que una nota termine después de que empiece la siguiente (`myMidi.getRepresentationFromNotes` lanza un error que `data.parse` cuenta como "archivo saltado"). Con las MIDI de Dryad pasaba en `audio2` (2 solapes de 1 tick) y `audio9` (3 solapes de 59 ticks): son ligados, no acordes. Probablemente por eso las versiones de `IDyOMpy/stimuli/eLife/` de esas dos piezas están editadas (y cambian notas, ver D2).
**Solución:** adelantar el final de la nota que se solapa hasta el inicio de la siguiente. **Comprobado:** IDyOMpy lee las 10 piezas, con alturas, intervalos entre inicios y silencio inicial idénticos a los de las MIDI originales.

**2. Un viewpoint cada vez.** Con `-v pitch,length`, IDyOMpy **multiplica** las probabilidades de altura e intervalo y devuelve un único IC por nota. Di Liberto et al. (2020) usan 4 rasgos separados (sorpresa y entropía de altura y de momento de inicio). Por eso se ejecuta por separado con `-v pitch` y `-v length` (`src/run_idyompy.sh`). En IDyOMpy, `length` es el **intervalo entre el inicio de una nota y el de la siguiente** (en 1/24 de pulso), y su probabilidad se asigna a la nota en la que ese intervalo se completa.

**3. Parche local a IDyOMpy (`patches/idyompy_reset_p2.patch`).** En `idyom.getLikelihoodfromFileSimplifiedEntropies`, la variable `p2` (probabilidad del modelo de corto plazo) no se reinicia en cada nota:
- con `-v length` el programa se rompe en la primera nota (`UnboundLocalError`);
- con `-v pitch,length` no se rompe, pero la primera nota del ritmo usa un `p2` sobrante de la altura.

El parche añade una línea (`p2, e2 = None, None` al principio de cada nota): sin contexto, se usa solo el modelo de largo plazo. Con `-v pitch` el resultado no cambia (comprobado: ver más abajo). Hay que aplicarlo tras clonar IDyOMpy: `cd IDyOMpy && git apply ../patches/idyompy_reset_p2.patch`.

**4. Otras diferencias con IDyOM Lisp (no las cambiamos, pero hay que contarlas):**
- Al entrenar, IDyOMpy **aumenta los datos**: transpone cada melodía de −6 a +5 semitonos y añade versiones al doble/mitad de velocidad (`data.augmentData`).
- Si un contexto no se ha visto nunca, usa p = 1/30 y entropía = 4,9 bits (valores fijos en el código).
- Encuentra 6 melodías duplicadas en `largeWestern` y las ignora.

## D5 — Notas con probabilidad cero en IDyOMpy

IDyOMpy no reserva probabilidad para símbolos que no aparecen en el entrenamiento: les asigna p = 0, y el IC sale ≈ 52 bits (−log2 del épsilon numérico). En B1 pasa en **3 de 7.839 notas** (igual con los dos corpus):
- altura: `audio1` nota 1021 (MIDI 93) y `audio3` nota 280 (MIDI 92). El corpus `largeWestern` va de 47 a 86, es decir, de 41 a 91 con la transposición de ±6 del aumento de datos;
- intervalo entre inicios: `audio1` nota 295 (un intervalo que no aparece en el corpus).

**Decisión (para B2):** recortar el IC de esas notas al máximo del resto de notas de esa ejecución (unos 10–14 bits). Si no, un solo valor de 52 bits dominaría la escala del regresor. IDyOM Lisp no tiene este problema, porque su método (PPM) reserva probabilidad para lo no visto. Es otra diferencia entre implementaciones.

## D6 — Exclusiones: ninguna; el sujeto 2 como comprobación

**El sujeto 2** es el único cuyo TRF base no supera el azar (A4: r = 0,003–0,007; p = 0,06–0,26 según el modelo). Di Liberto et al. (2020) también tienen un sujeto sin seguimiento significativo, pero es el **S20**, no el S2 (no sé si su numeración coincide con la de los archivos).

Comprobaciones hechas:
- **Mastoides** (`src/qc_mastoids.py`, `results/qc_mastoids.csv`): las del sujeto 2 son normales (amplitud 1,11 y 1,14 × la del cuero cabelludo; correlación entre ellas 0,73; ningún trial marcado). En los 20 sujetos van de 1,0 a 1,6 × y de 0,60 a 0,91.
- **TRF con retardos de −1 a +1 s:** en los sujetos 1 y 16 la potencia del TRF se concentra en 170–220 ms (proporción de potencia fuera/dentro de 0–350 ms: 0,23–0,25). En el sujeto 2 el TRF es casi plano (proporción 0,69) y su máximo cae en retardos negativos (−46 a −78 ms), lo que es fisiológicamente imposible.
- **Sin resolver:** puede ser un sujeto con muy poco seguimiento o un problema de sincronización del EEG que varía entre trials. **No verificado.**

**Decisión:** el análisis principal usa **los 20 sujetos** (sin exclusiones a posteriori). Se dará también el resultado **sin el sujeto 2** como comprobación. Las comparaciones de B3 son dentro de cada sujeto, así que un sujeto sin señal añade ruido pero no sesgo.

**Mastoides dudosas:** 7 de 600 trials (sujetos 4 ×3, 11, 13, 14, 20) tienen correlación entre mastoides < 0,5 o amplitud > 3 ×. Se mantienen: son pocos y ninguno es extremo.

## D7 — Regresores de surprisal (B2) y diseño de la comparación (B3), fijados antes de ver los resultados

**Regresores (B2, `src/features.py`):** 4 trenes de impulsos a 64 Hz, como los rasgos M de Di Liberto et al. (2020): S_p y H_p (sorpresa y entropía de la altura), S_o y H_o (sorpresa y entropía del momento de inicio). Cada impulso va en la muestra de la nota y su altura es el valor de IDyOMpy (`largeWestern`, `-m 20`).
- **Tiempo:** la muestra del ajuste lineal (D3) se pega al onset más cercano de `dataStim.mat` si está a ≤ 1 muestra. Así 7.812 de 7.839 notas coinciden exactamente con el regresor de onsets y las 27 restantes conservan la muestra del ajuste. No hay dos notas en la misma muestra. Motivo: si los impulsos melódicos estuvieran desplazados respecto a los onsets, podrían mejorar la predicción solo por corregir ese desfase.
- **Escala:** cada rasgo se divide por su desviación típica global. Las notas con p = 0 se recortan (D5: 2 de altura, 1 de inicio). La primera nota de cada pieza tiene S_o = H_o = 0 (todavía no hay intervalo).
- **Descripción por nota:** S_p media 2,89 bits (DT 2,06); H_p 1,92; S_o 0,50 (mediana 0,17: el ritmo es casi siempre predecible); H_o 0,49. Correlaciones: S_p–H_p 0,62, S_o–H_o 0,42, entre altura e inicio ≤ 0,26.
- **Sensibilidad al corpus (D1):** con y sin corales de Bach, los valores por nota correlacionan r ≥ 0,995. Se espera que el análisis de sensibilidad dé prácticamente lo mismo.

**Diseño de B3 (`src/run_trf_surprisal.py`):**
- **Comparación principal:** AO (envolvente + derivada + onsets) frente a AO+M (AO + las 4 medidas melódicas). Medida: ΔR = diferencia de r, media de 64 canales y de las 10 piezas de test. Validación anidada dejando fuera piezas, igual que en A4.
- **Control por permutación:** 100 versiones de AO+M con los valores melódicos **barajados entre las notas de cada pieza** (las 4 medidas juntas; los tiempos no cambian), las mismas en todos los sujetos. Separa "los valores del surprisal importan" de "tener más impulsos por nota ayuda". p de grupo = (1 + nº de permutaciones con ΔR medio ≥ real) / 101.
- **Secundarias:** O vs O+M (la pregunta 1 tal como está escrita: frente a los onsets solos); AO+Mp y AO+Mo (solo altura o solo inicio); AO+M con el corpus sin corales; la principal sin el sujeto 2 (D6). Wilcoxon unilateral (ΔR > 0) entre sujetos.
- **Limitación conocida:** un solo λ para todos los rasgos (como el mTRF Toolbox del artículo). Con rasgos de distinta utilidad, una regularización por bloques (*banded ridge*) podría favorecer al modelo grande. No se usa en el análisis principal.
- **Prueba con el sujeto 1:** AO de B3 reproduce exactamente la r de A4 (0,10561).

## D8 — Resultados de B3/B4: pregunta 1

Medida: ΔR = diferencia de r (media de 64 canales y de las piezas o trials de test). d = d_z (media/DT de las diferencias entre sujetos). n = 20.

**Comparación principal (fijada en D7): AO → AO+M, validación por piezas.**
- ΔR medio +0,0002 (mediana +0,0000); mejora en 10/20; Wilcoxon p = 0,35; d = 0,10. **El surprisal no mejora la predicción de forma neta.**
- **Control con valores barajados:** AO+M real supera a AO+M barajado (ΔR medio +0,0023; d = 1,05; Wilcoxon p = 2·10⁻⁴; 16/20). p de grupo por permutación = 0,010, el mínimo posible con 100 permutaciones. Por sujeto: 14/20 con p ≤ 0,05. Añadir 4 rasgos barajados **cuesta** −0,0021 de r (un solo λ para todos los rasgos). **Los valores sí contienen información, pero no compensan su coste.**
- **Por partes:** solo altura (AO+Mp): +0,0008, 12/20, p = 0,012, d = 0,60. Solo inicio (AO+Mo): −0,0008, 4/20, p = 1,0, d = −0,55. El ritmo de estas piezas es casi constante (mediana de S_o = 0,17 bits), así que la sorpresa de inicio añade sobre todo ruido.
- **Frente a solo onsets (O → O+M):** +0,0016, 13/20, p = 0,045, d = 0,37. Nominal; no sobrevive a una corrección por las 4 comparaciones secundarias.
- **Sensibilidad:** sin corales en el entrenamiento, igual (+0,0001; 11/20; p = 0,34). Sin el sujeto 2, igual. Topografía de la ganancia: máxima en T8, C1, C6, FC2, C3; pérdidas en AF7, Fp1, Fpz (zona de artefactos oculares).

**Réplica del diseño del artículo (`src/run_trf_cv_scheme.py`, `results/b3_cv_scheme.csv`):**

| Comparación | Validación por trial (artículo) | Validación por pieza (nuestra) |
|---|---|---|
| A → A+M (comparación del artículo) | +0,0050; 19/20; d = **1,64** | +0,0036; 18/20; d = 1,23 |
| A → A+O (solo onsets, sin surprisal) | +0,0060; 20/20; d = 2,27 | +0,0050; 19/20; d = 2,02 |
| A+O → A+O+M | +0,0009; 13/20; p = 0,02; d = 0,60 | +0,0000; 10/20; p = 0,35; d = 0,10 |
| A+O → A+M (M en lugar de onsets) | −0,0002; 10/20; d = −0,09 | −0,0008; 8/20; d = −0,33 |

(medianas de ΔR; sujetos con ΔR > 0)

**Lectura:**
1. **Con el diseño del artículo reproducimos su efecto:** d = 1,64, el mismo valor que publican (r_AM > r_A, d = 1,64).
2. **Ese efecto se explica casi entero por el momento de las notas.** Los rasgos M son impulsos en cada nota, y la línea base A del artículo no tiene onsets. Un simple regresor de onsets da una mejora mayor que M, y M no mejora a un modelo que ya tiene onsets.
3. **La validación por trial infla los efectos del surprisal** (A+O → A+O+M: d = 0,10 por pieza frente a 0,60 por trial). La diferencia de r entre las dos validaciones crece con los regresores por nota (medianas: A +0,0009, A+O +0,0016, A+M +0,0024, A+O+M +0,0026). Es compatible con que las otras repeticiones de la misma pieza, con el mismo estímulo, en el entrenamiento ayuden más a los modelos con información por nota.
4. **Encaja con Kern et al. (2022, eLife 11:e80935):** incluyen onsets en la línea base, replican en este mismo EEG de Di Liberto, encuentran efectos de sorpresa pequeños (Δr ≈ 0,004 en su MEG) y que añadir la incertidumbre empeora la predicción. El mejor ajuste neural usa un contexto corto (5–10 notas). Leído en el texto completo (Europe PMC, PMC9836393). Sus números exactos del EEG están en su Figura 4, que **no he verificado**.

**Respuesta a la pregunta 1 (provisional):** con una línea base que incluye los onsets y validación por piezas, el surprisal de IDyOMpy **no mejora de forma neta** la predicción del EEG. Sus valores, sobre todo los de altura, contienen información detectable frente a valores barajados, pero el efecto es pequeño.

**Limitaciones:** IDyOMpy ≠ IDyOM Lisp (D4, D5); `-m 20`; un solo λ para todos los rasgos; medida promediada en 64 canales; 100 permutaciones (p mínimo 0,0099).

## D9 — Sensibilidad al contexto de IDyOMpy (B7)

IDyOMpy reentrenado con `-m 5` y `-m 10` (solo `largeWestern`; 0 archivos saltados), comparado con `-m 20`. `src/run_context_length.py`, `results/b7_context_length.csv`. Validación por pieza, sin permutaciones (descriptivo).

| Contexto | Sorpresa media por nota (S_p / S_o, bits) | AO → AO+M | AO → AO+Mp (solo altura) |
|---|---|---|---|
| 5 notas | 3,24 / 0,58 | mediana +0,0007; 14/20; p = 0,05; d = 0,42 | +0,0004; 15/20; p = 0,01; d = 0,66 |
| 10 notas | 3,04 / 0,53 | +0,0003; 12/20; p = 0,18; d = 0,23 | +0,0010; 14/20; p < 0,01; d = 0,73 |
| 20 notas | 2,89 / 0,50 | +0,0000; 10/20; p = 0,35; d = 0,10 | +0,0008; 12/20; p = 0,01; d = 0,60 |

(p = Wilcoxon unilateral ΔR > 0; con `-m 20` se reproducen exactamente los valores de D8.)

**Lectura:**
- **Más contexto predice mejor la música** (la sorpresa media baja de 3,24 a 2,89 bits), **pero no predice mejor el EEG:** con las 4 medidas, la mejora sobre AO cae de d = 0,42 (5 notas) a 0,10 (20 notas). Va en la misma dirección que Kern et al. (2022): el cerebro parece usar un contexto corto.
- **La parte de altura es estable** (d = 0,60–0,73 con los tres contextos). Lo que cambia con el contexto es sobre todo la parte rítmica.
- **Precauciones:** las diferencias entre contextos no se han contrastado estadísticamente entre sí. Son 3 contextos probados en los mismos datos, así que la mejor opción (5 notas para AO+M) no debe presentarse como resultado confirmatorio. Incluso en el mejor caso el efecto es pequeño (mediana +0,0007 de r). **No cambia la respuesta a la pregunta 1 (D8).**

## D10 — B5: IDyOM original (Lisp) frente a IDyOMpy

**Objetivo:** comprobar si la respuesta a la pregunta 1 (D8) depende de usar IDyOMpy en vez del IDyOM original de Pearce. Se cambia **solo la fuente del surprisal**; preprocesado, sujetos, trials, rasgos acústicos, onsets, TRF, retardos, regularización, validación por piezas, medida y estadística son los de B3. Todo el bloque se reproduce con `bash src/run_b5.sh`.

**Instalación** (fuera del repo): SBCL 2.6.9 (Homebrew, que añadió `xz` como dependencia), Quicklisp en `~/quicklisp`, IDyOM v1.8 (release oficial de `mtpearce/idyom`, GPL-3.0) en `~/quicklisp/local-projects/`. Sin Emacs y sin `~/.sbclrc`: los scripts cargan Quicklisp explícitamente. SQLite funcionó sin instalar nada más. La base de datos y las cachés de IDyOM van en `data/derived/idyom_lisp/` (ignorado por git).

**Configuración de IDyOM** (`src/idyom_lisp/run_idyom.lisp`), elegida para igualar la de IDyOMpy (B1), sin aceptar valores por defecto a ciegas:

| Aspecto | IDyOMpy (B1) | IDyOM original | ¿Igual? |
|---|---|---|---|
| Corpus de entrenamiento | `largeWestern`, 947 melodías (descarta 6 duplicados de altura) | las mismas 947 (`src/prepare_idyom_lisp.py`, mismo criterio y orden) | sí |
| Melodías de test | `data/derived/midi_mono` (10) | las mismas | sí, nota a nota (7.839 notas, mismas alturas y orden) |
| Fuga test → entrenamiento | no | `:k 1` (por defecto `:k 10` entrenaría con las otras piezas de Bach) | sí |
| Modelos | LTM fijo + STM | `:models :both` (por defecto `:both+` actualiza el LTM con el test) | sí |
| Altura | MIDI (`pitch`) | `cpitch` → `cpitch` | sí |
| Ritmo | `length` = intervalo entre inicios, 24 por negra | `bioi` → `bioi`, 96 por redonda (= 24 por negra). IDyOM no permite predecir `onset` desde `bioi` | sí, salvo 6 de 7.829 intervalos (`audio7`, ±1 unidad por redondeo: IDyOM redondea inicios, IDyOMpy intervalos) |
| Primera nota (ritmo) | sin intervalo → IC = H = 0 (D7) | se pone a 0 igual al convertir | sí |
| Contexto | `-m 20` (LTM y STM) | `:order-bound 20` (principal); sin límite (secundario: por defecto de IDyOM y del artículo) | sí |
| Unidades | bits | bits (comprobado: IC = −log2 p) | sí |
| **Aumento de datos** | transposición −6…+5 y variantes de tempo | ninguno | **no** (no existe en IDyOM) |
| **Suavizado y combinación** | mezcla de órdenes ponderada por entropía; LTM-STM ponderada por entropía; entropía aproximada | PPM (escape C con mezcla en LTM; X con exclusión de actualización en STM); combinación geométrica con sesgo 7 | **no** (por diseño) |
| **Alfabeto / p = 0** | solo el del entrenamiento → p = 0 en 3 notas (D5) | incluye las alturas del test → ninguna p = 0 | **no** |

**1. Acuerdo nota a nota (IDyOMpy B1 frente a IDyOM, contexto 20; `results/b5_agreement.csv`, figuras `b5_scatter_idyompy_vs_idyom.png` y `b5_distribuciones.png`):**

| | Pearson | Spearman | MAE | RMSE | Media IDyOMpy / IDyOM | \|dif\| > 2 bits |
|---|---|---|---|---|---|---|
| IC altura | 0,57 | 0,57 | 2,05 | 3,21 | 2,89 / 4,25 | 31,2 % |
| IC ritmo | 0,67 | 0,77 | 0,61 | 1,71 | 0,50 / 0,91 | 6,0 % |
| Entropía altura | 0,07 | 0,09 | 1,05 | 1,39 | 1,92 / 2,75 | — |
| Entropía ritmo | 0,51 | 0,63 | 0,55 | 0,80 | 0,49 / 0,87 | — |

**2. Origen de las diferencias — comprobado con variantes que apagan una diferencia cada vez** (`src/run_idyompy_variant.py`; el script reproduce B1 exactamente con todo encendido). Pearson del IC:

| Comparación | Altura | Ritmo |
|---|---|---|
| IDyOMpy (B1) vs IDyOM | 0,57 | 0,67 |
| IDyOMpy sin aumento vs IDyOM | 0,75 | 0,90 |
| Solo LTM en ambos | 0,73 | 0,69 |
| **Sin aumento y solo LTM** | **0,97** | **0,985** |
| IDyOM contexto 20 vs sin límite | 0,97 | 0,91 |

- **Comprobado:** con el aumento de datos apagado y sin STM, las dos implementaciones casi coinciden. Las diferencias vienen sobre todo del **aumento de datos de IDyOMpy** y del **STM / la combinación LTM-STM**, no del núcleo del modelo de largo plazo.
- **Comprobado:** los mayores desacuerdos (15 peores de altura, `results/b5_top_disagreements.csv`) son notas agudas (MIDI 80–88; el corpus llega a 86 y las piezas a 93). IDyOM les da 16–21 bits (su LTM sin STM, 17–21); IDyOMpy, 1–5. En IDyOMpy sin aumento, varias de ellas pasan a p = 0. La transposición amplía el registro del corpus y la combinación de IDyOMpy pesa más el STM.
- **Comprobado:** p = 0 en IDyOMpy afecta a 1 de las notas con |dif| > 2 bits; el redondeo rítmico, a 6 intervalos.
- **Hipótesis (no comprobada):** el bajo acuerdo en la entropía (0,07 en altura; 0,80 incluso sin aumento y solo LTM) se debe a la entropía aproximada de IDyOMpy (`-g 1` calcula la exacta; no se ha probado).
- Entre las notas con |dif| > 2 bits: altura 421 por aumento, 803 por STM/combinación, 1.220 no se resuelven apagando una sola diferencia, 1 por p = 0; ritmo 167, 72 y 233.

**3. Predicción de la música** (sorpresa media por nota = entropía cruzada, bits; media de las 10 piezas; `results/b5_music_prediction.csv`):

| | IDyOMpy | IDyOM contexto 20 | IDyOM sin límite |
|---|---|---|---|
| Altura | 2,99 | 4,43 | 4,29 |
| Ritmo | 0,68 | 1,24 | 1,22 |

IDyOMpy predice mejor las melodías de Bach en 10/10 piezas para la altura (Wilcoxon p = 0,002) y 8/10 para el ritmo (p = 0,010). Sus 3 notas con p = 0 se cuentan aquí como 40 bits; la entropía cruzada real sería infinita. **Predecir mejor la música no implica predecir mejor el EEG** (ver punto 4; y D9).

**4. EEG** (`results/b3_trf_surprisal_lisp_m20.*`, `_lisp_mnil.*`; IDyOMpy repetido en `_idyompy.*`, que reproduce B3 exactamente: las 140 r y las 100 permutaciones). Mediana de ΔR; sujetos con ΔR > 0; Wilcoxon unilateral; d = d_z:

| Fuente | AO → AO+M (principal) | AO → AO+Mp (altura) | AO → AO+Mo (ritmo) | O → O+M |
|---|---|---|---|---|
| IDyOMpy | +0,0000; 10/20; p = 0,35; d = 0,10 | +0,0008; 12/20; p = 0,012; d = 0,60 | −0,0008; 4/20; d = −0,55 | +0,0016; 13/20; p = 0,045; d = 0,37 |
| IDyOM, contexto 20 | +0,0000; 10/20; p = 0,38; d = 0,04 | +0,0011; 15/20; p = 0,006; d = 0,67 | −0,0011; 3/20; d = −0,58 | +0,0017; 14/20; p = 0,006; d = 0,65 |
| IDyOM, sin límite | −0,0001; 9/20; p = 0,52; d = 0,05 | +0,0010; 14/20; p = 0,009; d = 0,59 | −0,0011; 3/20; d = −0,90 | +0,0010; 14/20; p = 0,009; d = 0,64 |

- **Diferencia directa IDyOM − IDyOMpy en ΔR**, por sujeto: AO+M media −0,0001 (Wilcoxon bilateral p = 0,81); AO+Mp +0,0002 (p = 0,78). No hay diferencia.
- **Control barajado** (100 permutaciones, las mismas en todos los sujetos; p de grupo mínimo = 0,010):
  - IDyOM: AO+M real +0,0001 frente a barajado −0,0022 (d = 1,00; 16/20 sujetos p ≤ 0,05); altura +0,0011 frente a −0,0008 (d = 1,40; 16/20); ritmo −0,0010 frente a −0,0015 (d = 0,36; 4/20). p de grupo = 0,010 en los tres.
  - IDyOMpy: AO+M d = 1,05 (14/20); altura d = 1,20 (10/20); ritmo d = 0,36 (7/20). p de grupo = 0,010 en los tres.
  - Sin el sujeto 2, igual.

**Clasificación del resultado: B.** Las implementaciones difieren numéricamente (r = 0,57–0,67 nota a nota; IDyOMpy predice mejor la música), pero **la conclusión de EEG no cambia**: con la línea base que incluye onsets y validación por piezas, el surprisal no mejora de forma neta la predicción con ninguna de las dos (ni con IDyOM sin límite de contexto); la parte de altura aporta un efecto pequeño y consistente (d ≈ 0,6–0,7) y la de ritmo resta; los valores reales superan a los barajados con ambas.

**Limitaciones:** el aumento de datos y la combinación de modelos no se pueden igualar entre implementaciones (por eso se usaron variantes diagnósticas); solo se comparó la configuración `cpitch`/`bioi` (IDyOM suele usar más viewpoints, p. ej. intervalos, que podrían predecir mejor la música); entropía de IDyOMpy aproximada; las variantes de IDyOMpy fallan si se ejecutan a la vez (comparten `.TEMP`), así que `run_b5.sh` las ejecuta en serie.

**Resumen para README/diapositivas:** *Repetimos el análisis con el IDyOM original de Pearce, con la misma configuración que IDyOMpy. Las dos implementaciones dan sorpresas nota a nota solo moderadamente parecidas (r ≈ 0,6), y casi idénticas (r ≈ 0,97) cuando se apagan el aumento de datos de IDyOMpy y el modelo de corto plazo. IDyOMpy predice mejor la música. Sin embargo, el resultado de EEG es el mismo con las dos: una vez controlado el momento de cada nota, la sorpresa melódica no mejora de forma neta la predicción del EEG; solo la sorpresa de altura aporta un efecto pequeño y consistente.*

## D11 — Bloque C: diseño del modelo neuronal, fijado antes de entrenar

**Preguntas separadas.** C1: ¿predice una red pequeña la música (las 10 piezas de Bach, nunca vistas) mejor que IDyOM? C2: ¿explica su surprisal el EEG mejor que el de IDyOM, con acústica y onsets ya controlados? "Mejor" en C1 no implica "mejor" en C2.

**Datos y fugas**
- Entrenamiento: las mismas 947 melodías que IDyOMpy e IDyOM (`data/derived/idyom_lisp/corpus_largeWestern`; 42.763 notas; longitud 8–185, mediana 42; alturas 47–86; 21 valores de intervalo). Ningún estímulo está en el corpus: el fragmento común más largo con cualquier melodía mide 7–11 intervalos de altura (patrones genéricos, como en D1).
- Test: las 10 piezas de Bach (7.839 notas; 301–1.604 notas; alturas 55–93). 7 alturas (67 notas) y 3 intervalos (16 notas) del test no aparecen en el entrenamiento. Hay un cambio grande de estilo: en Bach dominan las semicorcheas (73 % de los intervalos); en el corpus, el 6,5 %.
- División 85/15 **por melodía**, estratificada por subcorpus, semilla 2026. El aumento de datos se aplica **después** de dividir y solo al entrenamiento; la validación usa siempre las melodías originales.
- **Bach es test, no validación:** ninguna decisión (arquitectura, aumento, hiperparámetros, época, semilla) se toma mirando las piezas de Bach. **El EEG queda cerrado** hasta que los modelos estén congelados.

**Representación (la misma que IDyOMpy/IDyOM, `src/nn_data.py`):** altura MIDI; intervalo entre inicios en 1/24 de negra. Dos redes separadas: la de altura solo ve alturas y la de ritmo solo intervalos (como `cpitch` y `bioi`), así no reciben información que IDyOM no tenía y el surprisal de altura y el de ritmo salen por separado. Vocabularios fijados a priori: 128 alturas MIDI y los intervalos 0–192, más un símbolo de inicio. Entrada = inicio + secuencia[:-1]; objetivo = secuencia. La primera nota no tiene intervalo: no se predice y su surprisal rítmico es 0 (igual que D7).

**Dos condiciones co-principales (el aumento es una variable experimental, no una técnica):**
- **Sin aumento:** se compara sobre todo con IDyOM (y su LTM), que tampoco aumenta datos.
- **Con aumento:** el mismo de IDyOMpy, para comparar en un régimen de datos equivalente. Altura: transposiciones de −6 a +5 semitonos. Ritmo: las variantes de tempo de IDyOMpy (`data.augmentRythm`).

**Comprobación de las variantes de tempo de IDyOMpy** (con su propio código y con nuestra réplica, que da exactamente lo mismo):
- `length` en IDyOMpy son exactamente los intervalos entre inicios (`score.duration[:-1]`; las 947 listas coinciden con nuestra representación). La rama se decide con su media: > 24 → ×½ y ×¼ (219 melodías); < 10 → ×2 y ×4 (15); resto → ×½ (713). La rama "< 7" nunca se alcanza. En total, 1.181 variantes.
- **Consecuencia:** el aumento casi siempre acelera. Las semicorcheas pasan de 2.740 a 27.433 (2.740 + 24.693). El ritmo de entrenamiento se parece mucho más al de Bach. No es una fuga (la regla es fija y no mira el test), pero explica parte de la ventaja rítmica de IDyOMpy y hay que contarlo.
- Efectos menores: el redondeo crea valores nuevos (1, 2, 10, 15, 21, 33; el 2 y el 21 aparecen en el test); solo 4 melodías cambian de proporciones; 2 variantes coinciden con una melodía original y 21 se repiten entre sí; ningún intervalo se vuelve 0; el máximo (144) cabe en el vocabulario. No obliga a cambiar el diseño.

**Modelo y entrenamiento (`src/nn_model.py`, `src/train_nn.py`):**
- GRU de 1 capa, embedding 32, estado oculto 64; única alternativa: estado oculto 128.
- Dropout 0,2 sobre la salida de la GRU; Adam (lr = 1e-3); lotes de 32 melodías con relleno y máscara.
- Parada temprana sobre la pérdida de validación (paciencia 10, máximo 200 épocas). Checkpoint = época con menor pérdida de validación.
- 2 flujos (altura, ritmo) × 2 condiciones × 2 tamaños × 3 semillas (2026, 2027, 2028) = 24 entrenamientos.
- **Regla de tamaño:** para cada flujo y condición, el tamaño con menor pérdida de validación media en las 3 semillas; si la diferencia relativa es < 1 %, se elige 64 (el más pequeño).
- **Regla del modelo que entra al EEG:** la semilla 2026 del tamaño elegido, para cada condición. Las semillas 2027 y 2028 solo miden estabilidad (música y, sin permutaciones, EEG); nunca se eligen.

**Evaluación:**
- Cada pieza de Bach se procesa entera de principio a fin (la red no aprende dentro de la pieza: solo tiene su estado interno, sin un equivalente al STM de IDyOM).
- Surprisal = −log₂ P (bits); entropía de la distribución predictiva (bits).
- C1: sorpresa media por nota y por pieza; comparación pareada en las 10 piezas frente a IDyOMpy e IDyOM completos y frente a sus versiones solo LTM (B5).
- C2: el pipeline de B3/B5 sin cambios (`run_trf_surprisal.py --source`): AO, AO+Mp, AO+Mo y AO+M, con M = sorpresa y entropía, como en B3; control barajado con 100 permutaciones por separado para M, Mp y Mo.

## D12 — Resultados del bloque C: GRU frente a IDyOM en música (C1) y en EEG (C2)

Diseño fijado en D11. Orden de los commits: diseño (D11) → modelos entrenados y congelados por validación (`results/nn/models/`, con SHA-256 en `MANIFEST.json`) → evaluación en Bach (C1) → EEG (C2). Ninguna decisión se tomó mirando Bach ni el EEG.

**Entrenamiento** (`src/train_nn.py`; `results/nn/training_summary.csv`, `curves.csv`, figura `c_training_curves.png`):
- 24 modelos; todos pararon solos (épocas 32–172). La variación entre semillas en la validación es < 0,02 bits.
- Selección (regla de D11): altura sin aumento → 128 (2,474 frente a 2,506 bits); altura con aumento → 128 (2,413 frente a 2,477); ritmo sin aumento → **64** (128 solo un 0,4 % mejor: 1,071 frente a 1,075); ritmo con aumento → 128 (1,074 frente a 1,098).
- Parámetros: altura 82.848; ritmo 37.569 (h64) o 93.313 (h128).

**C1 — Predicción de la música** (`src/evaluate_nn.py`; `results/nn/c1_*.csv`; figuras `c_music_prediction.png` y `c_scatter_gru_vs_idyom.png`). Sorpresa media por nota (media de las 10 piezas, bits):

| Modelo | Altura | Ritmo |
|---|---|---|
| IDyOM | 4,43 | 1,24 |
| IDyOM solo LTM | 5,68 | 1,87 |
| IDyOMpy sin aumento | 3,93 | 1,05 |
| IDyOMpy | **3,00** | **0,68** |
| IDyOMpy solo LTM | 4,14 | 0,99 |
| GRU sin aumento (s2026; s2027, s2028) | 4,80 (4,38; 4,59) | 1,95 (1,67; 1,83) |
| GRU con aumento (s2026; s2027, s2028) | 3,82 (3,76; 3,87) | 1,21 (0,77; 0,78) |

- Altura: la GRU sin aumento es peor que IDyOM (2/10 piezas mejor; Wilcoxon p = 0,014) y que IDyOMpy sin aumento (1/10), pero mejor que sus versiones solo LTM (10/10 y 9/10). La GRU con aumento es peor que IDyOMpy (1/10; p = 0,004), mejor que IDyOMpy solo LTM (9/10) y mejor que IDyOM (8/10; p = 0,037).
- Ritmo: la GRU sin aumento no difiere de IDyOM (5/10; p = 0,92); la GRU con aumento es peor que IDyOMpy (1/10; p = 0,004). La media rítmica la domina `audio7` (ornamentos con intervalos de 2 y 3 unidades, raros en el corpus): GRU 9,5–11,6 bits sin aumento y 1,4–5,5 con aumento, frente a 4,3 (IDyOM) y 1,5 (IDyOMpy). En el test, el ritmo varía mucho entre semillas aunque la validación sea casi idéntica: la generalización a Bach es inestable.
- Acuerdo nota a nota (Pearson): altura GRU sin aumento–IDyOM 0,68, –IDyOM solo LTM 0,75, –IDyOMpy 0,43; GRU con aumento–IDyOMpy 0,43. Ritmo 0,42–0,65.
- Desacuerdos (descriptivo, `c1_disagreements.csv`): en ritmo, el 54–64 % de los desacuerdos > 2 bits son intervalos raros (< 1 % en el corpus), a los que la GRU da mucha más sorpresa (+3,1 a +5,8 bits de media). En altura, la GRU sin aumento se sorprende más que IDyOM en el registro agudo (MIDI ≥ 85: +2,2 bits frente a +0,4 en el resto), y la GRU con aumento más que IDyOMpy en los saltos de más de 7 semitonos (+1,9 frente a +0,9). Sin patrón al principio de las piezas ni en las notas repetidas.
- **Respuesta a C1: D.** La red no predice la música mejor que IDyOM. Supera a los modelos de solo largo plazo, pero no a los completos, que aprenden dentro de cada pieza (STM); una red recurrente no tiene ese mecanismo.

**C2 — EEG** (`run_trf_surprisal.py --source nn_noaug|nn_aug`, sin cambios en el pipeline; `src/compare_c.py`; `results/nn/c2_eeg.csv`, `c2_pairwise.csv`; figura `c_disociacion.png`). Ganancia sobre AO (envolvente + onsets), validación por piezas; d = d_z; control con 100 permutaciones:

| Fuente | Altura (AO+Mp) | Ritmo (AO+Mo) | Las cuatro (AO+M) |
|---|---|---|---|
| IDyOM | d = 0,67; 15/20; p = 0,006 | d = −0,58; 3/20 | d = 0,04; 10/20; p = 0,38 |
| IDyOMpy | d = 0,60; 12/20; p = 0,012 | d = −0,55; 4/20 | d = 0,10; 10/20; p = 0,35 |
| GRU sin aumento | d = 0,59; 16/20; p = 0,008 | d = −0,91; 4/20 | d = −0,16; 7/20; p = 0,83 |
| **GRU con aumento** | **d = 1,15; 16/20; p < 0,0001** | **d = −2,52; 0/20** | d = −0,26; 6/20; p = 0,92 |

- **Control barajado:** el surprisal real de altura supera al barajado con todas las fuentes (p de grupo = 0,01; GRU con aumento: d real−barajado = 1,56). En ritmo, la GRU con aumento es **peor** que su versión barajada (p = 1,0) y la GRU sin aumento no se distingue (p = 0,09).
- **Comparación directa (Wilcoxon bilateral):** la altura de la GRU con aumento supera a IDyOMpy en 19/20 sujetos (p = 0,0004) y a IDyOM en 16/20 (p = 0,002). La GRU sin aumento no difiere de IDyOM en altura (p = 0,52).
- **Estabilidad (semillas 2027 y 2028, sin permutaciones):**
  - Altura de la GRU con aumento: d = 1,33 y 1,37; supera a IDyOMpy en 20/20 y 18/20 sujetos. **Robusto.**
  - Ritmo de la GRU con aumento: d = −0,16 y −0,14 (frente a −2,52 con la semilla 2026), y por eso las cuatro medidas dan d = +0,77 y +0,87 (16/20, p < 0,001). El modelo rítmico de la semilla 2026 es una anomalía: también es el que peor predijo el ritmo de Bach. **El resultado de las cuatro medidas depende de la semilla: no es robusto.**
  - GRU sin aumento: altura d = 0,93 y 0,93; ritmo −0,70 y −0,77; las cuatro +0,27 y +0,22.

**Disociación música ↔ EEG (la pregunta central del bloque):** el orden en predicción musical (IDyOMpy < GRU con aumento < IDyOM < GRU sin aumento, en bits de altura) **no** coincide con el orden en EEG (GRU con aumento > IDyOM ≈ IDyOMpy ≈ GRU sin aumento). IDyOMpy, el mejor prediciendo la música, no es el mejor explicando el EEG; la GRU con aumento, peor en música que IDyOMpy, explica mejor la parte de altura del EEG, de forma robusta entre semillas. Predecir mejor la música no implica predecir mejor el EEG.

**Análisis exploratorio (no estaba en D11; sin permutaciones):** EEG con el surprisal de los modelos de solo largo plazo de B5. Altura: IDyOMpy solo LTM d = 1,08 (17/20; música 4,14 bits) frente a IDyOMpy completo d = 0,60 (música 3,00 bits); IDyOM solo LTM d = 0,49 frente a 0,67. Dentro de IDyOMpy, quitar el STM empeora la predicción musical y mejora la del EEG. Los dos modelos con más ganancia en el EEG (GRU con aumento, IDyOMpy solo LTM) comparten no adaptarse a la pieza y haber visto transposiciones al entrenar. **Hipótesis, no conclusión:** con IDyOM (sin aumento) quitar el STM no ayuda, y la GRU con aumento sigue superando a IDyOMpy solo LTM (17/20).

**Clasificación (D11):** música → **D** (la red no supera a IDyOM en música). EEG → la red no explica mejor el EEG en conjunto (resultado dependiente de la semilla), pero su sorpresa de **altura** sí, de forma robusta, pese a predecir peor la música que IDyOMpy. No se puede concluir que el cerebro implemente esa arquitectura: comparamos estimaciones computacionales de expectativa.

**Limitaciones:** corpus pequeño (42.763 notas) y de otro estilo que el test; la GRU no aprende dentro de la pieza; el modelo rítmico es inestable fuera de dominio; `audio7` domina la media rítmica; un solo λ para todos los rasgos (como en B3); muchas comparaciones (las de altura de la GRU con aumento sobreviven a corregir por ≈ 15 pruebas); el análisis exploratorio no estaba previsto.

**Resumen para README/diapositivas:** *Entrenamos redes recurrentes pequeñas con el mismo corpus que IDyOM y las congelamos antes de mirar Bach o el EEG. La red no predice la música mejor que IDyOM: le falta el aprendizaje dentro de cada pieza. Aun así, su sorpresa de altura explica el EEG mejor que la de IDyOM e IDyOMpy, de forma estable entre semillas. El modelo que mejor predice la música (IDyOMpy) no es el que mejor predice el cerebro: la calidad como modelo de la música y la correspondencia con la respuesta neural son dos cosas distintas.*

## D13 — Auditoría C3: robustez del resultado de altura de la GRU con aumento

Sin entrenar nada ni elegir nada; mismo surprisal congelado (semilla 2026) y mismo pipeline (`src/audit_c3.py`, que reproduce exactamente los valores de C2; `results/nn/c3_*.csv`).

1. **Dropout:** se aplica como capa aparte, `nn.Dropout(0.2)`, sobre la salida de la GRU antes de la capa lineal. Está activo al entrenar y apagado al evaluar (comprobado). `nn.GRU` tiene `dropout = 0` (con 1 capa no tendría efecto): **no hay dropout recurrente**, como estaba diseñado.
2. **Dejando fuera cada pieza** (se quita del entrenamiento y del test; 10 versiones):
   - frente a AO: d = 0,88–1,33 (16–18/20 sujetos; p ≤ 0,0012);
   - frente a IDyOMpy: d = 0,89–2,07 (18–20/20; p ≤ 0,0009);
   - frente a IDyOM: d = 0,53–1,60 (15–20/20; p ≤ 0,011; el mínimo, sin `audio9`).
   Ninguna pieza sostiene el resultado por sí sola.
3. **Dejando fuera cada sujeto:** frente a AO, d = 1,09–1,25; frente a IDyOMpy, 1,18–1,58; frente a IDyOM, 0,77–1,26. Ningún sujeto lo sostiene por sí solo.
4. **Por pieza (descriptivo):** la ventaja media de la GRU sobre IDyOMpy es positiva en las 10 piezas (de +0,0001 en `audio5` a +0,0034 en `audio1`); la GRU es mejor en 10–20 de los 20 sujetos según la pieza. El efecto está repartido, no concentrado.
5. **Desacuerdo nota a nota frente a contribución al EEG:** no se puede hacer limpiamente con este pipeline. El TRF evalúa la predicción de una señal continua, y las respuestas de notas sucesivas se solapan (una nota cada ~150 ms con una ventana de 350 ms), así que no hay una contribución por nota separable. Aproximación descriptiva por pieza (n = 10): la correlación entre el desacuerdo medio de surprisal de altura y la ventaja en el EEG es r = +0,55. No es un contraste.
6. **Ritmo:** en música, 1,21 / 0,77 / 0,78 bits (semillas 2026 / 2027 / 2028). Sin `audio7`: 0,74 / 0,69 / 0,71. En `audio7`: 5,49 / 1,42 / 1,42. En EEG: d = −2,52 / −0,16 / −0,14. Con la semilla 2026 y **sin `audio7`, la penalización desaparece** (d = +0,05; 11/20), con cualquier otra pieza excluida sigue (d de −2,75 a −1,60). El control barajado (semilla 2026) da real peor que barajado (p = 1,0). El aumento de datos multiplica las semicorcheas del entrenamiento (de 2.740 a 27.433; D11). **Clasificación: inestable** (depende de la semilla y de una sola pieza con ornamentos raros).
7. **Veredicto.** Se mantiene: *"La GRU con aumento no predijo la música mejor que IDyOMpy, pero su sorpresa de altura aportó una predicción incremental del EEG, más allá de la acústica y los onsets, mayor que la de IDyOMpy e IDyOM y estable entre semillas."* Matices:
   - el efecto es pequeño en términos absolutos (ΔR medio +0,0023 sobre r ≈ 0,08);
   - frente a IDyOM es más débil que frente a IDyOMpy (d mínimo 0,53);
   - un solo conjunto de datos (20 sujetos, 10 piezas de un compositor) y muchas comparaciones;
   - un solo λ;
   - la GRU predice la altura de Bach **mejor que IDyOM**, aunque peor que IDyOMpy;
   - la explicación "sin STM + transposiciones" es **solo una hipótesis** (D12, análisis exploratorio);
   - no implica que el cerebro implemente una GRU.

## D14 — Bloque D: enculturación simulada (solo altura, solo la GRU), fijado antes de entrenar

Prueba de concepto pequeña: **la misma arquitectura, con la misma cantidad de experiencia, entrenada en dos entornos musicales distintos, ¿aprende expectativas distintas sobre las mismas notas?** Es enculturación **simulada**: no hay oyentes flamencos ni EEG en este bloque.

**Auditoría (D1, `src/d_audit.py`):**
- Las 20 grabaciones de cante2midi (manual) **están también en cante100** (automática). Coinciden en el ID de MusicBrainz, en antología/CD/pista y en el título. Las dos transcripciones de una misma grabación se parecen poco: inicio + altura (±50 ms) coinciden en un 39–46 %.
- Las alturas ya vienen en semitonos enteros, sin valores inválidos. Salen de la curva de f0, segmentada en notas de forma automática (cante100) o corregida a mano con la afinación de cada grabación (cante2midi). **La microtonalidad del cante se pierde en origen.**
- Se leen los `.notes`, no los `.mid`, que llevan un La4 añadido para alinear con el audio.

**Datos (D2, `src/d_split.py`, semilla 2026):**
- **Flamenco:** solo las 80 pistas de cante100 que no están en cante2midi, divididas **por cantaor**: ningún cantaor está en dos conjuntos. Se hace una búsqueda aleatoria determinista con ~12 pistas de test y ~8 de validación, y se elige la que mejor reparte las familias de estilo.
  - Resultado: train 60 pistas (18.442 notas, 30 cantaores), validación 8 (1.935 notas, 3 cantaores), test 12 (3.374 notas, 8 cantaores, las 10 familias).
  - Compromiso: la validación solo tiene 3 cantaores, y en el train hay solo 3 fandangos, porque 5 de los 10 están en cante2midi.
- **Test manual:** las 20 de cante2midi, solo como test, nunca para entrenar. 7 de sus 15 cantaores aparecen en el train flamenco; con estas antologías es inevitable.
- **Occidental:** las 804 melodías de entrenamiento de C, en un orden aleatorio fijo; se toman melodías enteras hasta igualar las notas del flamenco.
  - Train: 419 melodías, 18.454 notas (+12 frente al flamenco). Validación: 43 melodías, 1.931 notas (−4).
  - Test occidental: las 143 melodías de validación de C. Ningún modelo de D las ve.
- **Casi-duplicados:** una secuencia de test cuenta como casi-duplicado si comparte con alguna de train o validación un fragmento exacto de intervalos que cubre ≥ 50 % de la secuencia.
  - Hay 11 en el test occidental (corales con la misma melodía) y 0 en los flamencos.
  - **El análisis principal los excluye**; se informa también con ellos.
- **Secuencias:** cada melodía o pista entera es una secuencia; no se concatena ni se trocea nada. Las pistas flamencas son mucho más largas (mediana ≈ 280 notas frente a ≈ 42); es una diferencia que no se puede eliminar sin trocear.

**Modelo (D3–D4), idéntico para los dos corpus:**
- La GRU de altura de C con aumento y el tamaño ya elegido en C (D11): embedding 32, oculta 128 y dropout 0,2 en la salida.
- Adam con lr 10⁻³, lotes de 32, parada temprana con paciencia 10 y máximo 200 épocas.
- Vocabulario MIDI 0–127. Surprisal = −log₂ P(altura | alturas anteriores), en bits.
- Aumento: transposiciones de −6 a +5 en train, igual que en C. No se busca ningún hiperparámetro.
- Semillas 2026 (principal), 2027 y 2028 (estabilidad). Los modelos se congelan con SHA-256 antes de evaluar.

**Registro (D4):**
- Con el aumento, el flamenco cubre las alturas 47–80 y el occidental 42–89. Soporte común: 47–80.
- 1.047 de las 7.839 notas de Bach quedan fuera del soporte común.
- No se cambia el aumento. Bach se analiza **completo** y **solo con las notas dentro del soporte común**.

**Evaluación (D6–D9), con los modelos congelados:**
- Sorpresa media por nota en cada test: occidental, flamenco automático, flamenco manual y Bach (completo y con soporte común).
- Prueba de especificidad de corpus: por secuencia, ΔS = S_flamenco − S_occidental, con Wilcoxon contra 0 en cada test y Mann-Whitney entre el test occidental y cada test flamenco (interacción).
- En Bach, ΔS nota a nota frente a:
  - el registro (la altura MIDI), con correlación y la varianza que explica sola;
  - el tamaño y la dirección del intervalo;
  - la repetición;
  - la clase de altura.
- No hay grado de la escala: no tenemos una estimación de tonalidad fiable.
- Intervalos (D5): solo descriptivo, la distribución de intervalos de cada corpus. No hay un segundo modelo.
- Ejemplos (D9), con una regla fija:
  - notas de Bach **dentro del soporte común** con mayor |ΔS| (semilla 2026), con el mismo signo en las 3 semillas;
  - cada una al menos a 8 notas de otra ya elegida en la misma pieza;
  - 8 ejemplos.
- Bach no decide nada.

## D15 — Resultados del bloque D (enculturación simulada)

`src/d_train.py` y `src/d_evaluate.py`; `results/d/`, `results/figures/d_*.png`.

**Entrenamiento:**
- 6 GRU: occidental y flamenca × 3 semillas, con 82.848 parámetros cada una.
- Ninguna llega al máximo de épocas: las flamencas paran en las épocas 58–72 y las occidentales en las 27–33.
- No se eligió nada en D: tamaño, semilla principal y procedimiento venían fijados de C y D14. *(Corregido en D16: el tamaño 128 se eligió en C con un conjunto que en D es el test occidental.)*
- La flamenca con semilla 2026 se reentrenó tras una interrupción y reprodujo la misma época, con pesos iguales salvo diferencias de 10⁻⁷.

**Matriz de predicción (bits/nota, semilla 2026; entre paréntesis, el rango de las 3 semillas):**

| Modelo | Occidental | Flamenco autom. | Flamenco manual | Bach (todo) | Bach (soporte común) |
|---|---|---|---|---|---|
| Occidental | **2,47** (2,47–2,48) | 3,38 (3,34–3,40) | 2,77 (2,72–2,77) | **4,01** | **3,82** |
| Flamenco | 2,93 (2,92–2,94) | **2,90** (2,88–2,90) | **2,44** (2,44–2,45) | 5,36 (5,36–5,84) | 4,17 (4,17–4,48) |

- **Especificidad de corpus: sí.** ΔS = S_flamenco − S_occidental:
  - en el test occidental: +0,50 bits, con ΔS > 0 en 128 de 132 melodías;
  - en el flamenco automático: −0,47 (12/12 pistas);
  - en el flamenco manual: −0,34 (20/20 grabaciones con la semilla 2026; 19/20 con la 2027);
  - ~~la interacción occidental frente a flamenco da p < 10⁻⁶ (Mann-Whitney) en las 3 semillas~~ *(retirado en D16: el resultado se informa de forma descriptiva).*
- **Robustez:** el cruce no depende del registro (todas las notas de los tests musicales están en el soporte común) ni de los casi-duplicados (con ellos, +0,51).
- **Transcripción:**
  - el patrón aparece con la transcripción manual;
  - en las mismas 20 grabaciones transcritas automáticamente, ΔS = −0,40, frente a −0,34 con la manual;
  - las transcripciones manuales son más predecibles para los dos modelos.

**Bach (D8):**
- En conjunto sorprende más al modelo flamenco: ΔS = +1,35 bits por nota, positivo en las 10 piezas. Pero **es sobre todo registro**:
  - las 1.047 notas fuera del soporte común (> Sol#5) aportan el 77 % del ΔS total, **con signo** (+7,8 bits por nota); con valores absolutos, el 45 % (D16);
  - dentro del soporte común, ΔS = +0,35 (0,35–0,64 según la semilla);
  - en el núcleo del corpus flamenco (Sol3–Do5, percentiles 1–99 de su train; exploratorio), ΔS = −0,20 (−0,12 y −0,52 con las otras semillas): ahí Bach **no** sorprende más al modelo flamenco.
- Dentro del soporte común, la altura explica el 33 % de la varianza de ΔS por nota, el intervalo el 23 % y los dos juntos el 51 %.
- En el núcleo, el intervalo pesa más que la altura (30 % frente a 15 %):
  - los grados conjuntos de Bach sorprenden algo más al modelo flamenco (+0,41);
  - los saltos grandes sorprenden más al occidental (6.ª–8.ª: −1,5; más de una octava: −2,9). Ojo: el train flamenco automático tiene más saltos de octava o más (0,2 % frente a 0,0 %), en parte por errores de octava de la transcripción automática (D1: 0,6 % frente a 0,1 % en la manual).
- La clase de altura no se interpreta: las transposiciones de −6 a +5 cubren las 12 clases.
- Estabilidad: ΔS por nota correlaciona r = 0,88–0,92 entre semillas.

**Intervalos (D5, descriptivo):**
- El flamenco tiene más grados conjuntos (54 % frente a 49 %) y menos saltos de 4.ª–5.ª (6 % frente a 9 %) que el occidental.
- Bach se parece poco a los dos: 1,6 % de repeticiones frente a ~22 %, y un salto medio de 3,7 semitonos.

**Ejemplos (D9, regla de D14):**
- Las 8 notas de Bach con mayor |ΔS| dentro del soporte común son todas agudas (Fa#5–Sol#5, el techo del soporte común), 4 de ellas entre las 5 primeras notas de una pieza y las otras 4 justo después de notas agudas (La5–Do6), con ΔS de +8,5 a +11,5 bits.
- La regla no encontró ejemplos de "misma altura, distinta expectativa melódica": el desacuerdo más fuerte es de registro.

**Afirmación aceptable:** *entrenar la misma arquitectura, con la misma cantidad de notas, en corpus distintos produce expectativas estadísticas distintas: cada modelo predice mejor su propio corpus, también con transcripción manual. Sobre Bach, la mayor parte de la diferencia se explica por el registro.* Es una demostración computacional de enculturación simulada, no evidencia sobre oyentes.

**Limitaciones:**
- Un solo corpus flamenco pequeño (60 pistas de train), con transcripción automática ruidosa.
- Semitonos: se pierde la microtonalidad.
- Pistas largas frente a melodías cortas.
- Estilos flamencos mezclados.
- La validación flamenca tiene solo 3 cantaores.
- 7 de los 15 cantaores del test manual están en el train flamenco.
- El registro de Bach está fuera del rango del cante.
- El análisis por bandas de registro es exploratorio.

## D16 — Auditoría final del bloque D y cierre

Sin entrenar ni reentrenar nada. `src/d_audit_final.py` lee las predicciones por nota ya guardadas (`results/d/d8_bach_notes.csv`) y escribe `results/d/d10_register_audit.csv` y `d10_seed_stability.csv`. Las figuras se regeneraron con los modelos congelados, y todos los CSV de resultados salieron idénticos byte a byte.

**1. Descomposición por registro en Bach (comprobada):**
- Todas las cifras usan las mismas **7.839 notas**, alineadas con las MIDI de Bach.
- **Soporte común:** la intersección de las alturas de train vistas tras el aumento (−6..+5). Flamenco 47–80 y occidental 42–89; las dos sin huecos, así que el rango 47–80 y el conjunto observado coinciden exactamente.
- **Fuera del soporte:** 1.047 notas, todas más agudas que Sol#5.
- **Núcleo flamenco:** percentiles 1–99 del train flamenco sin aumento (55–72). **Borde:** 73–80.
- Las medias ponderadas de los grupos reproducen exactamente la media global.
- El 77 % del informe era el aporte **con signo** (suma del ΔS del grupo dividida por la suma total). Con valores absolutos, el aporte es del 45 %.

| Semilla 2026 | N | ΔS medio | ΔS sumado | Aporte con signo | Aporte absoluto |
|---|---|---|---|---|---|
| Todo Bach | 7.839 | +1,355 | 10.626 | 100 % | 100 % |
| Soporte común | 6.792 | +0,354 | 2.407 | 23 % | 55 % |
| Fuera del soporte | 1.047 | +7,849 | 8.218 | 77 % | 45 % |
| Núcleo flamenco (55–72) | 3.577 | −0,198 | −710 | −7 % | 25 % |
| Borde (73–80) | 3.215 | +0,970 | 3.117 | 29 % | 31 % |

**2. Estabilidad entre semillas (sin elegir ninguna):**

| Semilla | S occidental en Bach | S flamenco en Bach | ΔS global | ΔS soporte común | Aporte fuera (con signo) | ΔS núcleo |
|---|---|---|---|---|---|---|
| 2026 | 4,008 | 5,363 | +1,36 | +0,35 | 77 % | −0,20 |
| 2027 | 4,008 | 5,837 | +1,83 | +0,64 | 70 % | −0,12 |
| 2028 | 4,096 | 5,814 | +1,72 | +0,59 | 70 % | −0,52 |

- Las medias occidentales de 2026 y 2027 coinciden por casualidad (4,0079 frente a 4,0084). Son modelos distintos: 6 hashes diferentes y una correlación por nota de 0,88.
- **La interpretación es estable:** en las tres semillas, el 70–77 % del ΔS neto viene de las notas fuera del soporte. Sumando el borde, las notas por encima del núcleo flamenco explican más del 100 % del ΔS neto, porque en el núcleo ΔS es negativo en las tres semillas.
- **Matiz:** esto vale para la diferencia **neta** (media). Nota a nota hay desacuerdos de los dos signos también dentro del núcleo: el 25 % del |ΔS| total. No se han identificado como diferencias de gramática melódica.

**3. Predicción cruzada (comprobada):**
- En las tres semillas, el modelo occidental predice mejor el test occidental, y el flamenco predice mejor el flamenco automático y el manual.
- Por secuencia gana el modelo del propio corpus en:
  - el test occidental: 128–131 de 132 melodías;
  - el flamenco automático: 12/12 pistas (8 cantaores);
  - el flamenco manual: 19–20 de 20 grabaciones (15 cantaores).
- **Corrección sobre selección de modelos:** ni Bach ni los tests de D se usaron para nada en D. Pero el tamaño oculto (128 frente a 64) se eligió en C con la pérdida de validación de C, y esas 143 melodías son el test occidental de D. Ningún peso de D las ha visto, el tamaño es el mismo para los dos modelos y la diferencia entre tamaños en C fue de 0,06 bits, frente a una ventaja occidental de 0,50 bits en D. Se documenta como una contaminación menor del test occidental, no como sesgo demostrado.

**4. Validez estadística de la interacción (corregida):**
- La unidad era la secuencia, no la nota, y ΔS es una diferencia pareada (los dos modelos sobre la misma secuencia). Eso estaba bien.
- Pero el p de Mann-Whitney (≈ 10⁻⁸ y 10⁻¹²) no está justificado como afirmación general:
  - trata como independientes pistas que comparten cantaor (12 pistas de 8 cantaores; 20 de 15);
  - pesa igual secuencias cortas y largas;
  - y sobre todo es condicional a dos modelos entrenados con un solo corpus de cada tipo: no recoge la variabilidad de entrenamiento ni de muestreo de corpus, y por eso no generaliza a "occidental" frente a "flamenco".
- **Se retira el p** y el resultado se informa de forma descriptiva: el número de secuencias en las que gana el modelo del propio corpus, igual en las tres semillas.

**5. Figuras:**
- Los títulos son descriptivos, los ejes llevan unidades y los valores coinciden con la auditoría (semilla 2026, barras con el rango de 3 semillas). Se añadió la etiqueta del eje x.
- `d_bach_ejemplo.png` muestra un desacuerdo de **registro**: notas por encima del núcleo flamenco, al principio de una pieza. Se retituló para decirlo explícitamente.
- **Recomendación: no usarla en la charla como ejemplo de expectativa melódica.** El mensaje de Bach ya lo da el panel derecho de `d_matriz_registro.png`. No se buscó otro ejemplo.

**6. Confusiones que siguen (no se eliminan con experimentos nuevos):**
- Los corpus de entrenamiento difieren en la longitud de las secuencias: pistas enteras de ~280 notas frente a melodías de ~42.
- Difieren en registro: el cante, más grave y estrecho, frente al corpus occidental.
- La transcripción automática del flamenco tiene muchos errores: 39–46 % de acuerdo en inicio y altura con la manual, y más saltos de octava.
- El test manual tiene grabaciones no vistas, pero 7 de sus 15 cantaores están en el train flamenco.
- La microtonalidad ya se perdió al transcribir en semitonos.
- El flamenco mezcla 10 familias de estilo.
- Son dos corpus concretos (canciones populares y corales europeas frente a cante de antologías), no representaciones completas de dos culturas musicales.
- Igualar el número de notas no iguala toda la experiencia estadística: número y longitud de secuencias, pasos de gradiente por época, variedad de tonalidades y estilos.
- No se ha medido enculturación humana ni EEG de oyentes flamencos.

**7. Afirmación final defendible:**
*Dos redes idénticas, entrenadas con el mismo número de notas de un corpus occidental (canciones populares y corales) y de un corpus de cante flamenco transcrito automáticamente, desarrollaron ventajas predictivas específicas de su corpus: cada una predijo mejor el material no visto de su propio corpus, en las tres semillas y también con transcripciones manuales. Sobre Bach, la mayor parte de la diferencia neta de sorpresa (70–77 %) se debe a notas fuera del rango de alturas compartido; en el registro central del corpus flamenco, el modelo flamenco no se sorprendió más que el occidental. No se identificaron diferencias claras de expectativa melódica.*
- Es enculturación simulada, no evidencia sobre oyentes, cerebros ni culturas musicales completas.

**Decisión:** el bloque D se cierra como prueba de concepto exploratoria. Lo siguiente es preparar la charla (bloque E), sin más modelos.
