# Plan de trabajo

El plan se mide en **tareas y horas, no en fechas**: el ritmo de trabajo es irregular.
Las horas son **estimaciones**, no medidas. Las tareas con ⚠️ tienen riesgo de alargarse; el motivo está al lado.
✓ = hecho.

## Preparación (hecho)
- Datos descargados y verificados; resumen del dataset (`docs/datos.md`).
- Corpus de IDyOMpy decidido (D1) y MIDI de Dryad como estímulos (D2).
- Entornos `idyompy` y `surprisal`; repo git local.
- Preprocesado del EEG (`src/preprocess.py`).

## Bloque A — EEG y TRF base (≈ 9–13 h)
| # | Tarea | Horas | Depende de |
|---|---|---|---|
| A1 | ✓ Preprocesar los 20 sujetos (0–1 canales interpolados por trial de media; `Iz` el más frecuente). Mastoides revisadas: normales en los 20 (D6) | 0,5 | — |
| A2 | ✓ Alinear MIDI ↔ notas de `dataStim.mat`: 7.832 de 7.839 notas emparejadas, error < 1 muestra (D3) | 2–4 | — |
| A3 | ✓ Módulo TRF (`src/trf.py`) + pruebas simuladas (`tests/test_trf.py`): recupera el kernel (r = 0,998) y da r ≈ 0 con ruido. Prueba en sub01 (onsets): r = 0,09, máximo fronto-central | 3–4 | — |
| A4 | ✓ TRF base (`src/run_trf_baseline.py`, 100 permutaciones): mediana r = 0,073 onsets, 0,077 envolvente, 0,082 ambos; 19/20 sujetos > azar (sub02 no) | 2–3 | A1, A3 |
| A5 | ✓ Figuras (`notebooks/a5_figuras.ipynb` → `results/figures/`): r por sujeto, diferencias, topografías, TRF de onsets | 1,5 | A4 |

## Bloque B — Surprisal con IDyOMpy (≈ 10–14 h, +4–8 h si se compara con Lisp)
| # | Tarea | Horas | Depende de |
|---|---|---|---|
| B1 | ✓ IDyOMpy (`src/run_idyompy.sh`): 2 corpus × {pitch, length}, `-m 20`; 1,5–3 min por ejecución; 1 IC y 1 entropía por nota (D4, D5). Otros contextos: B7 | 2–3 | — |
| B2 | ✓ Surprisal/entropía por nota → impulsos a 64 Hz pegados a los onsets del experimento (D7) | 2 | A2, B1 |
| B3 | ✓ TRF AO vs. AO+M con 100 permutaciones (`src/run_trf_surprisal.py`): ΔR ≈ 0 (p = 0,35), pero real > barajado (p = 0,01); altura +, inicio − (D8) | 3 | A4, B2 |
| B4 | ✓ Réplica del diseño del artículo (`src/run_trf_cv_scheme.py`): d = 1,64 como el artículo, pero explicado por los onsets; la validación por trial infla (D8) | 1–2 | B3 |
| B5 | ✓ IDyOM original (Lisp) frente a IDyOMpy (`src/run_b5.sh`): difieren nota a nota (r ≈ 0,6), pero la conclusión de EEG no cambia (resultado B, D10) | 4–8 | B1 |
| B6 | ✓ Figuras de B3/B4 (`notebooks/b6_figuras.ipynb` → `results/figures/`): onsets frente a surprisal, control barajado, altura frente a ritmo, TRF del surprisal | 1,5 | B4 |
| B7 | ✓ Contexto de IDyOMpy (`-m` 5, 10, 20): más contexto predice mejor la música pero no el EEG; altura estable (D9) | 1 | B3 |

## Bloque C — Modelo neuronal pequeño (≈ 9–13 h)
| # | Tarea | Horas | Depende de |
|---|---|---|---|
| C1 | ✓ PyTorch 2.14.1 (conda-forge) y corpus como secuencias (`src/nn_data.py`); comprobación del aumento de IDyOMpy (D11) | 2–3 | — |
| C2 | ✓ 24 GRU entrenadas y congeladas por validación; en Bach no superan a IDyOM (resultado D), solo a los modelos de solo LTM (D12) | 4–6 | C1 |
| C3 | ✓ EEG: la sorpresa de altura de la GRU con aumento explica mejor el EEG que IDyOM/IDyOMpy (robusto entre semillas); el ritmo resta; disociación música ↔ EEG (D12) | 2–3 | B3, C2 |
| C3b | ✓ Auditoría de robustez del resultado de altura (`src/audit_c3.py`): estable dejando fuera piezas y sujetos; ritmo inestable (D13) | 1 | C3 |

## Bloque D — Extensión flamenca: enculturación simulada, prueba de concepto pequeña
*Solo altura y solo la GRU de C. No es evidencia en humanos: no hay oyentes flamencos ni EEG en este bloque.*
| # | Tarea | Horas | Depende de |
|---|---|---|---|
| D1 | ✓ Auditoría de cante100 y cante2midi (`src/d_audit.py`): las 20 de cante2midi están en cante100 → solo test | 1–2 | — |
| D2 | ✓ Split flamenco por cantaor y corpus occidental igualado en notas (`src/d_split.py`, D14) | 1–2 | D1 |
| D3 | ✓ GRU occidental y GRU flamenca, mismo procedimiento que C, congeladas (`src/d_train.py`) | 1 | C, D2 |
| D4 | ✓ Matriz de predicción, ΔS en Bach frente a registro e intervalo, ejemplos y figuras (`src/d_evaluate.py`): cada modelo predice mejor su corpus; en Bach la diferencia es sobre todo registro (D15) | 2–3 | D3 |
| D5 | ✓ Auditoría final (`src/d_audit_final.py`): cifras de registro verificadas y estables en 3 semillas; p de la interacción retirado; bloque D cerrado como exploratorio (D16) | 1 | D4 |

## Bloque E — Comunicación (≈ 10–14 h)
| # | Tarea | Horas | Depende de |
|---|---|---|---|
| E1 | README tipo mini-paper (métodos, resultados, limitaciones) | 4–6 | B4, C3 |
| E2 | Diapositivas | 4–6 | E1 |
| E3 | Ensayo y ajustes | 2 | E2 |

## Totales
- **Núcleo (A + B sin B5 + C + E):** ≈ 39–54 h.
- **Con la extensión flamenca (D):** ≈ 47–66 h, en torno al presupuesto de unas 60 h, sin margen.
- **Si hay que recortar:** primero B5; D ya está reducido a una prueba de concepto (solo altura, solo la GRU).

## Orden propuesto
A → B → C → D → E. Dentro de cada bloque, las tareas sin dependencias se pueden adelantar.
El riesgo está en las tareas ⚠️, no en las horas.
