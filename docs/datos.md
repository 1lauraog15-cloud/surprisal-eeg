# Dataset: DiliBach EEG (Di Liberto et al. 2020)

- **Fuente:** Dryad, doi:10.5061/dryad.g1jwstqmh. Artículo: *eLife* 9:e51784, doi:10.7554/eLife.51784.
- **Licencia:** CC0-1.0 (dominio público), según la ficha de Dryad. El README no habla de licencia.
- **README:** `data/raw/readme_DiliBach_EEG.txt`. Su SHA-256 coincide con el que publica Dryad.

## Resumen (según el README; ✓ = comprobado en los propios archivos)
| | |
|---|---|
| Participantes | 20. Sujetos 1–10 no músicos, 11–20 pianistas expertos. El artículo añade: 10 hombres, de 23 a 42 años |
| Canales | 64 en el cuero cabelludo + 2 mastoides (65 = izquierda, 66 = derecha), en `eeg.extChan{1}.data` |
| Frecuencia de muestreo | EEG a 512 Hz. Vectores de estímulo a 64 Hz |
| Trials | 30 por sujeto (10 piezas × 3 repeticiones, de unos 150 s cada una). Mismo orden de trials en todos los sujetos, más una variable con el orden real de presentación |
| Relleno (*padding*) | El estímulo empieza en la muestra `paddingStartSample + 1` (= 513) del EEG; hay relleno también al final |
| Formato | `.mat` (MATLAB) en formato CND: `dataStim.mat` + `dataSub1..20.mat` |
| Estímulos | 10 MIDI monofónicas (partitas de Bach para violín y flauta), sintetizadas con sonido de piano |

## Discrepancias y lagunas (resolver al abrir los .mat)
1. **Versión:** el README del archivo dice *Version 1.1 (9 June 2021)*; la ficha web de Dryad dice *1.2 (24 June 2021)*.
2. ✓ **Organización de `stim`:** el README estaba desactualizado y la ficha web acierta: `stim.data` es una matriz de celdas 3 × 30 (rasgo × trial). Rasgos (`stim.names`): envolvente, onsets de nota y onsets × altura. `stim.stimIdxs` = pieza 1–10 de cada trial; `stim.repIdxs` = repetición 1–3. Los trials están ordenados así: piezas 1–10 en la repetición 1, luego en la 2 y luego en la 3. `stim.fs` = 64.
3. "*speech envelope*" es texto heredado de una plantilla: aquí es la envolvente del audio musical.
4. Las valoraciones de familiaridad están marcadas como "(TODO)": **no vienen** en el dataset.
5. El nombre de la variable con el orden de presentación no aparece en el README, y en `dataStim.mat` no está: hay que buscarla en `dataSubN.mat`.
6. Los datos intracraneales (ECoG) del artículo **no** forman parte de este dataset.
7. 2 de las 10 MIDI de IDyOMpy (`audio2`, `audio9`) son distintas de las de Dryad. Ver `decisiones.md`, D2.
