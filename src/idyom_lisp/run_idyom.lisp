;;;; B5: surprisal (IC) y entropía por nota con IDyOM original (Lisp, v1.8).
;;;;
;;;; Configuración elegida para reproducir la de IDyOMpy (B1) — ver docs/decisiones.md, D10:
;;;;   entrenamiento  dataset 1 = las 947 melodías de largeWestern que usó IDyOMpy (sin duplicados)
;;;;   test           dataset 2 = las 10 MIDI de Dryad sin solapes (data/derived/midi_mono)
;;;;   :k 1           sin validación cruzada dentro del test: el LTM se entrena SOLO con el dataset 1
;;;;   :models :both  LTM fijo + STM (IDyOMpy no actualiza el LTM con las piezas de test);
;;;;                  con IDYOM_MODELS=ltm, solo el LTM (diagnóstico)
;;;;   altura         objetivo cpitch, fuente cpitch
;;;;   ritmo          objetivo bioi, fuente bioi (intervalo desde el inicio de la nota anterior;
;;;;                  = el viewpoint length de IDyOMpy. IDyOM no permite predecir onset desde bioi)
;;;;   orden máximo   variable IDYOM_ORDER: un número (20 = IDyOMpy -m 20) o "nil" (sin límite)
;;;; El resto (escape, mezcla de órdenes, combinación LTM-STM) son los valores por defecto de IDyOM.
;;;;
;;;; Uso (desde la carpeta del proyecto):
;;;;   IDYOM_ORDER=20 sbcl --dynamic-space-size 4096 --non-interactive --no-userinit \
;;;;     --load src/idyom_lisp/run_idyom.lisp
;;;; Salida: data/derived/idyom_lisp/out/*.dat  (una fila por nota)

(load (merge-pathnames "quicklisp/setup.lisp" (user-homedir-pathname)))

(defvar *project* (truename "./"))
(defvar cl-user::*idyom-root* (namestring (merge-pathnames "data/derived/idyom_lisp/" *project*)))
(defvar cl-user::*idyom-message-detail-level* 1)
(ql:quickload '("clsql" "idyom") :silent t)

(defun path (rel) (namestring (merge-pathnames rel *project*)))

(let* ((arg (sb-ext:posix-getenv "IDYOM_ORDER"))
       (order (if (or (null arg) (string-equal arg "nil")) nil (parse-integer arg)))
       (db (path "data/derived/idyom_lisp/database.sqlite"))
       (models (if (string-equal (sb-ext:posix-getenv "IDYOM_MODELS") "ltm") :ltm :both))
       (new-db (not (probe-file db)))
       (out (path (format nil "data/derived/idyom_lisp/out/m~A~A/" (or order "nil")
                          (if (eq models :ltm) "_ltm" "")))))
  (clsql:connect (list db) :if-exists :old :database-type :sqlite3)
  (when new-db
    (idyom-db:initialise-database)
    (idyom-db:import-data :mid (path "data/derived/idyom_lisp/corpus_largeWestern/")
                          "largeWestern (947, igual que IDyOMpy)" 1)
    (idyom-db:import-data :mid (path "data/derived/midi_mono/") "Bach Dryad sin solapes" 2))
  (format t "~&Orden máximo: ~A; modelos: ~A~%" order models)
  (dolist (spec '(((cpitch) (cpitch)) ((bioi) (bioi))))
    (idyom:idyom 2 (first spec) (second spec)
                 :pretraining-ids '(1) :k 1 :models models
                 :ltmo (list :order-bound order) :stmo (list :order-bound order)
                 :detail 3 :output-path out :overwrite t
                 :information-measure '(:ic :entropy))))
