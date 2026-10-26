;;;; B5: note-level surprisal (IC) and entropy with the original IDyOM (Lisp, v1.8).
;;;;
;;;; Settings chosen to reproduce IDyOMpy's (B1); see docs/decisions.md, D10:
;;;;   training      dataset 1 = the 947 largeWestern melodies used by IDyOMpy (no duplicates)
;;;;   test          dataset 2 = the 10 Dryad MIDI files without overlaps (data/derived/midi_mono)
;;;;   :k 1          no cross-validation within the test set: the LTM is trained ONLY on dataset 1
;;;;   :models :both fixed LTM + STM (IDyOMpy does not update the LTM with the test pieces);
;;;;                 with IDYOM_MODELS=ltm, LTM only (diagnostic)
;;;;   pitch         target cpitch, source cpitch
;;;;   rhythm        target bioi, source bioi (interval from the previous note's onset, i.e.
;;;;                 IDyOMpy's length viewpoint; IDyOM cannot predict onset from bioi)
;;;;   max order     variable IDYOM_ORDER: a number (20 = IDyOMpy -m 20) or "nil" (unbounded)
;;;; Everything else (escape, blending of orders, LTM-STM combination) uses IDyOM's defaults.
;;;;
;;;; Usage (from the project folder):
;;;;   IDYOM_ORDER=20 sbcl --dynamic-space-size 4096 --non-interactive --no-userinit \
;;;;     --load src/idyom_lisp/run_idyom.lisp
;;;; Output: data/derived/idyom_lisp/out/*.dat  (one row per note)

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
                          "largeWestern (947, same as IDyOMpy)" 1)
    (idyom-db:import-data :mid (path "data/derived/midi_mono/") "Bach Dryad without overlaps" 2))
  (format t "~&Max order: ~A; models: ~A~%" order models)
  (dolist (spec '(((cpitch) (cpitch)) ((bioi) (bioi))))
    (idyom:idyom 2 (first spec) (second spec)
                 :pretraining-ids '(1) :k 1 :models models
                 :ltmo (list :order-bound order) :stmo (list :order-bound order)
                 :detail 3 :output-path out :overwrite t
                 :information-measure '(:ic :entropy))))
