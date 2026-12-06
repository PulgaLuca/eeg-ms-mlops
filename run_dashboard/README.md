# Run Dashboard

Dashboard Flask read-only per esplorare i run prodotti dalla pipeline EEG-MS.

## Avvio

Dalla root del progetto:

```bash
.venv/bin/python -m pip install -r run_dashboard/requirements.txt
.venv/bin/python run_dashboard/app.py
```

Aprire quindi:

```text
http://127.0.0.1:5000
```

In alternativa, dalla cartella `run_dashboard`:

```bash
cd run_dashboard
../.venv/bin/python app.py
```

La dashboard legge automaticamente:

```text
../artifacts/runs/
```

La pagina principale mostra lo storico dei run. La dashboard separa due viste, entrambe filtrabili per unità, validazione, condizioni, famiglie, misure, spazio, statistica, modello e metrica:

- **Confronto OOF aggregate per soggetto** (`/comparison`): aggrega le probabilità OOF delle ripetizioni per soggetto e ricalcola le metriche sui soggetti; mostra gli intervalli bootstrap disponibili. Include solo i run che hanno `aggregated_oof_metrics.csv` e non mescola le medie fold.
- **Medie dei fold outer** (`/fold-comparison`): calcola le metriche sui soggetti di test di ciascun fold e ne mostra la media e la deviazione standard tra fold. La deviazione standard è descrittiva, non un intervallo di confidenza; i fold ripetuti condividono parte dei dati di training.

In entrambi i casi, nei run epoch-level le probabilità delle epoche di un soggetto sono aggregate per soggetto prima del calcolo delle metriche del fold. Le due pagine differiscono nell'aggregazione tra ripetizioni e fold e vanno interpretate secondo la descrizione metodologica mostrata in pagina.

Per vedere nuovi run, eseguire la pipeline e aggiornare la pagina del browser. L'app non modifica i dati e non rilancia gli esperimenti.
