# Piano screening EEG-MS

Queste configurazioni costituiscono uno screening controllato: tutte usano 4 fold × 5 ripetizioni, seed 42, validazione stratificata per gruppi di soggetto senza hyperparameter tuning e gli stessi sette modelli. La modalità `epoch` raggruppa le righe per soggetto nei fold e valuta le probabilità aggregate per soggetto.

| Configurazione | Confronto |
|---|---|
| `screen_01_subject_mean_oe_relative_roi.yaml` | Subject-level, media, OE, potenza relativa, ROI: riferimento principale. |
| `screen_02_epoch_oe_relative_roi.yaml` | Stesse feature del riferimento, una riga per epoca. |
| `screen_03_subject_mean_ce_relative_roi.yaml` | Subject-level con CE. |
| `screen_04_epoch_ce_relative_roi.yaml` | Epoch-level con CE. |
| `screen_05_subject_mean_ce_minus_oe_relative_roi.yaml` | Subject-level con contrasto CE−OE. |
| `screen_06_epoch_ce_minus_oe_relative_roi.yaml` | Epoch-level con contrasto CE−OE. Verificare che le finestre CE/OE siano appaiate. |
| `screen_07_subject_mean_oe_absolute_roi.yaml` | Potenza assoluta, subject-level, OE, ROI. |
| `screen_08_subject_mean_oe_complexity_roi.yaml` | Entropia spettrale, subject-level, OE, ROI. |
| `screen_09_subject_mean_oe_absolute_relative_roi.yaml` | Potenza assoluta + relativa, subject-level, OE, ROI. |
| `screen_10_subject_mean_oe_derived_ratios_roi.yaml` | Rapporti e feature derivate presenti nel dataset: theta/alpha, delta/alpha e SFR. |
| `screen_11_subject_mean_oe_relative_channel.yaml` | Confronto canali con il riferimento ROI `screen_01`. |
| `screen_12_subject_mean_full_channel.yaml` | Tutte le famiglie/misure/viste disponibili a livello channel; controllo ad alta dimensionalità. |

I run sono esplorativi. Non scegliere il risultato migliore su una singola metrica senza considerare variabilità, intervalli d'incertezza e specificità. La selezione delle configurazioni fatta dopo aver osservato questo screening non costituisce una conferma indipendente; usare nested CV sulle ipotesi prespecificate selezionate e dichiarare che la selezione iniziale è avvenuta sullo stesso dataset.

Per avviare tutto il piano da PowerShell, dalla root del progetto:

```powershell
.\scripts\run_screening.ps1
```

Lo script esegue in sequenza soltanto `screen_*.yaml`, continua dopo un errore e salva un log e un CSV di stato in `artifacts/runs/screening_batch_logs/`. Ogni configurazione produce la propria cartella run sotto `artifacts/runs/`, con metriche e grafici leggibili dalla dashboard. Per avviare un singolo run:

```powershell
.\.venv\Scripts\python.exe -m eeg_ms.pipeline --config configs/experiments/screen_01_subject_mean_oe_relative_roi.yaml
```

L'estensione `screen_*.yaml` permette di aggiungere configurazioni al piano senza includere per errore i vecchi YAML esplorativi.

## Secondo batch: approfondimenti mirati (2 dicembre 2026)

I 12 run iniziali sono stati completati. Il migliore per balanced accuracy è `screen_04_epoch_ce_relative_roi` con Logistic Elastic Net: BA OOF 0,708, ROC-AUC 0,635, average precision 0,807, sensibilità 0,667 e specificità 0,750. L'IC bootstrap 95% della BA è 0,521–0,875, mentre quello della ROC-AUC è 0,406–0,854. È un segnale promettente per un approfondimento, ma ancora esplorativo: il campione è 24 MS e 8 HC e l'intervallo AUC include 0,5.

Il KNN del run subject-level CE-relative ha BA 0,667 (IC 0,500–0,854), ma sensibilità 0,958 e specificità 0,375: il guadagno alla soglia 0,5 è soprattutto nel riconoscere MS, con molti HC ancora classificati MS. L'OE-relative a canali e la configurazione channel completa non migliorano il quadro; quest'ultima passa a 1.134 feature su 32 soggetti. Perciò il nuovo batch privilegia CE, ROI e pochi confronti motivati. I run nested sono un approfondimento condizionato allo screening già osservato: non eliminano il bias di aver scelto le ipotesi dopo aver visto i risultati. Una conferma indipendente richiede dati esterni o un protocollo che includa la scelta della rappresentazione nella CV interna.

| Configurazione | Ipotesi / motivo |
|---|---|
| `targeted_01_epoch_ce_relative_roi_nested.yaml` | Nested CV sul candidato epoch-level migliore; Logistic Elastic Net e SVM. Verifica quanto regge la prestazione dopo il tuning interno. |
| `targeted_02_subject_mean_ce_relative_roi_nested.yaml` | Confronto nested subject-level sul riferimento CE; Elastic Net e KNN. |
| `targeted_03_subject_median_ce_relative_roi_nested.yaml` | Verifica nested della mediana come riassunto robusto alle epoche estreme. |
| `targeted_04_subject_median_ce_relative_roi_stratified.yaml` | Screening mediana contro le medie già disponibili, mantenendo impostazioni fisse. |
| `targeted_05_subject_std_ce_relative_roi.yaml` | Testa se la variabilità tra epoche porta informazione diagnostica oltre al livello medio. Può anche riflettere artefatti. |
| `targeted_06_subject_iqr_ce_relative_roi.yaml` | Alternativa robusta alla deviazione standard per rappresentare la dispersione intra-soggetto. |
| `targeted_07_subject_mean_ce_oe_relative_roi.yaml` | Testa se i livelli CE e OE insieme aiutano più della sola CE; non include anche CE−OE, che sarebbe ridondante con entrambi. |
| `targeted_08_epoch_ce_oe_relative_roi.yaml` | Stesso confronto CE+OE con una riga per finestra appaiata e split per paziente. Verificare che l'appaiamento delle finestre abbia senso. |
| `targeted_09_subject_mean_ce_absolute_relative_roi.yaml` | Verifica se potenza assoluta e relativa si completano in CE. Il confronto precedente di entrambe era solo OE. |
| `targeted_10_subject_mean_ce_alpha_beta_relative_roi.yaml` | Riduce l'input alle bande alpha e beta, mantenendo un'ipotesi EEG interpretabile. |
| `targeted_11_epoch_ce_alpha_beta_relative_roi.yaml` | Stesse bande in epoch-level per confrontare rappresentazione e unità osservazionale. |
| `targeted_12_subject_mean_ce_beta_relative_roi.yaml` | Test beta isolata a livello soggetto. La banda beta nel dataset è aggregata 13–30 Hz. |
| `targeted_13_epoch_ce_beta_relative_roi.yaml` | Stessa ipotesi beta in epoch-level. |
| `targeted_14_subject_mean_ce_derived_ratios_roi.yaml` | Verifica in CE theta/alpha, delta/alpha e SFR, già disponibili nel canonico. |
| `targeted_15_epoch_ce_derived_ratios_roi.yaml` | Stessi indici derivati in epoch-level. |
| `targeted_16_subject_mean_ce_relative_channel.yaml` | Ripete il confronto channel nella condizione CE che ha dato il segnale maggiore a ROI. |

Il batch usa tre modelli fissi nei run stratificati (Elastic Net, KNN, Random Forest), riducendo il costo e mantenendo una selezione di modelli lineare, locale e ad albero. Le prove sui rapporti usano Elastic Net e KNN. I tre YAML nested restringono il confronto ai candidati più pertinenti e usano balanced accuracy come metrica di selezione interna. In tutti i casi la valutazione resta a livello di soggetto, anche quando il training usa epoche.

### Perché questi rami sono plausibili (e cosa non concludere)

- Un'analisi QEEG in MS ha calcolato sia potenza assoluta sia relativa per epoca e ROI, e discute il valore complementare delle due normalizzazioni; tuttavia il risultato riguarda sottogruppi MS con/senza dolore e controlli, non convalida direttamente il nostro classificatore. [Studio QEEG in MS](https://pmc.ncbi.nlm.nih.gov/articles/PMC6990108/).
- Un lavoro 2026 su EEG resting-state con 51 persone MS e 51 controlli riporta differenze soprattutto nella potenza beta bassa/alta e alpha a riposo chiuso sostanzialmente preservata. Questo motiva una prova beta mirata e invita a non assumere che alpha sia sempre discriminante; il nostro bin beta 13–30 Hz non separa però beta bassa e alta. [Lüttjohann et al., 2026](https://doi.org/10.1016/j.msard.2026.107111).
- Un'analisi di brain states in MS considera insieme condizioni occhi aperti/chiusi e bande e riporta vantaggi rispetto alle sole bande; sostiene come ipotesi il run CE+OE, ma la sua rappresentazione (brain states) è diversa dalla nostra e la sua validazione non è un benchmark direttamente comparabile. [Mórocz et al., Brain States Analysis](https://www.msard-journal.com/article/S2211-0348%2826%2900017-9/fulltext).
- Studi metodologici EEG mostrano che epoche della stessa persona non devono attraversare train/test: possono condividere caratteristiche individuali e gonfiare la stima su nuovi soggetti. I run epoch continuano quindi a raggruppare tutte le righe per paziente e a calcolare gli esiti per soggetto. [Chaibub Neto et al., 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11099244/).

### Avvio del secondo batch

Lo script accetta un filtro configurabile. Dalla root del repository:

```powershell
.\scripts\run_screening.ps1 -ConfigPattern "targeted_*.yaml"
```

Il riepilogo di stato e il log vanno in `artifacts/runs/screening_batch_logs/`; ogni run mantiene i propri risultati in `artifacts/runs/<run_id>/`. Il batch contiene 13 run stratificati (11 con 3 modelli e 2 con 2 modelli) e 3 run nested con 2 modelli ciascuno: 43 combinazioni run-modello. Il costo dei nested è maggiore perché ogni fold esterno fa tuning con 3 fold interni. Per avviare un singolo YAML, usare il comando documentato sopra sostituendo il nome della configurazione.

## Terzo batch: famiglie e misure in CE (epoch-level)

Nel file dei risultati condiviso i migliori valori OOF di balanced accuracy si concentrano su CE e ROI relativa (fino a 0,708 epoch-level); i risultati channel subject-level raggiungono valori simili ma con intervalli ampi. Questa evidenza motiva un confronto controllato **sempre epoch-level, CE, stratificato senza tuning**, variando un asse per volta: famiglia/misura e spazio ROI o channel. Tutte le configurazioni selezionano gli stessi sette modelli e usano seed 42, 4 fold × 5 ripetizioni. Il riferimento `relative_power` ROI è già disponibile come `screen_04_epoch_ce_relative_roi` (30 feature); le nuove prove relative includono channel e i set combinati.

| Insieme di feature | File del batch | ROI/channel | Perché confrontarlo |
|---|---|---|---|
| Potenza assoluta | `feature_ce_epoch_absolute_power_{roi,channel}.yaml` | Entrambi | Isola l'ampiezza assoluta rispetto alla relativa. |
| Potenza relativa | `feature_ce_epoch_relative_power_channel.yaml` | Channel; ROI già in `screen_04` | Verifica se il pattern relativo regge con maggiore risoluzione spaziale. |
| Entropia spettrale | `feature_ce_epoch_entropy_{roi,channel}.yaml` | Entrambi | Isola la famiglia complexity dalle misure PSD. |
| Rapporto theta/alpha | `feature_ce_epoch_theta_alpha_ratio_{roi,channel}.yaml` | Entrambi | Un rapporto alla volta: evita di attribuire l'effetto a una miscela di indici. |
| Rapporto delta/alpha | `feature_ce_epoch_delta_alpha_ratio_{roi,channel}.yaml` | Entrambi | Testa separatamente un indice di rallentamento spettrale. |
| SFR | `feature_ce_epoch_sfr_{roi,channel}.yaml` | Entrambi | Verifica il contributo del singolo indice derivato. |
| Tutti gli indici derivati | `feature_ce_epoch_derived_ratios_{roi,channel}.yaml` | Entrambi | Confronta gli indici singoli con la loro combinazione. |
| Assoluta + relativa | `feature_ce_epoch_absolute_relative_{roi,channel}.yaml` | Entrambi | Verifica se ampiezza e distribuzione normalizzata aggiungono informazione complementare. |
| Relativa + entropia | `feature_ce_epoch_relative_entropy_{roi,channel}.yaml` | Entrambi | Testa la complementarità fra PSD e complessità. |
| Tutte le misure PSD | `feature_ce_epoch_all_psd_{roi,channel}.yaml` | Entrambi | Include assoluta, relativa e i tre indici derivati. |
| Tutte le famiglie e misure | `feature_ce_epoch_full_{roi,channel}.yaml` | Entrambi | Riferimento ad alta dimensionalità: 84 feature ROI e 378 channel con CE. |

Il batch contiene **21 nuove configurazioni**; con sette modelli sono 147 combinazioni run-modello e 2.940 fit outer (senza tuning interno). I risultati epoch restano valutati per soggetto dopo aggregazione delle probabilità delle epoche. Le epoche non aumentano il numero di soggetti indipendenti. Il confronto full è un controllo di dimensionalità, non un candidato privilegiato: un risultato migliore va interpretato considerando selezione delle feature, specificità e incertezza.

Lo script di batch registra ora anche il `run_id` corrispondente a ogni configurazione nel CSV di stato, oltre a exit code, stato e durata. Avviare il terzo batch dalla root:

```powershell
.\scripts\run_screening.ps1 -ConfigPattern "feature_ce_epoch_*.yaml"
```

Il riepilogo del batch consente di risalire dal file YAML ai singoli risultati e aprirli nella dashboard. Prima di interpretare differenze ROI/channel, controllare che tutti i run abbiano lo stesso numero di righe per soggetto e gli stessi fold: il seed è comune, ma la stratificazione con gruppi può essere influenzata dal numero di righe per gruppo.

## Quarto batch: approfondimento dei candidati CE (epoch-level)

I risultati più recenti spostano l'ipotesi da «più feature è meglio» verso una combinazione parsimoniosa: `relative_power + spectral_entropy` in CE a ROI ha raggiunto BA OOF 0,729 con Logistic Elastic Net (IC 95% 0,542–0,896), contro 0,708 per la sola potenza relativa. L'incremento è promettente ma piccolo rispetto all'incertezza e deriva da screening sullo stesso campione: va letto come ipotesi da replicare, non come prova di superiorità.

Il quarto batch mantiene CE, unità epoch, split stratificati raggruppati per paziente, 4 fold × 5 ripetizioni, seed 42 e gli stessi sette modelli. Varia solo l'insieme di misure o il livello spaziale, per isolare meglio le differenze. Non fa tuning: i modelli usano i parametri predefiniti del progetto.

| Ipotesi | Configurazioni ROI e channel | Perché può essere informativa | Perché potrebbe non cambiare il risultato |
|---|---|---|---|
| Relativa + entropia, bande alpha/beta | `followup_ce_epoch_relative_entropy_alpha_beta_{roi,channel}.yaml` | Verifica se il segnale osservato sopravvive concentrandosi su bande fisiologicamente plausibili e riducendo le feature. | Il bin beta disponibile è ampio e l'effetto può dipendere da altre bande; la riduzione può scartare informazione utile. |
| Relativa + entropia, beta | `followup_ce_epoch_relative_entropy_beta_{roi,channel}.yaml` | Isola una prova compatta della banda beta, motivata dai risultati EEG in SM. | La banda aggregata 13–30 Hz non distingue beta bassa e alta; l'evidenza di letteratura non è necessariamente sul task MS-vs-HC. |
| Relativa + entropia + un indice derivato | `followup_ce_epoch_relative_entropy_{theta_alpha,delta_alpha,sfr}_{roi,channel}.yaml` | Misura il contributo incrementale di ciascun rapporto rispetto al candidato migliore, senza confondere i tre indici in un'unica configurazione. | Gli indici possono essere ridondanti con la potenza relativa o instabili quando il denominatore è piccolo. |
| Assoluta + entropia | `followup_ce_epoch_absolute_entropy_{roi,channel}.yaml` | Verifica se la complessità aggiunge informazione anche al ramo assoluto, non soltanto a quello relativo. | L'ampiezza assoluta può risentire di riferimento, impedenza e scala strumentale. |
| Assoluta + relativa + entropia | `followup_ce_epoch_absolute_relative_entropy_{roi,channel}.yaml` | Controlla se entrambe le rappresentazioni PSD insieme all'entropia migliorano il candidato relativo+entropia. | Le misure assoluta e relativa sono correlate e aumentano dimensionalità e rischio di selezione casuale. |

Sono 14 configurazioni, 98 combinazioni run-modello e 1.960 fit outer complessivi, senza tuning interno. In ogni confronto ROI/channel le righe per soggetto, le etichette e gli split devono restare coerenti; gli input epoch non aumentano il numero di pazienti indipendenti. La valutazione aggregata OOF per soggetto è il riferimento per il confronto clinico. Riportare anche ROC-AUC, sensibilità, specificità, precisione, IC e prestazioni del dummy, non solo la BA migliore.

Questi confronti sono ancora screening esplorativo e non conferma indipendente. Dopo la scelta di pochi candidati prespecificati, eseguire una nested CV raggruppata per paziente (con selezione/tuning tutta nel ciclo interno) oppure una validazione esterna. Non selezionare il vincitore e riportarne poi la stessa BA OOF come stima imparziale.

Avvio dalla root del progetto, in PowerShell:

```powershell
.\scripts\run_screening.ps1 -ConfigPattern "followup_ce_epoch_*.yaml"
```

Lo script crea un log e un CSV di stato in `artifacts/runs/screening_batch_logs/`. Per eseguire una sola configurazione, sostituire il filtro col nome esatto, ad esempio:

```powershell
.\scripts\run_screening.ps1 -ConfigPattern "followup_ce_epoch_relative_entropy_alpha_beta_roi.yaml"
```

## Quinto batch: verifica delle ipotesi e nested CV

Il quinto batch amplia il candidato con il segnale OOF più alto finora osservato (potenza relativa + entropia spettrale) verso OE e controlla la sensibilità alla rappresentazione spaziale e all'unità di analisi. Le configurazioni sono state confrontate con l'elenco YAML dei batch precedenti: non duplicano i test già descritti in questo piano. Tutte mantengono le stesse feature e lo stesso seed nei confronti accoppiati.

| YAML | Disegno | Motivazione / limite interpretativo |
|---|---|---|
| `robust_01_epoch_oe_relative_entropy_roi.yaml` | OE, epoch, ROI, stratified | Verifica se l'associazione relativa+entropia osservata in CE è presente anche in OE. |
| `robust_02_epoch_oe_relative_entropy_channel.yaml` | OE, epoch, canali, stratified | Confronta la granularità spaziale; più feature possono aumentare rumore e overfitting. |
| `robust_03_subject_mean_oe_relative_entropy_roi.yaml` | OE, media per soggetto, ROI, stratified | Controlla se l'eventuale vantaggio OE dipende dal mantenere le epoche come righe. |
| `robust_04_subject_mean_oe_relative_entropy_channel.yaml` | OE, media per soggetto, canali, stratified | Completa il confronto 2×2 OE: unità epoch/soggetto × ROI/canali. |
| `robust_05_epoch_ce_relative_entropy_roi_nested.yaml` | CE, epoch, ROI, nested | Valuta il candidato CE con tuning interno e split esterni per paziente. |
| `robust_06_subject_mean_ce_relative_entropy_roi_nested.yaml` | CE, media per soggetto, ROI, nested | Confronta l'unità soggetto con il run nested epoch usando la medesima rappresentazione. |
| `robust_07_epoch_oe_relative_entropy_roi_nested.yaml` | OE, epoch, ROI, nested | Stima OE con tuning interno, confrontabile con il nested CE epoch. |
| `robust_08_subject_mean_oe_relative_entropy_roi_nested.yaml` | OE, media per soggetto, ROI, nested | Completa il confronto nested CE/OE × epoch/soggetto. |

I quattro run stratificati usano i sette modelli comuni, senza tuning. I quattro nested usano Logistic Elastic Net e SVM, selezionando i parametri nel ciclo interno con balanced accuracy; mantenere pochi modelli limita il costo e consente il confronto sui due candidati lineari. Nei run epoch tutti i campioni dello stesso paziente devono rimanere nello stesso fold; le metriche da confrontare sono OOF aggregate per paziente. Le configurazioni subject usano una media per soggetto e quindi non aggiungono ripetizioni artificiali.

I run nested riducono l'ottimismo dovuto al tuning dei modelli, ma **non cancellano la selezione delle ipotesi** già fatta osservando questi stessi dati. Anche il confronto di molti run lascia un rischio di winner's curse. Trattare i risultati come esplorativi; scegliere pochi candidati prima della nested CV finale e, per una conferma imparziale, usare una coorte esterna. Verificare che preprocessing, selezione di feature e soglie siano calcolati solo sui dati di training di ciascun fold.

Per eseguire il batch completo da PowerShell nella root del repository:

```powershell
.\scripts\run_screening.ps1 -ConfigPattern "robust_*.yaml"
```

Per lanciare, ad esempio, il nested epoch OE a ROI:

```powershell
.\scripts\run_screening.ps1 -ConfigPattern "robust_07_epoch_oe_relative_entropy_roi_nested.yaml"
```


## Sesto batch: combinazioni ibride delle feature CE

I risultati OOF condivisi indicano come candidati da approfondire `relative_power + spectral_entropy` (BA 0,729), `absolute_power + spectral_entropy` (0,708 con XGBoost) e, con prestazioni più contenute, l'aggiunta separata di SFR o delta/alpha (0,688 con Elastic Net). Il batch testa combinazioni non presenti come configurazioni esatte nei batch precedenti; alcune sono sottoinsiemi dei run completi già provati, perciò servono a isolare i contributi e non vanno contate come evidenza indipendente.

Tutte le prove sono epoch-level, ROI, CE e stratified (4×5, seed 42), senza tuning, con tutti e sette i modelli. Un caso aggiunge insieme CE e OE per verificare se il segnale relativo+entropia si conserva o migliora usando entrambe le condizioni.

| Configurazione | Ipotesi verificata | Possibile ragione di nessun miglioramento |
|---|---|---|
| `hybrid_ce_epoch_relative_entropy_two_ratios_roi.yaml` | Aggiunge theta/alpha e delta/alpha al candidato relativa+entropia; verifica informazione complementare dei rapporti. | I rapporti possono essere ridondanti con la potenza per banda e aumentare collinearità. |
| `hybrid_ce_epoch_relative_entropy_sfr_delta_alpha_roi.yaml` | Aggiunge insieme i due indici derivati che singolarmente avevano dato un segnale moderato. | Un guadagno individuale può essere casuale; aggiungerli insieme può introdurre rumore. |
| `hybrid_ce_epoch_absolute_entropy_sfr_delta_alpha_roi.yaml` | Combina il ramo assoluto+entropia con i due indici, come alternativa al ramo relativo. | Le misure assolute sono sensibili alla scala e gli indici potrebbero non aggiungere informazione. |
| `hybrid_ce_epoch_absolute_relative_entropy_sfr_roi.yaml` | Aggiunge SFR alla combinazione assoluta+relativa+entropia già provata. | Ridondanza e aumento di dimensionalità rispetto al guadagno atteso. |
| `hybrid_ce_epoch_absolute_relative_entropy_delta_alpha_roi.yaml` | Aggiunge delta/alpha alla stessa base assoluta+relativa+entropia. | Possibile ridondanza con bande delta e alpha già esplicite. |
| `hybrid_epoch_ce_oe_relative_entropy_roi.yaml` | Usa relativa+entropia in CE e OE insieme per ogni epoca. | Condizioni correlate e più feature; il segnale CE può diluirsi. Controllare che la costruzione delle righe abbini correttamente le condizioni. |

Il batch comprende 6 configurazioni, 42 combinazioni run-modello e 840 fit outer, senza tuning interno. I run riusano lo stesso schema di split raggruppato per paziente; per gli epoch-level riportare BA e altre metriche OOF aggregate a livello paziente. Considerare gli intervalli di confidenza e tutte le metriche, non soltanto il massimo BA. Poiché le ipotesi sono state generate dopo aver osservato i risultati, questo batch resta esplorativo e non corregge da solo la winner's curse; una stima meno ottimistica richiede una selezione inclusa nel ciclo nested e, idealmente, una coorte esterna.

Avvio da PowerShell nella root del repository:

```powershell
.\scripts\run_screening.ps1 -ConfigPattern "hybrid_*.yaml"
```

## Nuovo batch: rapporti OE isolati e variabilità dei rapporti CE

I risultati locali dei run nested OE con `relative_power + spectral_entropy` sono vicini al baseline dummy (BA circa 0,50); i test precedenti con rapporti CE aggregati o singoli non hanno mostrato un vantaggio stabile. Il batch seguente resta quindi uno screening esplorativo a parametri fissi: isola i rapporti disponibili, evita il costo del tuning nested e verifica se condizione, livello spaziale o variabilità tra finestre cambiano il quadro. Non va interpretato come conferma diagnostica.

| Configurazioni | Disegno | Ipotesi |
|---|---|---|
| `oe_{theta_alpha_ratio,delta_alpha_ratio,sfr}_{epoch,subject}_{roi,channel}.yaml` (12 file) | OE; un rapporto per run; combinazione completa di epoch/subject e ROI/channel; stratified 4×5, seed 42. | I rapporti theta/alpha e delta/alpha descrivono rallentamento spettrale relativo, mentre SFR è un indice derivato distinto. Isolarli consente di vedere se uno dei tre è diluito quando sono combinati. |
| `ce_ratios_subject_std_roi.yaml`, `ce_ratios_subject_iqr_roi.yaml` | CE; tre rapporti; soggetto/ROI; deviazione standard o intervallo interquartile tra finestre; stratified 4×5, seed 42. | Valuta se la variabilità temporale intra-soggetto aggiunge informazione al livello medio già esplorato. STD è sensibile ai valori estremi; IQR è più robusto. |

I 14 YAML producono 98 combinazioni run-modello e 1.960 fit outer, senza tuning interno. Usano gli stessi sette modelli già adottati nello screening. Le righe epoch vengono sempre separate per soggetto e le metriche vengono aggregate per soggetto. Le feature ratio sono già nel dataset canonico; non vengono introdotte trasformazioni o bande non disponibili. Confrontare BA insieme a sensibilità, specificità, ROC-AUC e intervalli bootstrap: il baseline osservato mostra che può emergere alta sensibilità con specificità nulla, quindi la BA da sola non basta.

Avvio in PowerShell dalla root del progetto:

```powershell
.\scripts\run_screening.ps1 -ConfigPattern "oe_theta_alpha_ratio_*.yaml"
.\scripts\run_screening.ps1 -ConfigPattern "oe_delta_alpha_ratio_*.yaml"
.\scripts\run_screening.ps1 -ConfigPattern "oe_sfr_*.yaml"
.\scripts\run_screening.ps1 -ConfigPattern "ce_ratios_subject_*.yaml"
```

I quattro comandi sopra coprono tutte le 14 configurazioni; avviarli in sequenza per completare il batch.

## Nuovo batch: reattività CE−OE con potenza theta/beta ed entropia

Il riferimento da approfondire è `run_20261202T164012_630974Z`: CE, epoch, ROI, potenza relativa + entropia spettrale broadband, con Logistic Elastic Net a BA OOF 0,729. I risultati successivi non hanno prodotto un miglioramento stabile, e i run nested OE sono risultati meno convincenti. Il nuovo batch mantiene quindi tuning fisso e prova un'ipotesi mirata, motivata dalla letteratura: rappresentare la variazione tra occhi chiusi e aperti, combinando potenza relativa theta/beta ed entropia spettrale broadband nella vista `CE_minus_OE`.

La scelta di theta e beta segue studi di EEG nella SM che riportano rallentamento spettrale e differenze di potenza beta; un lavoro di classificazione usa anche potenze e rapporti spettrali [studio sui descrittori EEG per MS](https://www.sciencedirect.com/science/article/abs/pii/S0010482524008138). Un'analisi di brain states ha integrato occhi aperti/chiusi e bande nella stessa rappresentazione [studio brain-states in MS](https://www.msard-journal.com/article/S2211-0348%2826%2900017-9/fulltext), e un recente studio a riposo segnala differenze di potenza beta bassa e alta in MS [studio su oscillazioni resting-state](https://doi.org/10.1016/j.msard.2026.107111). Questi lavori non convalidano direttamente la configurazione: l'ultimo distingue beta bassa e alta, mentre qui è disponibile solo il bin aggregato 13–30 Hz; inoltre il contrasto CE−OE è una semplificazione rispetto all'analisi di brain states.

| Configurazione | Unità e riepilogo | Ipotesi |
|---|---|---|
| `reactivity_epoch_relative_entropy_roi.yaml` | Epoche; ROI | Testa la reattività per finestra e aggrega le predizioni per soggetto, mantenendo la corrispondenza delle finestre CE/OE. |
| `reactivity_subject_mean_relative_entropy_roi.yaml` | Soggetto; media | Confronta la rappresentazione media diretta per soggetto con il run epoch. |
| `reactivity_subject_median_relative_entropy_roi.yaml` | Soggetto; mediana | Riduce la sensibilità a finestre estreme o artefattuali. |
| `reactivity_subject_mean_std_relative_entropy_roi.yaml` | Soggetto; media e deviazione standard | Aggiunge la stabilità della reattività tra finestre, che può distinguere un cambiamento consistente da una risposta intermittente. |

Tutti i run usano 4 fold × 5 ripetizioni, seed 42, gli stessi sette modelli e split raggruppati per soggetto. Il filtro conserva potenza relativa theta e beta e l'entropia broadband; la feature di contrasto è calcolata come CE−OE. Sono 4 configurazioni, 28 combinazioni run-modello e 560 fit outer senza tuning. Confrontare le metriche OOF per soggetto, inclusi balanced accuracy, ROC-AUC, sensibilità, specificità e intervalli bootstrap. La BA 0,729 del riferimento è una stima esplorativa selezionata dopo screening: questo batch non costituisce una conferma indipendente.

Avvio in PowerShell dalla root del progetto:

```powershell
.\scripts\run_screening.ps1 -ConfigPattern "reactivity_*_relative_entropy_roi.yaml"
```
