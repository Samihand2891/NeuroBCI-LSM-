# NeuroBCI-LSM

**EEG-based applications using spiking neural networks.**

This project explores whether a small spiking reservoir can extract useful information from EEG while keeping neuron count, connectivity and readout training manageable. The current application is a three-class motor imagery classifier: **rest, imagined left-fist movement and imagined right-fist movement**.

The dataset, application, encoder, architecture and parameters remain experimental. The aim is to find the **smallest reservoir with competitive validation performance**. The number 36 in the original project folder is a historical reference, not a required network size.

**Current checkpoint:** saved local notebook outputs cover preprocessing, encoding, a 12-neuron reservoir, feature extraction, subject-specific readouts and R12 evaluation. Larger reservoir sizes and adaptive inhibitory weights have not yet been evaluated in these notebooks.

## Pipeline

```mermaid
flowchart LR
    A[EEG recordings] --> B[Average reference and 8–30 Hz filter]
    B --> C[Three-second C3 / Cz / C4 windows]
    C --> D[R04 normalization and delta encoding]
    D --> E[Six counted UP / DOWN streams]
    E --> F[Fixed recurrent LIF reservoir]
    F --> G[Whole-trial or 100 ms spike counts]
    G --> H[Subject-specific scaler and logistic regression]
    H --> I[Rest / Left imagery / Right imagery]
```

The reservoir changes its internal voltage and current states during a trial. Its input and recurrent weights stay fixed in the recorded experiment. Only the final classifier is fitted to class labels. Each independent trial starts from the same initial reservoir state.

## Dataset and preparation

The current pilot uses the [PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/) through MNE's EEGBCI interface.

| Item | Current experiment |
|---|---|
| Participants | S001–S008 |
| Runs | R04, R08, R12: imagined left/right fist tasks with rest intervals |
| Sampling | 160 Hz; one EEG sample every 6.25 ms |
| Labels | T0 → 0: Rest; T1 → 1: Left imagery; T2 → 2: Right imagery, for these selected runs |
| Referencing | Average reference over the available full EEG montage before selecting channels |
| Filtering | Offline zero-phase FIR, 8–30 Hz, applied separately to each continuous run |
| Model channels | C3, Cz, C4 |
| Window | First three seconds of each sufficiently long annotation; 480 samples |
| Saved preprocessing output | 24 recordings; 720 windows; shape `(720, 3, 480)`; zero excluded intervals in the recorded run |
| Encoder normalization | Per-subject, per-channel mean and standard deviation fitted on R04 only |

The 24-recording count table in the preprocessing notebook verifies coverage. The earlier exploration notebook's saved annotation bar chart contains only S001, so that chart is not used as evidence for all eight subjects. The zero-phase preprocessing is an offline pipeline; a streaming application will need a causal filtering design.

### Raw EEG and frequency content

![Three-second raw EEG examples for rest, left imagery and right imagery at C3, Cz and C4](docs/figures/raw_eeg_classes.png)

**Read this plot:** columns are classes, rows are electrodes, and voltage is shown over three seconds. These S001/R04 examples show signal variability; visual differences in individual traces do not establish class separability.

![Mean class power spectra at C3, Cz and C4 for S001 R04](docs/figures/class_power_spectra.png)

**Read this plot:** power spectral density shows how signal power is distributed across frequency, averaged over windows for each class. The shaded 8–30 Hz range identifies the chosen preprocessing band. These curves represent one recording rather than a population result.

### Effect of preprocessing

![Original and average-referenced 8–30 Hz EEG for the same rest interval](docs/figures/preprocessing_comparison.png)

**Read this plot:** gray and blue traces show the same samples before and after referencing and filtering. Reduced amplitude reflects both operations. This comparison does not demonstrate that every artifact was removed.

## Spike encoding

The Brian2 delta encoder maintains a reference for each normalized electrode signal. A rise of at least the threshold emits UP counts; a fall emits DOWN counts. The reference moves by the number of complete threshold crossings.

| Setting | Implemented value |
|---|---|
| Crossing threshold | 0.5 normalized units |
| Simulation grid | 1 ms; EEG sample times map to the first available simulation bin |
| Stream order | C3 UP, C3 DOWN, Cz UP, Cz DOWN, C4 UP, C4 DOWN |
| Per-trial output | Six count streams × 3,000 bins |
| Batch output | `(720, 6, 3000)` with 971,084 threshold-crossing events in the saved run |
| Multiple crossings | Preserve the count; a count of two contributes twice the input increment |

UP and DOWN identify changes in EEG amplitude. Both are delivered through positive input weights; DOWN does not mean an inhibitory reservoir neuron.

![Normalized EEG, tracked delta references and encoded events](docs/figures/delta_encoding.png)

**Read this plot:** the reference follows the signal in threshold-sized steps. This saved demonstration uses **threshold 1.0**, as its title states; the later full-batch encoding uses **0.5**. Event timing describes when the signal moved far enough from that reference. The raster marks occupied event bins and does not show crossing multiplicity; counts are not interchangeable with the number of occupied bins.

## Implemented reservoir

| Parameter | Recorded 12-neuron experiment |
|---|---|
| Simulator | Brian2, NumPy backend; recorded Colab version 2.11.0 |
| Neuron model | Dimensionless LIF voltage with exponentially decaying synaptic drive |
| Population | 10 excitatory and 2 inhibitory neurons |
| Outgoing sign | Fixed per neuron |
| Recurrent input per target | Five distinct excitatory sources and one inhibitory source; no self-connections |
| Recurrent connections | 72; random seed 42 |
| EEG input per target | One randomly selected UP or DOWN stream from each electrode |
| Input connections | 36; random seed 43 |
| Total logical connections | 108, excluding readout weights |
| Membrane / synaptic time constants | 10 ms / 20 ms |
| Refractory period | 5 ms; voltage held during refractory, synaptic drive continues decaying |
| Threshold / reset | 1 / 0 |
| Recurrent strengths | Excitatory +0.2; inhibitory −0.4 |
| Input strength | +0.5 per crossing event |
| Recurrent / input delay | 1 ms / 0 ms |
| Integration | Euler method, 1 ms step |
| Trial handling | Restore initial dynamic state before each independent trial |

The model integrates `dv/dt = (-v + I_syn) / tau_m` while available to fire, and decays `I_syn` with its 20 ms time constant. Input and recurrent arrivals increment that drive. Weights are normalized model quantities, not measured physical currents.

<details>
<summary>Single-neuron integration, firing and reset checkpoint</summary>

![Synthetic LIF input and membrane-voltage test](docs/figures/lif_neuron.png)

The saved neuron notebook reports a passing integration, firing, reset, refractory-suppression and leakage check. Its early single-neuron stimulus test is separate from the final EEG reservoir configuration.

</details>

### EEG input to reservoir response

![Encoded EEG input, reservoir raster, membrane states and synaptic drive](docs/figures/eeg_reservoir_response.png)

**Read this plot:** input events produce synaptic drive, which the neurons integrate until threshold and reset. The shaded final 100 ms is a zero-input observation period; its spikes are excluded from classifier features.

![Per-neuron time-binned activity and mean firing rates during the EEG trial](docs/figures/reservoir_activity.png)

**Observed checkpoint:** the S001/R04 example produced **4,509 spikes during three seconds**, with 13 additional tail spikes. Mean activity was **125.25 spikes/s per neuron**. Similar mean rates motivate checking temporal diversity and gain; this example alone cannot establish saturation or useful class separation.

<details>
<summary>Zoom into direct input, spikes, voltage and fading drive</summary>

![Aligned input increments, raster, membrane and combined drive in a short time window](docs/figures/reservoir_timing_zoom.png)

Direct input increments and combined synaptic drive differ: the latter also contains recurrent contributions and decay. Voltage samples recorded after reset may sit below threshold even at spike times.

</details>

## Features, readout and evaluation

Two feature representations use exactly the same trial replays:

| Representation | Shape per trial | Information retained |
|---|---|---|
| Whole-trial counts | 12 | Total spikes from each neuron during the three-second input |
| 100 ms binned counts | 360 | Thirty consecutive windows × 12 neurons, flattened in time-window-first order |

The saved development batch contains **240 R04 trials and 240 R08 trials**. Binned counts sum to whole-trial counts for each neuron. Reference replay checks compare both feature vectors against an archived R04 trial.

For each subject and representation, the readout fits a **StandardScaler → L2 logistic regression** pipeline. R04-only stratified cross-validation selects regularization from `C = 0.001, 0.01, 0.1, 1, 10` by log loss; scaling is fitted inside each fold. The recorded classifier uses default class weighting. R08 selects the representation by mean balanced accuracy. R12 evaluates the saved **R04-fitted** pipelines, without refitting on R08.

### Recorded results

These numbers are transcribed from saved local notebook outputs, not a newly executed training run. Each subject contributes equally to the reported means.

| Representation | R08 balanced accuracy | R08 macro F1 | R12 balanced accuracy | R12 macro F1 |
|---|---:|---:|---:|---:|
| Whole-trial counts | 37.96% | 0.2957 | 38.52% | 0.2932 |
| **100 ms bins** | **43.78%** | **0.3930** | **42.70%** | **0.3583** |

Binning improved mean balanced accuracy by **5.82 percentage points on R08** and **4.18 points on R12**. It also increased mean log loss: **1.3674 → 1.4509 on R08**, and **1.5234 → 1.6444 on R12**. Better class predictions did not produce better probability estimates by this measure; S006 deserves inspection.

![Per-subject validation balanced accuracy and log loss for both feature representations](docs/figures/r08_readout_comparison.png)

**Read this plot:** performance varies by subject, and more temporal features do not improve every subject. Binned features were chosen from R08 before evaluating R12.

![R12 confusion matrices pooled across subjects and for one selected subject](docs/figures/r12_confusion.png)

**Read this plot:** rows are true classes and columns are predicted classes. Diagonal entries are correct predictions. Inspect class-specific failures alongside mean scores; several subjects have binned R12 balanced accuracy near the three-class reference of 33.33%.

<details>
<summary>R08 confusion matrices for one subject</summary>

![R08 subject confusion matrices for whole-trial and binned readouts](docs/figures/r08_subject_confusion.png)

</details>

### Classical baseline and comparison limits

The CSP–LDA notebook reports mean R12 accuracy **50.0%**, balanced accuracy **47.2%** and macro F1 **0.434**. Its selected CSP component count comes from R08, and it is refitted on **R04 + R08** before R12. The reservoir readouts above were fitted on **R04 only**, so these recorded results use different training amounts and are not a controlled comparison of architectures.

<details>
<summary>Recorded CSP–LDA R12 confusion matrix</summary>

![Classical CSP–LDA confusion matrix on R12](docs/figures/csp_lda_confusion.png)

</details>

R12 has already been inspected. Further changes guided by these results are exploratory; a fresh evaluation partition is needed for a final independent performance claim. This pilot measures later-run classification for known participants, not generalization to unseen people. Firing rates and connection counts describe computational activity, not measured hardware energy or latency.

## Notebook order and reproduction

Open notebooks from GitHub in Google Colab, mount Drive, and use the exact archive paths printed by the preceding stages. Variables do not transfer between notebooks. Following a runtime reset, rerun setup and required cells in order.

| Order | Notebook with saved execution outputs | Purpose |
|---:|---|---|
| 0 | [00_setup.ipynb](notebooks/00_setup.ipynb) | Repository, packages and Drive folders |
| 1 | [1_Dataset_exploration.ipynb](notebooks/1_Dataset_exploration.ipynb) | Recordings, annotations and raw signals |
| 2 | [2_Signal_Analysis.ipynb](notebooks/2_Signal_Analysis.ipynb) | Class power spectra |
| 3 | [3_Preprocessing.ipynb](notebooks/3_Preprocessing.ipynb) | Full-run filtering and saved EEG windows |
| 4 | [4_Baseline_.ipynb](notebooks/4_Baseline_.ipynb) | CSP–LDA comparator |
| 5 | [5_spike_encoding.ipynb](notebooks/5_spike_encoding.ipynb) | Delta encoding and saved counts |
| Checkpoint | [Neuron_model.ipynb](notebooks/Neuron_model.ipynb) | Synthetic single-neuron checks |
| 6 | [6_SNN_Reservoir.ipynb](notebooks/6_SNN_Reservoir.ipynb) | Reservoir construction and one EEG replay |
| 7 | [7_Feature_Extraction.ipynb](notebooks/7_Feature_Extraction.ipynb) | R04/R08 batch features |
| 8 | [8_Readout.ipynb](notebooks/8_Readout.ipynb) | Readout fitting and R08 selection |
| 9 | [9_Evaluation.ipynb](notebooks/9_Evaluation.ipynb) | Replay and scoring on R12 |

The repository also contains [08_features.ipynb](notebooks/08_features.ipynb), [09_readout.ipynb](notebooks/09_readout.ipynb) and [10_evaluation.ipynb](notebooks/10_evaluation.ipynb). These are alternate prepared versions without saved execution outputs in this snapshot. Some internal instructions retain that older numbering; follow artifact names and the table above when tracing the recorded run.

Setup currently includes a cell that reads `Context.md`, which is absent from this local snapshot. Skip that documentation-preview cell or restore the context file. The saved package-upgrade output also contains a NumPy/Numba compatibility warning. Match the versions recorded in the feature and readout archives, restart after version changes, and use the evaluation notebook's version checks. `requirements.txt` lists the broad dependencies but does not lock a reproducible environment.

### Persistent data on Drive

```text
/content/drive/MyDrive/NeuroBCI-LSM/
├── datasets/
│   ├── raw/                        # Cached EDF recordings
│   └── processed/
│       ├── mi_3class_<timestamp>/  # EEG windows, metadata and settings
│       ├── brian2_delta_<timestamp>/ # Count streams and normalization
│       ├── reservoir_trials/      # Reference replay archives
│       ├── reservoir_features/    # Development feature matrices
│       └── readouts/              # Pipelines, config and R12 results
├── checkpoints/                   # Includes classical baseline models
├── results/
│   ├── figures/
│   └── metrics/
└── logs/
```

EDF data, Drive archives and fitted models are not included in this checkout. The notebook outputs record checks and scores from earlier Colab execution; they cannot replace the source archives when rerunning the experiment.

### README figure provenance

All twelve figures above are exported unchanged from embedded PNG outputs in the source notebooks. [manifest.json](docs/figures/manifest.json) records notebook paths, zero-based cell indices, execution counts and SHA-256 hashes. Saved outputs may become stale after notebook code changes; rerun the relevant notebook in Colab before refreshing the figures.

To refresh the README images from saved outputs, run **`python resources/export_readme_figures.py`**. This standard-library utility executes no notebook cells and requires no EEG data. The `.gitignore` explicitly includes this README and ChangeLog/Decisions/Flow while retaining the broader exclusion for other Markdown notes.

## Ongoing work and optimization log

Use **Planned / Ongoing / Blocked / Complete** for status. Record the changed variable, fixed comparison settings and validation evidence before promoting an experiment. The planned size sweep is **12, 24, 36, 72, 128** with multiple wiring seeds; the smallest competitive size has not yet been established.

| Work / optimization | Status | Change or hypothesis | Validation evidence / success criterion | Next step / blocker | Updated |
|---|---|---|---|---|---|
| 12-neuron reference experiment | Complete — saved outputs inspected | Fixed reservoir; whole-trial vs 100 ms counts | R08 balanced accuracy 43.78%; R12 42.70% for bins | Preserve archive/config as the reference | Fill date |
| Current focus | **Ongoing — fill in** | What am I working on now? | Metric, plot or checkpoint I will use | Next concrete action | Fill date |
| Input gain and activity diversity | Planned | Change gain while retaining wiring and other parameters | R04 firing distributions; R08 balanced accuracy and log loss | Check whether similar mean rates hide useful temporal differences | Fill date |
| Inhibitory strength / target calibration | Planned | Compare uniform inhibition with stronger inhibition at persistently active targets | Fit calibration on training data; retain class-selective activity | Define and record the rule before running | Fill date |
| Reservoir size and seed sweep | Planned | 12 / 24 / 36 / 72 / 128 neurons; fixed six recurrent inputs per neuron | Mean and variability across subjects/seeds; synapses and spikes | Define competitive-score tolerance; compare matched configurations | Fill date |
| Temporal feature resolution | Planned | Compare whole-trial counts with alternative bin durations | R08 balanced accuracy, macro F1, log loss and readout size | Keep split and reservoir fixed | Fill date |
| Matched classical comparison | Planned | Match development training amount and selection protocol | CSP–LDA vs reservoir on equivalent partitions | Current baseline and reservoir use different fitting data | Fill date |
| Independent final evaluation | Planned | Freeze choices before using a fresh partition | Predeclared balanced accuracy and per-class recall | Choose untouched data; current R12 is exploratory | Fill date |
| My next optimization | Fill status | Parameter / reason | Before → after, with run ID and seed | Next action | Fill date |
