# Slide-by-Slide Presentation Script, ASCII Figures & Mathematical Formulations

**Deck:** `Data Preprocessing Verification & Integrity Audit for Dynamic Plant-Pollinator TGNN Link Prediction` (11 Slides)  
**Presenter Institution:** Department of Computer Science & Engineering, University of Kalyani  
**Target Pacing:** ~8 to 10 minutes total (~45-60 seconds per slide) + Q&A  

---

## Quick Timing & Narrative Arc

```text
[Slides 1-3: Context & Pipeline]  -->  [Slides 4-8: The 5 Audit Discrepancies]  -->  [Slides 9-11: Fix, Verification & Roadmap]
     (~2.0 minutes)                            (~4.5 minutes)                              (~2.5 minutes)
"What is the dataset & why audit?"    "What hidden flaws break TGNNs?"              "How we fixed it & what comes next"
```

---

## SLIDE 1: Title Slide

### On the Slide
- Title: *Data Preprocessing Verification & Integrity Audit for Dynamic Plant-Pollinator TGNN Link Prediction*
- Subtitle: *Ensuring Mathematical Validity & Leakage-Free Benchmarks for Our Proposed Temporal GNN*
- Affiliation: *Department of Computer Science & Engineering, University of Kalyani*

### What to Say (Opening -- ~20 seconds)
> "Good morning/afternoon Professor. Today I am presenting our verification and integrity audit of the preprocessed plant-pollinator temporal dataset from Ghosh & Mukhopadhyay. Before designing and claiming results for a new Temporal Graph Neural Network, we audited whether the preprocessed event stream actually satisfies the mathematical assumptions of continuous-time TGNNs -- and we fixed the critical data leakage and evaluation gaps we uncovered."

---

## SLIDE 2: Big-Picture Motivation & Subtask Role

### On the Slide
- Core Philosophy: *"Garbage in, garbage out" -- flawed data yields invalid metrics.*
- Ultimate Goal: *Propose a novel Temporal Graph Neural Network (TGNN).*
- Prerequisite: *Verify preprocessing to prevent data leakage and structural corruption.*

### ASCII Diagram (Mental Model to Point To)
```text
+-----------------------+      +-----------------------+      +-----------------------+
| Raw Field Surveys     | ---> | Published 8-Stage     | ---> | TGNN Model Training   |
| (H.J. Andrews LTER)   |      | Preprocessing         |      | & Link Prediction     |
+-----------------------+      +-----------------------+      +-----------------------+
                                          |
                              [ OUR AUDIT CHECKPOINT ]
                     Does the stream satisfy TGNN math?
                     - Strict chronological splits?
                     - Continuous dt > 0?
                     - Realistic negative edges?
```

### What to Say (~35 seconds)
1. **[Point to Core Philosophy]:**
   > "Our guiding principle is simple: garbage in, garbage out. Even the strongest GNN will produce misleading numbers if the preprocessed data leaks future labels or breaks temporal continuity."
2. **[Point to Research Objectives]:**
   > "Our ultimate research goal is to propose a novel TGNN for plant-pollinator link prediction. As an essential prerequisite before training that model, we verified the published preprocessing pipeline and discovered five major discrepancies that invalidate naive benchmarks."
3. **[Transition to Slide 3]:**
   > "Let me briefly summarize what was preprocessed in that baseline pipeline."

---

## SLIDE 3: Pipeline Overview -- What Was Preprocessed

### On the Slide
- **Dataset:** H.J. Andrews LTER field surveys (`2011-2018, 2021`).
- **Pipeline Stages:** 8-stage algorithm including data harmonization and event stream assembly.
- **Preprocessed Output:** `20,025` positive events and `13,917` unassociated negative survey rows.

### ASCII Formulation & Data Flow
```text
Raw Inputs:
  SA02601_v6.csv (74,942 visitation rows)  --+
                                             +--> Algorithms 1-8 --> Processed Stream:
  SA02602_v5.csv (23,642 flowering rows)   --+      (147 plants x 800 pollinators)

Positive Event Tuple (Algorithm 7):
  e_i = (tau_i, plant_id, pollinator_id, c_i)        [N = 20,025 events, 4,532 unique pairs]
    where:
      tau_i = (date_i - t_0).days                    [integer days in 0..3,662]
      c_i   = confidence_posterior * confidence_flowering   [edge weight in [0, 1]]

Negative Survey Table (Algorithm 2, PPI_STATUS = 0):
  E0 = { (PLOT_ID, YEAR, WATCH, date) }              [13,917 rows / 1,389 watches; NO species IDs]
```

### What to Say (~45 seconds)
1. **[Point to DATASET]:**
   > "The underlying data comes from 10 years of H.J. Andrews meadow surveys covering 147 plant species and 800 pollinator taxa -- where a pollinator is a bee, hoverfly, butterfly, or beetle visiting a flower."
2. **[Point to PIPELINE STAGES]:**
   > "Ghosh & Mukhopadhyay's 8-stage pipeline harmonizes the visitation and flowering CSVs, uses a Poisson N-mixture model to correct for imperfect pollinator detection (`p_hat = 0.15`), multiplies by flowering intensity to get an edge weight `c`, and outputs a temporal event stream."
3. **[Point to PREPROCESSED OUTPUT]:**
   > "That produces `20,025` positive weighted events and `13,917` negative survey rows (`1,389` watch sessions). Notice the key phrase here: **unassociated** negative rows -- they contain no plant or pollinator IDs. Next, let's look at how we audited this output."

---

## SLIDE 4: Audit Methodology -- How We Verified the Preprocessing

### On the Slide
- `01` Temporal Degeneracy (measuring zero-interval transitions)
- `02` Boundary Leakage (checking exact calendar date intersections)
- `03` Hiatus Stress Testing (evaluating memory decay across a 1,049-day gap)
- `04` Topological Turnover (profiling inductive link distributions)
- `05` Negative Sampling (formulating 3-tier grounded structural negatives)

### ASCII Audit Matrix (5 Verification Checks)
```text
Check | Module (`src/tgnn_discrepancy/`) | Core Diagnostic Metric
------+----------------------------------+-------------------------------------------------
  01  | audit_temporal.py                | Z = frac(delta_tau == 0); Permutation AP spread
  02  | audit_splits.py                  | P_leak = Pairs(Split_A[date*]) ^ Pairs(Split_B[date*])
  03  | audit_temporal.py                | Delta_hiatus = AP(2018) - AP(2021) across 1,049d gap
  04  | audit_topology.py                | Recurrent vs Semi-Novel vs Inductive edge AP
  05  | audit_negatives.py               | Delta_NRG = AP(Random) - AP(Co-active Meadow-Year)
```

### What to Say (~40 seconds)
> "To test whether a TGNN can legitimately run on these `20,025` events, we built an automated five-part audit suite (`src/tgnn_discrepancy/`). First, we checked timestamp granularity; second, we checked train/val/test boundaries for leaked edges; third, we stress-tested model memory across the 2019-2020 survey gap; fourth, we measured how many test pollinators are completely new to the model; and fifth, we tested how realistic negative sampling changes evaluation scores. Let's walk through what each check found."

---

## SLIDE 5: Discrepancy 1 -- Zero-Interval Degeneracy & Permutation Sensitivity

### On the Slide
- **Key Audit Finding:** `98.95%` of consecutive transitions have `Delta_tau = 0`.
- **Encoding Failure:** Continuous time encoding collapses when event intervals vanish into zero-length deltas.
- **Empirical Performance Impact:** Arbitrary intra-day event shuffling swings test Average Precision (AP) by `0.015` across permutation trials.

### ASCII Formula & Chart
```text
1. Elapsed Time & Time Encoding Formula:
     tau = (date - t_0).days             [Resolution = 1 whole day]
     dt  = tau[i] - tau[i-1]
     Phi(dt) = cos(w * dt + b)           [Time2Vec encoding in TGN/TGAT/JODIE]

   When dt = 0:
     Phi(0)  = cos(b)                    [CONSTANT! Time signal disappears]

2. Empirical Distribution (20,025 events across ONLY 210 active days):
     Mean events per active day = 95.4   (Max on one day = 318 events)
     dt = 0 transitions:  [##################################################] 98.96% (19,816)
     dt > 0 transitions:  [#                                                 ]  1.04% (   209)

3. Intra-Day Permutation Variance (shuffling events that share identical tau):
     Test AP across 5 random seeds:  0.8723  <--[====|====]-->  0.8873   (Spread = 0.0151)
```

### What to Say (~50 seconds)
1. **[Point to 98.95% Delta_tau = 0]:**
   > "Our first finding is Timestamp Degeneracy. Because `tau` is measured in whole calendar days, all watches recorded on the same day receive the exact same timestamp. Across 10 years, there are only 210 active survey days, averaging 95 events per day and up to 318 events on a single day -- meaning **98.95%** of consecutive transitions have `delta_tau = 0`."
2. **[Point to Encoding Failure]:**
   > "Continuous-time TGNNs rely on `Phi(dt) = cos(w * dt + b)` to model temporal decay. Whenever `dt = 0`, that time encoding collapses to a constant `cos(b)`."
3. **[Point to Empirical Performance Impact]:**
   > "Worse, the ordering of 100 events inside the same day is just an arbitrary artifact of CSV sorting. When we shuffled only the intra-day order across random seeds, test AP swung by `0.015` (`0.872` to `0.887`) -- proving the baseline GRU memory was overfitting to arbitrary file row order rather than physical time."

---

## SLIDE 6: Discrepancy 2 -- Split Boundary Data Leakage

### On the Slide
- **Methodological Flaw:** Partitioned by event count, not calendar dates.
- **Leakage Event 01:** `28 Identical Pairs` leaked on `2017-07-14` (Train/Val).
- **Leakage Event 02:** `31 Identical Pairs` leaked on `2018-07-03` (Val/Test).

### ASCII Diagram & Formulation
```text
Original Algorithm 8 (Count-Based Slicing):
  train_end = floor(0.8 * 20025) = 16020
  val_end   = floor(0.9 * 20025) = 18022

What happened at the exact cut indices:

  ... | 2017-07-14 (tau = 2194)            | ... | 2018-07-03 (tau = 2548)            | ...
      | [72 events]   /  [159 events]      |     | [157 events]  /  [92 events]       |
      |   IN TRAIN   /     IN VAL          |     |    IN VAL    /     IN TEST         |
      +-------------/----------------------+     +-------------/----------------------+
                   ^                                          ^
       28 IDENTICAL PAIRS LEAK!                   31 IDENTICAL PAIRS LEAK!
       (e.g., POTEGRAC->APISMELL)                 (e.g., COLLPARV->BOMBMIXT)
       max(tau_train) == min(tau_val)             max(tau_val) == min(tau_test)
```

### What to Say (~45 seconds)
1. **[Point to Methodological Flaw]:**
   > "The original paper's Algorithm 8 claimed to create a leakage-safe split by slicing at 80% and 90% of the cumulative event count. However, slicing by row count cut straight through the middle of two active survey days."
2. **[Point to Leakage Events 01 & 02]:**
   > "On `2017-07-14`, 72 events fell into Train and 159 fell into Validation, leaking **28 identical plant-pollinator pairs** across the boundary on the same afternoon. Similarly, on `2018-07-03`, **31 identical pairs** leaked across Validation and Test."
3. **[Impact]:**
   > "In a memory-based TGNN, the model updates node memory on those pairs during Train/Val and is immediately tested on the exact same pairs that same day with `dt = 0`, violating split independence and inflating pre-hiatus scores."

---

## SLIDE 7: Discrepancy 3 -- The 1,049-Day Hiatus & 32% AP Collapse

### On the Slide
- **Pre-Hiatus (2018):** `0.876 AP` (1,740 events)
- **Post-Hiatus (2021):** `0.596 AP` (263 events)
- **Performance Impact:** `-32.0%` collapse masked by aggregates.

### ASCII Timeline, Formula & Bar Chart
```text
1. Why the Hiatus Exists (2019-2020 = 0 surveys):
   ... [2018: 2,642 events, ends tau=2583] ----( 1,049 DAYS SILENT )----> [2021: 263 events, tau=3632..3662]

2. Why the Aggregate Test Score Masked It (6.62 : 1 Ratio):
   events_test.csv = [ 1,740 events from 2018 (86.9%) | 263 events from 2021 (13.1%) ]
   AP_reported ~ (1740 * 0.8759 + 263 * 0.5958) / 2003  (dominated by 2018!)

3. Why TGNNLite Collapses Mathematically at tau >= 3632:
   dt_u = tau_2021 - last_update[u] >= 1,049 days   (99% of training dt <= 1 day!)
   Phi(dt_u) = cos(w * 1049 + b)                    --> Out-of-distribution phase noise
   h_u(2021) = frozen 2018 GRU vector               --> Stale across 3 winters!

4. Empirical Collapse (`TGNNLite`):
   2018 Pre-Hiatus : AP = 0.8759 [############################################]  AUC = 0.8796
   2021 Post-Hiatus: AP = 0.5958 [##############################              ]  AUC = 0.6822
   Collapse Formula: Delta_hiatus = (0.8759 - 0.5958) / 0.8759 = 32.0% AP drop
```

### What to Say (~60 seconds)
1. **[Point to Pre-Hiatus vs Post-Hiatus]:**
   > "Discrepancy 3 is one of our most critical findings. No field surveys were conducted in 2019 or 2020, leaving a **1,049-day hiatus** between August 2018 and June 2021. Because Algorithm 8 put both 2018 and 2021 into the single Test set, we split the evaluation chronologically before and after the gap."
2. **[Point to -32.0%]:**
   > "In 2018, the baseline `TGNNLite` achieves `0.876 AP`. After the 3-year gap in 2021, performance collapses to `0.596 AP` -- a **32% drop**, barely above a `0.50` random coin flip. Because 2018 has 1,740 events while 2021 has only 263, reporting one aggregate test AP completely hid this collapse."
3. **[Explain Why]:**
   > "Biologically, individual pollinators live weeks to months -- they do not survive three winters. Mathematically, the GRU hidden state stays frozen for 1,049 days while `TimeEncode(dt >= 1049)` receives out-of-distribution time gaps."

*(Quick reminder if Professor asks "What is AP / ROC-AUC?": AP is Area under Precision-Recall -- `0.50` is random guessing on 1:1 positives/negatives, `1.0` is perfect; ROC-AUC is the probability a true interaction scores higher than a negative.)*

---

## SLIDE 8: Discrepancy 4 & 5 -- Inductive Turnover & The Negative Realism Gap

### On the Slide
- **Discrepancy 04 (Inductive Turnover):** `56.9%` unseen test pollinators (`78 / 137`); recurrent pairs score `0.937 AP`, novel/inductive pairs drop to `0.776 AP`.
- **Discrepancy 05 (Negative Realism Gap):** `-0.218 AP` performance drop (`0.879 -> 0.661`).

### ASCII Breakdown & 3-Tier Formula
```text
DISCREPANCY 4 -- Test Set Topological Breakdown (2,003 events):
  Recurrent (pair seen in train)       : 1,256 events (62.7%) -> AP = 0.9368, AUC = 0.9491
  Semi-Novel (nodes seen, new pair)    :   172 events ( 8.6%) -> AP = 0.8618, AUC = 0.8599
  Inductive (unseen node; 56.9% polls) :   575 events (28.7%) -> AP = 0.7760, AUC = 0.7504
  Generalization Gap: 0.9368 - 0.7760 = 0.1608 (-16.1 AP points)

DISCREPANCY 5 -- 3-Tier Negative Evaluation Protocol:
  Tier 1 (Uniform Random):    Sample any bug from all 800 species       -> AP = 0.8789 (Too Easy)
  Tier 2 (Co-Active Meadow):  Sample bugs active in SAME meadow & year  -> AP = 0.6613 (Realistic)
  Tier 3 (Grounded Empty E0): Pair blooming plants in empty watches     -> 24,942 grounded edges
                              with co-active meadow-year pollinators

  Negative Realism Gap: Delta_NRG = AP_Tier1 - AP_Tier2 = 0.8789 - 0.6613 = 0.2176 (-21.8%!)
```

### What to Say (~55 seconds)
1. **[Point to Discrepancy 04]:**
   > "Discrepancy 4 is high species turnover. **56.9%** of pollinator taxa in the test set never appeared during the 7-year training period. While recurrent pairs score `0.937 AP` through memorization, events with unseen inductive species drop by 16 points to `0.776 AP`."
2. **[Point to Discrepancy 05 -- clarify Tier 2 vs Tier 3 smoothly!]:**
   > "Discrepancy 5 is the Negative Realism Gap. Recall from Slide 3 that the published negative file has no species IDs, so the baseline training script discarded it and tested against uniform random negatives from all 800 Oregon species -- scoring `0.879 AP`. When we instead evaluate partner choice against **ecologically co-active pollinators present in the same meadow and year** (our Tier 2 protocol), AP drops by `0.218` down to `0.661`. This shows uniform random negatives artificially inflate performance."

---

## SLIDE 9: The Solution -- Corrected Preprocessing & Certified Dataset

### On the Slide
- **Leakage-Free Splits:** `15,948` Train / `2,166` Val / `1,911` Test (strict date separation)
- **Grounded Negatives:** `24,942` verified non-interaction candidate edges
- **Quality Assurance:** `29` automated tests passed cleanly

### ASCII Before-vs-After Algorithm Comparison
```text
1. ALGORITHM 8 FIX (src/tgnn_discrepancy/audit_splits.py):
   BEFORE (Row-Count Cut):     events[0 : 0.8N]  -->  Split mid-day (59 pairs leaked)
   AFTER  (Whole-Day Cutoff):  Group by (tau, date), pick cutoffs closest to 80/10/10

   Strict Separation Invariant Verified:
     Train: 15,948 events (2011-07-12 to 2017-07-13), max(tau) = 2193
                                                                   ^ STRICT (<)
     Val:    2,166 events (2017-07-14 to 2018-07-03), min(tau) = 2194, max(tau) = 2548
                                                                                   ^ STRICT (<)
     Test:   1,911 events (2018-07-05 to 2021-07-21), min(tau) = 2550
     --> Cross-boundary leaked pairs = ZERO (0).

2. STRUCTURAL NEGATIVES FIX (src/tgnn_discrepancy/audit_negatives.py):
   Empty Sessions (PPI_STATUS=0: PLOT_ID, YEAR, WATCH, date)
        INNER JOIN with flw_conf.csv (blooming plants on that plot/watch)
        PAIR WITH co-active pollinators in (meadow = PLOT_ID[:3], YEAR)
   --> Materialized 24,942 concrete (date, plant_id, pollinator_id) negative edges!
```

### What to Say (~50 seconds)
1. **[Point to Leakage-Free Splits]:**
   > "Importantly, we did **not** alter or delete any biological observations -- all 20,025 events remain intact. Instead, we modified Algorithm 8 to enforce **strict calendar-date boundaries**. Now `max(tau_train) = 2193` is strictly less than `min(tau_val) = 2194`, and `max(tau_val) = 2548` is strictly less than `min(tau_test) = 2550`. Zero days are split, eliminating all 59 leaked pairs while keeping ~80/10/10 volume."
2. **[Point to Grounded Negatives]:**
   > "Second, we resolved the missing-species problem in `PPI_STATUS=0` by joining empty watch sessions with the flowering survey (`flw_conf.csv`) to identify which flowers were actually blooming in that plot, and pairing them with co-active pollinators in that meadow -- producing `24,942` concrete grounded negative edges."
3. **[Point to Quality Assurance]:**
   > "Finally, all split invariants, detectors, and negative materialization routines are verified by 29 automated pytest checks."

---

## SLIDE 10: Subtask Conclusion & Milestone Summary

### On the Slide
- **Certified Benchmark:** Corrected splits exported for model training.
- **Integrity Guaranteed:** Eliminated split boundary leakage and established grounded structural negatives.
- **Solid Foundation:** Ensures upcoming experimental results are scientifically valid.

### ASCII Pipeline Verification Summary
```text
Raw LTER CSVs --> Ghosh & Mukhopadhyay --> Our Audit & Fixes --> Clean Benchmark (`data/processed/corrected/`)
                    (5 hidden flaws)       (Zero raw edits)      - events_train_clean.csv (15,948)
                                                                 - events_val_clean.csv   ( 2,166)
                                                                 - events_test_clean.csv  ( 1,911)
                                                                 - grounded_structural_negatives.csv (24,942)
```

### What to Say (~30 seconds)
> "To conclude this verification phase: we now have a certified, leakage-free benchmark in `data/processed/corrected/` alongside grounded structural negatives. This guarantees that when we train and compare TGNN models going forward, any performance gains come from genuine temporal modeling -- not boundary leakage or unrealistic random negatives."

---

## SLIDE 11: Ultimate Project Goal -- Proposed TGNN Architecture

### On the Slide
- **Primary Objective:** Develop and benchmark our proposed TGNN algorithm.
- **Key Architectural Innovations:**
  1. *Hiatus-Resilient Temporal Encoding*
  2. *Inductive Trait Aggregation*
  3. *Confidence-Weighted Optimization*
- **Target Deliverables:** Comprehensive ablation studies and rigorous benchmark comparisons against existing baseline models.

### ASCII Baseline Proof & Architectural Roadmap
*(Use these real numbers from `tgnn_suitability_benchmark.json` if the Professor asks how existing TGNN baselines perform on the corrected data!)*

```text
Preliminary Suitability Benchmark on Corrected Dataset (`scripts/benchmark_tgnn_suitability.py`):

  Architecture     Paradigm             Test AP   Grounded Neg AP   Hiatus Drop (2018->2021)
  --------------   ------------------   -------   ---------------   ------------------------
  TGN / JODIE      Memory + Trajectory   0.9400       0.7788         +3.52% (Stabilized!)
  TGAT             Memoryless Attn       0.9216       0.7094         -3.83% (Zero collapse!)
  DyRep            Point-Process         0.8961       0.8070        +18.57% (Still fragile)
  EvolveGCN        Daily Snapshot GCN    0.6353       0.5016        -40.96% (Sparse daily G_t)
  Static GCN       Static Control        0.8506       0.6809        -13.09% (Baseline)

Confidence-Weighted Loss Insight (`audit_weights.py`):
  L_weighted = - sum_{pos} c_i * log(sigma(s_i)) - sum_{neg} log(1 - sigma(s_j))
  Note: Since median(c) = 0.053 (47.8% < 0.05), raw c scaling drops AP (0.8459 -> 0.7856),
        motivating normalized / calibrated confidence-weighted optimization in our next phase!
```

### What to Say (~50 seconds)
1. **[Point to the 3 Innovations]:**
   > "Building directly on the discrepancies we audited, our proposed TGNN architecture targets three exact gaps:
   > 1. **Hiatus-Resilient Temporal Encoding:** inspired by our finding that memoryless attention (`TGAT`, `-3.83%` hiatus drop) avoids stale GRU drift across the 1,049-day gap while trajectory-projected `TGN/JODIE` achieves `0.940 AP`.
   > 2. **Inductive Trait Aggregation:** using species traits/guilds to predict links for the `56.9%` unseen pollinators.
   > 3. **Confidence-Weighted Optimization:** calibrating how edge confidence `c` enters the loss, since naive weighting by raw `c` (median `0.053`) shrinks gradient scale."
2. **[Closing Line]:**
   > "With our clean dataset verified and initial baseline benchmarks completed across TGN, TGAT, DyRep, EvolveGCN, and Static GCN, we are now ready for full ablation studies on our proposed architecture. Thank you -- I'd be happy to take your questions."

---

## Master Reference: Rapid-Fire Professor Q&A

| Anticipated Question | Direct, Accurate Answer |
|---|---|
| **"Did you change the original biological data?"** | "No -- all 20,025 positive interaction records and counts are 100% untouched. We modified the **split partitioning** (count-based -> whole-day cutoffs) and **materialized species-level negative edges** from the empty `PPI_STATUS=0` watches using `flw_conf.csv`." |
| **"What is AP and ROC-AUC?"** | "**AP** is area under the Precision-Recall curve (1.0 = perfect top ranking, 0.50 = 1:1 random guessing). **ROC-AUC** is the probability a randomly chosen positive edge scores higher than a negative edge." |
| **"Why did `EvolveGCN` do poorly (`0.6353 AP`)?"** | "Daily meadow snapshots average only ~95 edges across 947 nodes (<0.1% edge density), so single-day graph convolutions have almost no connected paths to learn from." |
| **"Why did `DyRep` drop across the hiatus (`+18.57%`) while `TGAT` didn't (`-3.83%`)?"** | "DyRep feeds `dt = 1,049` directly into a point-process intensity network where waiting time decays likelihood. TGAT has no decaying GRU memory; it uses multi-head attention over a bounded recent neighbor buffer + node embeddings." |
| **"What is your next step after this audit?"** | "Designing and ablating our hiatus-resilient, trait-inductive, confidence-calibrated TGNN against these five benchmarked baselines on the certified `corrected/` splits." |
