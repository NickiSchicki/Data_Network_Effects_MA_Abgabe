# experiments_v4

The experiments of the master thesis on the Data Network Effect: does data
contributed by other users improve a platform's predictions for each user,
and is that a network effect or an effect of scale? Two kinds of platforms
are tested: recommender systems on Amazon reviews and language models on
Stack Exchange text. Why v4 exists, every design decision and what differs
from v3: [DESIGN.md](DESIGN.md). v4 was copied from `experiments_v3` at its
commit e49a2a3 on 2026-10-22 and rebuilt experiment by experiment; v3 itself
is untouched.

**State (2026-10-24):** the full run is done. Every cell of the grid is in
`results/` (4,173 cells, 182 stored weights, `checks/check_complete.py`),
computed on RunPod on 2026-10-23/24 on RTX PRO 6000 cards (three pods, one
card each; DESIGN.md Section 13, "How the run went"); the executed run
notebooks are in `executed/`, the lane logs in `logs/`, one line per run in
`results/RUNLOG.csv`. The run and analysis notebooks were then executed once
more on the Mac, reading the stored cells (2026-10-24, `logs/final_pass/`);
the tables and figures of the thesis come from that pass.

## Where to start reading

**From the thesis to the code:** every table and figure of thesis Chapter 5
names the file in `tables/` or `figures/` it is drawn from and the analysis
notebook that wrote it.

1. [DESIGN.md](DESIGN.md): the question, the experiments, the one decision rule
2. [notebooks/amazon/00_prepare.ipynb](notebooks/amazon/00_prepare.ipynb): from raw reviews to the 3,000 cohort users (three strata) and the 450 validation users, in all three product areas
3. [notebooks/amazon/00b_models_explained.ipynb](notebooks/amazon/00b_models_explained.ipynb): what each model learns, on real products (similar games, taste dimensions, word profiles), trained once on the full network
4. [notebooks/amazon/01_run_E1.ipynb](notebooks/amazon/01_run_E1.ipynb): the network around the cohort grows; one cell step by step, then all cells
5. [notebooks/amazon/02_run_E2.ipynb](notebooks/amazon/02_run_E2.ipynb): the same amount of data from many users or from few; E2c, the same amount from genuine newcomers
6. [notebooks/amazon/03_run_E4.ipynb](notebooks/amazon/03_run_E4.ipynb): the same amount of data, in the same shape, from three periods; E4b, the full network with its oldest data deleted
7. [notebooks/amazon/04_run_E6.ipynb](notebooks/amazon/04_run_E6.ipynb): E1 in Toys & Games and Movies & TV, slim (3 draws)
8. [notebooks/amazon/05_run_S1_3core.ipynb](notebooks/amazon/05_run_S1_3core.ipynb): H1a again on the 3-core, the sensitivity of the 5-core filter
9. [notebooks/amazon/06_run_E7.ipynb](notebooks/amazon/06_run_E7.ipynb): the Video Games network plus its users' Toys or Movies histories (H6a, H6b); E7b, market entry
10. [notebooks/llm/00_prepare.ipynb](notebooks/llm/00_prepare.ipynb): from a Stack Exchange dump to documents, the 859 cohort authors and the network; text as bytes
11. [notebooks/llm/01_run_E1.ipynb](notebooks/llm/01_run_E1.ipynb) to [06_run_E7](notebooks/llm/06_run_E7.ipynb): the same experiments with a language model (E3 runs the counting rungs of the ladder and chooses the n-gram order, so it runs before E2; E7 scores the stored weights of E1 and E6 on the other site's cohort and trains on mixed streams); each shows generated text, an autocomplete of a real post and which words surprised the model
12. [notebooks/analysis/](notebooks/analysis/): one notebook per hypothesis (01_H1 … 06_H6) and the verdicts with the exchange-rate table (07_verdicts); each states the hypothesis as worded, explains its test on a small example by hand, decides with the one rule, and writes its tables and figures

Each notebook starts with a list of the words it uses, names at every step
the function in the code that does the work, and prints at every step what
goes in (`IN ·`) and what comes out (`OUT ·`): the size and the first rows.

## How the pieces fit together

```
04_Code_and_Data/data/raw_review_<domain>.parquet          raw Amazon reviews
        │   notebooks/amazon/00_prepare      uses amazon/prepare.py
        ▼
data/prepared/<domain>/train.parquet, cohort.parquet, validation.parquet    not in git; 00_prepare rebuilds them
        │   notebooks/amazon/01_run_E1 …     uses amazon/cells.py       which training set (network users only)
        │                                         amazon/models/       the nine models: fit(network), score(users, history)
        │                                         amazon/evaluate.py   where the target lands
        │                                         amazon/run.py        store, print, log
        ▼
results/amazon/<experiment>/<domain>/<model>/<cell>.csv.gz one row per cohort user: rank of the target
results/amazon/.../<cell>.training.csv                     steps, best step, budget (the models that train in steps)
results/RUNLOG.csv                                         one line per run: when, where, which code
        │   show.py (quick look at any time)    notebooks/analysis/   uses stats.py, analysis.py
        ▼
tables/, figures/                                          what the thesis shows
```

The language models take the same path with text:

```
04_Code_and_Data/data/stackexchange/<site>/Posts.xml, Comments.xml   raw Stack Exchange dump
        │   notebooks/llm/00_prepare         uses llm/prepare.py
        ▼
data/prepared/llm/<site>/documents.parquet, authors.parquet          not in git
        │   notebooks/llm/01_run_E1 …        uses llm/cells.py        which training stream (network authors only)
        │                                         llm/model.py, train.py   the transformer
        │                                         llm/ngram.py         unigram and n-gram (E3)
        │                                         llm/run.py           store, print, log, keep the weights
        ▼
results/llm/<experiment>/<site>/<model>/<cell>.csv.gz      one row per cohort author: NLL
results/llm/.../<cell>.pt                                  the trained weights (E7 scores them on the other site)
```

Every step reads only what the step before it wrote. Rule B holds
everywhere: a cohort user's own history is never in a training set; it is
the query when the user is scored.

## The code, file by file

| File | What it does | Lines |
|---|---|---|
| [amazon/settings.py](amazon/settings.py) | every choice in one place: cutoff, 5-core, strata and cohort sizes, validation users, seeds, the grid of network sizes, the E2 designs and E2c, the E4 windows and their fixed shape, E4b dates, the E6 models, E7 | 152 |
| [amazon/prepare.py](amazon/prepare.py) | raw reviews → training data, cohort, validation users; the `Prepared` object every run notebook starts from | 330 |
| [amazon/cells.py](amazon/cells.py) | the training set of each cell: growth paths (E1, E6), compositions (E2, E2c), windows at a fixed shape (E4, the composition cell inside a window), deletion cells (E4b) | 119 |
| [amazon/transfer.py](amazon/transfer.py) | E7 and E7b: the other domain's data with namespaced products, the bridge users, their foreign histories, the own-data reference of H6b, foreign data until a volume (market entry) | 104 |
| [amazon/models/](amazon/models/) | the nine models, one file per family; [`__init__.py`](amazon/models/__init__.py) has the overview, [`base.py`](amazon/models/base.py) the interface, the two helpers that turn a history into what a model can read and the focal-product rule of E7 (learn from every row, score the catalogue only); every model class starts with a model card | 1,360 |
| [amazon/evaluate.py](amazon/evaluate.py) | the rank of each cohort user's target among all products, own history and other future purchases left out | 126 |
| [amazon/run.py](amazon/run.py) | runs one cell, stores it with its training log, prints a line; the OpenMP rule (never xgboost and torch in one process); `AMAZON_TEST_RUN=1` for a laptop check | 167 |
| [llm/settings.py](llm/settings.py) | every choice of the language-model part: cutoff, cap, cohort band, validation authors, model and training recipe, E2 designs and E2c, E4 windows, E4b dates, E7, prompts | 127 |
| [llm/tokenizer.py](llm/tokenizer.py) | text ↔ bytes (257 tokens, nothing fitted) | 34 |
| [llm/prepare.py](llm/prepare.py) | dump → documents, authors with roles (cohort, validation, network), the fixed streams | 285 |
| [llm/cells.py](llm/cells.py) | the training stream of each cell: growth (E1, E6), compositions (E2), light authors (E2c), windows (E4), deletion (E4b) | 154 |
| [llm/model.py](llm/model.py) | the GPT transformer, with a model card and the attention written out step by step | 205 |
| [llm/train.py](llm/train.py) | training with early stopping, the per-author NLL, generated text | 202 |
| [llm/ngram.py](llm/ngram.py) | unigram and Witten-Bell n-gram models for the E3 ladder | 151 |
| [llm/run.py](llm/run.py) | runs one cell, stores it with its side files and weights, prints a line; scores stored weights on the other site's cohort (E7); `LLM_TEST_RUN=1` for a laptop check | 226 |
| [llm/illustrate.py](llm/illustrate.py) | text shaded by the model's surprise, samples side by side | 56 |
| [runlog.py](runlog.py) | the run log `results/RUNLOG.csv`, shared by both parts: when, how long, where, which notebook and models, how many cells, which commit and library versions | 85 |
| [metrics.py](metrics.py) | AUC, Hit@10, NDCG@10, MRR from the rank, the only place these formulas exist | 46 |
| [stats.py](stats.py) | the statistics on one page: permutation tests on the mean, Benjamini-Hochberg, MDE, bootstrap intervals of means and ratios, Friedman, Jonckheere-Terpstra, elasticity | 297 |
| [analysis.py](analysis.py) | the steps the analysis notebooks share: compare two conditions per model, decide with the one rule, equal steps for H1b, groups for H5, the population-weighted Δ, equivalent network sizes, LLM results in the same shape, the top-K metrics | 242 |
| [show.py](show.py) | `python show.py E1` prints the current mean-AUC table (also E2, E2c, E4, E4b, E6 Toys_and_Games); `python show.py llm E1` the mean-NLL table | 84 |
| [checks/sanity.py](checks/sanity.py) | twenty-six checks on the prepared data of all three product areas and on the stored results, each with its reason: strata, validation users, rule B on the cells, the E2, E2c, E4, E4b and E7 shapes, the batched negative sampling against its reference, training logs within budget | 338 |
| [checks/check_complete.py](checks/check_complete.py) | counts the stored cells against the full grid derived from the settings (4,173 cells), before any pod is torn down | 84 |
| [scripts/](scripts/) | `run_all.sh`, the pod run in lanes; `run_rest.sh`, the lanes left after the first two pods ended; `upload.sh`, `pod_setup.sh`; `time_13m.py`, the step time of the 13 M model on the pod's GPU | |
| [checks/stats_examples.py](checks/stats_examples.py) | every function of stats.py on an example worked out by hand | 78 |
| [checks/llm_sanity.py](checks/llm_sanity.py) | nineteen checks of the language-model part, each with its reason, among them a direct search for cohort text in the largest training stream | 228 |
| [checks/port_against_v2.py](checks/port_against_v2.py), [checks/llm_port_against_v2.py](checks/llm_port_against_v2.py) | v3's proof that the ported models match the v2 code; the Amazon one still names `ease` and `als` (v3 state) | 182 |

## Hypotheses and where they are computed

| Hypothesis | Question in short | Experiment | Run notebook | Analysis |
|---|---|---|---|---|
| H1a, H1b | does a larger network help; do the gains shrink? | E1 | [01_run_E1](notebooks/amazon/01_run_E1.ipynb) | [01_H1](notebooks/analysis/01_H1.ipynb) |
| H2 | at a fixed amount of data, do more users help? | E2, E2c | [02_run_E2](notebooks/amazon/02_run_E2.ipynb) | [02_H2](notebooks/analysis/02_H2.ipynb) |
| H3 | do the models gain different amounts from the same data? | E1 | [01_run_E1](notebooks/amazon/01_run_E1.ipynb) | [03_H3](notebooks/analysis/03_H3.ipynb) |
| H4 | do recent data beat old data of the same amount and shape; what does deleting old data cost? | E4, E4b | [03_run_E4](notebooks/amazon/03_run_E4.ipynb) | [04_H4](notebooks/analysis/04_H4.ipynb) |
| H5 | do users with little history gain as much as others? | E1 | [01_run_E1](notebooks/amazon/01_run_E1.ipynb) | [05_H5](notebooks/analysis/05_H5.ipynb) |
| H6a, H6b | does data from one domain carry value in another? | E7, E7b | [06_run_E7](notebooks/amazon/06_run_E7.ipynb) | [06_H6](notebooks/analysis/06_H6.ipynb) |
| robustness | does E1 replicate in other product areas? | E6 | [04_run_E6](notebooks/amazon/04_run_E6.ipynb) | [06_H6](notebooks/analysis/06_H6.ipynb) |
| verdicts | none, weak or strong per model (E from H1a, S from H2) | | | [07_verdicts](notebooks/analysis/07_verdicts.ipynb) |
| sensitivity | does the 5-core filter decide H1a? | S1 | [05_run_S1_3core](notebooks/amazon/05_run_S1_3core.ipynb) | in the run notebook |

Language models: E1 → [llm/01_run_E1](notebooks/llm/01_run_E1.ipynb), E3 (H3, and the n-gram order) → [03_run_E3](notebooks/llm/03_run_E3.ipynb), E2 and E2c → [02_run_E2](notebooks/llm/02_run_E2.ipynb), E4 and E4b → [04_run_E4](notebooks/llm/04_run_E4.ipynb), E6 → [05_run_E6](notebooks/llm/05_run_E6.ipynb), E7 and E7b → [06_run_E7](notebooks/llm/06_run_E7.ipynb). Their analysis is the second part of each analysis notebook.

## How to run

From this folder, with the environment of [requirements.txt](requirements.txt) (locally `~/venvs/dne_v3`, Jupyter kernel `dne_v3`):

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=dne_v3 --ExecutePreprocessor.timeout=7200 notebooks/amazon/00_prepare.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=dne_v3 --ExecutePreprocessor.timeout=36000 notebooks/amazon/01_run_E1.ipynb
PLATFORMS=twotower_v2,bert4rec jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=dne_v3 --ExecutePreprocessor.timeout=360000 notebooks/amazon/01_run_E1.ipynb
python show.py E1          # also E2, E2c, E4, E4b, E7, E7b, or E6 Toys_and_Games
bash scripts/run_all.sh    # the whole run on a pod with two GPUs: every lane, in the right order (scripts/README.md)
python checks/check_complete.py results     # every cell of the grid back? (before any teardown)
```

`PLATFORMS` chooses which models a run computes. Without it a notebook runs
the CPU models; the two neural models get a process of their own, as in the
second line, because torch and xgboost cannot share one (DESIGN.md, Section
13). Which machine computes which part is in DESIGN.md: everything runs at
once on one GPU server, and the laptop only does the final pass. Cells that
already exist are not computed again, so a notebook can be run again at any
time; delete a cell's file to recompute it.

Language models, on a GPU server (the variable makes GPU training repeatable;
`MODELS` chooses the models, as `PLATFORMS` does for Amazon; `03_run_E3`
runs before `02_run_E2`, `04_run_E4` and `05_run_E6`, which read the n-gram
order it chose):

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=dne_v3 --ExecutePreprocessor.timeout=360000 notebooks/llm/01_run_E1.ipynb
python show.py llm E1      # also E2, E2c, E3, E4, E4b, E7, E7b, or E6 cooking.stackexchange.com
```

To check a notebook on a laptop first, start it with `LLM_TEST_RUN=1`: a tiny
model, two draws, everything written to `results_test/` (not committed).
`AMAZON_TEST_RUN=1` does the same for the Amazon results; with both set, the
analysis notebooks read `results_test/` and write their tables there.

Code and results are committed together. The executed notebooks, with their
printed output, are the record of what ran.
