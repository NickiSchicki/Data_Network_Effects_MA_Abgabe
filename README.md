# Code and results of the master thesis on the Data Network Effect

Nicolas Blazek, December 2026

This repository holds the code, the executed notebooks and the stored results
of the experiments of the thesis. The 182 stored weights of the language
models and three large prepared data files are attached to the release
`abgabe-2026-12` as eleven archives. The raw input data are not included;
the section "The raw data" says where they come from and where they go.

The thesis reports the fourth round of the experiments. The three earlier
rounds were pilots, Appendix B.1 of the thesis describes what they taught, and
they are not included here.

## What is where

```
README.md            this file
SHA256SUMS           the checksum of every file of the repository and the release
experiments_v4/      the code, the executed notebooks, the stored results,
                     the tables and the figures
    README.md        the code tour, file by file, and how to run each step
    notebooks/       preparation, runs and analysis, each with its printed output
    results/         one file per cell (4,173 cells); the 182 weights from the release
    tables/          every table file that Chapter 5 names as a source
    figures/         every figure file that Chapter 5 names as a source
experiments_v2/      one file, see "Notes"
experiments_llm/     one file from the release, see "Notes"
data/                not included: the raw input data, see "The raw data"
```

## Getting the release files

Run from the top folder of the clone. The archives unpack into the folders
named above.

```bash
gh release download abgabe-2026-12 --repo NickiSchicki/Data_Network_Effects_MA_Abgabe --dir release
for f in release/*.tar; do tar -xf "$f"; done
```

Without the GitHub command line tool, the eleven archives can be downloaded
from the release page of the repository and unpacked the same way.

| Archive | Content |
|---|---|
| `weights_llm_E1_part1.tar`, `weights_llm_E1_part2.tar` | the weights of E1 |
| `weights_llm_<E>.tar` | the weights of E2, E2c, E3, E4, E4b, E6, E7 and E7b |
| `prepared_large.tar` | `experiments_v4/data/prepared/Movies_and_TV/train.parquet`, `experiments_v4/data/prepared/llm/scifi.stackexchange.com/documents.parquet` and the comparison file in `experiments_llm` |

`SHA256SUMS` holds the SHA-256 checksum of every file of the repository and
of the unpacked release. The following command reports every file that is
missing or damaged (on Linux `sha256sum -c --quiet SHA256SUMS`). It prints
nothing if all files are intact.

```bash
shasum -a 256 -c SHA256SUMS | grep -v ': OK$'
```

## The raw data

Only the two notebooks `00_prepare` read the raw data. Every other step reads
the prepared data and the stored results, which are in the repository and the
release. The code finds the raw data under `../data` as seen from
`experiments_v4`:

```
data/raw_review_Video_Games.parquet
data/raw_review_Toys_and_Games.parquet
data/raw_review_Movies_and_TV.parquet
data/meta/meta_Video_Games.parquet
data/stackexchange/scifi.stackexchange.com/Posts.xml
data/stackexchange/scifi.stackexchange.com/Comments.xml
data/stackexchange/cooking.stackexchange.com/Posts.xml
data/stackexchange/cooking.stackexchange.com/Comments.xml
```

**Amazon.** The Amazon data are the Amazon Reviews 2023 corpus of Hou et al.
(2024), <https://amazon-reviews-2023.github.io/>, loaded from the dataset
[`McAuley-Lab/Amazon-Reviews-2023`](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)
on Hugging Face. The three review files and the product descriptions were
written with the library `datasets` 3.2.0. Only this step needs it, so it is
not in `experiments_v4/requirements.txt`, and it goes into an environment of
its own, because it installs an older `fsspec` than the experiments use:

```bash
python3.12 -m venv ~/venvs/amazon_download
~/venvs/amazon_download/bin/pip install datasets==3.2.0 pandas
```

The following runs with `~/venvs/amazon_download/bin/python` from the top
folder of the clone:

```python
import os
import pandas as pd
from datasets import load_dataset

os.makedirs("data/meta", exist_ok=True)

for domain in ["Video_Games", "Toys_and_Games", "Movies_and_TV"]:
    ds = load_dataset("McAuley-Lab/Amazon-Reviews-2023", f"raw_review_{domain}",
                      split="full", trust_remote_code=True)
    ds.to_parquet(f"data/raw_review_{domain}.parquet")

ds = load_dataset("McAuley-Lab/Amazon-Reviews-2023", "raw_meta_Video_Games",
                  split="full", trust_remote_code=True)
meta = pd.DataFrame(ds)[["parent_asin", "title", "description", "features",
                         "categories", "store", "price"]]
meta.to_parquet("data/meta/meta_Video_Games.parquet", index=False)
```

The same files lie as JSON Lines in the folders `raw/review_categories` and
`raw/meta_categories` of the dataset.

**Stack Exchange.** The text data are the public data dumps of Stack Exchange,
which end in March 2024, from the Internet Archive item `stackexchange`. The
two archives hold `Posts.xml` and `Comments.xml` of each site (`tar -xf` unpacks
them on macOS, `7z x` elsewhere). Stack Exchange
publishes its content under a Creative Commons BY-SA licence.

- <https://archive.org/download/stackexchange/scifi.stackexchange.com.7z> (338,096,971 bytes, MD5 `0e0cf9497890b44bd70d5bcdd08d8aa3`)
- <https://archive.org/download/stackexchange/cooking.stackexchange.com.7z> (87,555,311 bytes, MD5 `f6ffe54c3783c8faebc33b30f8ff61d1`)

**Checking the raw data.** These are the SHA-256 checksums of the raw files
the experiments were computed from:

```
808362b1d696b8f74057b456636734019246f4dd7b341e47e1d07de45ad4a868  data/meta/meta_Video_Games.parquet
e21c4307ef0808dea7349960c075130629ac34f2d8d1bf4522726695c7a75163  data/raw_review_Movies_and_TV.parquet
bed49b3084be6902aabf714ae236c8ccbd4db731020fde0e910ed7fcdec16e6e  data/raw_review_Toys_and_Games.parquet
c9acf3a88e58498f63595013ab22c5196462169ed1ab1cc05af0f5d0d089c61a  data/raw_review_Video_Games.parquet
43af4a9bc3ed16407ec4c6cca8267689bcd39c3b0fa2124b614c360eb6cfa1d4  data/stackexchange/cooking.stackexchange.com/Comments.xml
ce28c9240a878ea0d77d8dc832ded68a4e63f629205313498dbfbbeba8ec7a76  data/stackexchange/cooking.stackexchange.com/Posts.xml
8ca77f1370f719a04c233dcb254e1d6ebd7b15a7d78f2050f4889106a1296064  data/stackexchange/scifi.stackexchange.com/Comments.xml
0a3c3c451920bcf176af138a74625189eca9bab73d247c8b24c46fe302b97d4b  data/stackexchange/scifi.stackexchange.com/Posts.xml
```

The XML files unpacked from the two archives match them. A Parquet file
written with other library versions can differ in its bytes while holding the
same data. What counts is the prepared data: after the two notebooks
`00_prepare` have run, `shasum -a 256 -c SHA256SUMS` shows whether they
rebuilt the files in `experiments_v4/data/prepared` identically.

## Setting up

The code needs Python 3.12 and the libraries of
`experiments_v4/requirements.txt`. The notebooks expect a Jupyter kernel with
the name `dne_v3`.

```bash
python3.12 -m venv ~/venvs/dne_v3
source ~/venvs/dne_v3/bin/activate
pip install -r experiments_v4/requirements.txt
python -m ipykernel install --user --name dne_v3
```

## What runs on a laptop

Every step below reads the stored files and needs no graphics card. Each
takes a few minutes. All commands are run from `experiments_v4`.

| Step | Command |
|---|---|
| Are all cells there? | `python checks/check_complete.py results` |
| The statistics on examples worked out by hand | `python checks/stats_examples.py` |
| The checks on the data and the results | `python checks/sanity.py` and `python checks/llm_sanity.py` |
| From the raw data to the prepared data | the two notebooks `00_prepare` in `notebooks/amazon` and `notebooks/llm` |
| Every table and figure of Chapter 5 | the seven notebooks in `notebooks/analysis` and the scripts in `scripts` |

A notebook is executed with

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=dne_v3 notebooks/analysis/01_H1.ipynb
```

The run notebooks can be executed as well. A cell that is already stored is
not computed again, so they read the stored cells and print their tables.
An Amazon run notebook lists the seven models that need no graphics card.
With `PLATFORMS=twotower_v2,bert4rec` in front of the command it lists the
two neural models instead. This holds for the notebooks 01 to 04 and 06 in
`notebooks/amazon`. Notebook 05 has no stored cells of the neural models and
would start to train them.
With `AMAZON_TEST_RUN=1` or `LLM_TEST_RUN=1` a run notebook computes a few
small cells on the laptop and writes them to `results_test/`.

## What needs a graphics card

Computing the cells again means deleting their files in `results/` and
running the run notebooks. The cells of the two neural recommender models and
of the 13 M language model were computed on an NVIDIA RTX PRO 6000. The same
seed gives the same model only on the same type of card (Appendix B.8 of the
thesis).

## Notes

- Comments in the code and in the notebooks cite a file `DESIGN.md` with a
  section number. It is the author's working record of the decisions and is
  not part of the submission. The design it records is documented in Chapter 4
  and Appendix B of the thesis.
- The two preparation notebooks end with a step that compares the prepared
  data with those of the second round. The folders `experiments_v2` and
  `experiments_llm` hold the one file each that this step reads.
- `checks/port_against_v2.py` and `checks/llm_port_against_v2.py` compare the
  models with the code of the second round. They cannot run here.
- `Users.xml` of the Stack Exchange dumps is not read by the code and is not
  included.
