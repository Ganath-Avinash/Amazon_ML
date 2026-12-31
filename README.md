# Amazon ML Challenge 2026: matching businesses across sources

**Three lists describe the same businesses with different names, typos and addresses. Which records belong together?**

This repository holds my exploration and the first big step, **blocking**: finding a short list of possible matches, so that a model doesn't have to compare every record with every other one.

## Where it stands

| Step | State |
|---|---|
| Data exploration (`01_eda.py`) | Done: [`eda_report.md`](eda_report.md) |
| Cleaning names and addresses (`02_normalize.py`) | Done |
| Blocking (`03_blocking*.py`) | Four versions, each faster or lighter than the last |
| Model that decides the final matches | **Not in this repository** |

**Saved result:** the short lists contain 3,845,396 of the 7,638,365 true matches in the training data. That is a **recall of 50.3%**, so half the matches are lost before any model could see them. Better blocking is the clear next step. Source: [`output/blocking_stats.json`](output/blocking_stats.json).

## How the blocking works

Two records are compared only if they share at least one of nine keys within the same country, such as the first two words of the name, the first and last word, the postcode, or neighbouring parts of the address. Several loose keys together can catch typos and swapped words that one strict key would miss.

The data has about 24 million records. Version 4 pulls out words as plain columns with Polars, because the earlier versions stored a list for every row and ran out of memory.

## Run it

You need the challenge data in `Dataset/student_resource/dataset/`. It is not included here.

```bash
pip install polars
python -X utf8 src/01_eda.py
python -X utf8 src/02_normalize.py
python -X utf8 src/03_blocking_v4.py
```

`amazon_ml_challenge_analysis.md` is my plan for the whole challenge. The later stages in it were not built here.

Made by [Ganath Avinash](https://github.com/Ganath-Avinash). The problem statement and the files in `Dataset/student_resource/` belong to the challenge organisers.
