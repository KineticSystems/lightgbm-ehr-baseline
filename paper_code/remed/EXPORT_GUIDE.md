# Exporting remed to MEDS

Paper: General-Purpose Retrieval-Enhanced Medical Prediction Model Using Near-Infinite History

## Tasks this directory exports

- `los_7d_at_48h` -- ICU length of stay greater than seven days at the 48-hour prediction point
- `mortality_14d_at_48h` -- 14-day mortality at the 48-hour prediction point
- `readmission_at_48h` -- Within-admission ICU readmission at the 48-hour prediction point

## 1. Build this paper's environment

This paper's code runs on Python 3.10.20. Each paper pins its own
interpreter and dependency set, several of which conflict with each
other, so every paper gets its own virtualenv and none of them are
shared. The scripts here require exactly one thing: that
`.venv/bin/python` exists in this directory.

```
uv venv --seed --python 3.10.20 .venv
.venv/bin/pip install torch==1.13.1+cpu \
    --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements-export.txt
```

Install torch's CPU build first. Nothing in this directory needs a
GPU, and the default build from PyPI carries the CUDA runtime, which
is several times larger. The requirements file pins torch without a
build tag, so it accepts the CPU build and leaves it alone.

That one step uses `pip` rather than `uv` because PyTorch publishes
its CPU wheels on its own index, which a resolver cannot merge with
PyPI for the same package; `--seed` is what puts `pip` in the
virtualenv.

`requirements-export.txt` is the frozen environment these exports were
produced in, pinned to exact versions. Any tool that can create a
virtualenv and install those pins will do; `uv` is only a convenience.

Beyond Python, this paper needs:

A Temurin 21 JDK, for the PySpark job that builds the source tables.
The scripts look for it at `.venv/temurin-21.0.12.1`; set
`REMED_JDK_ROOT` to point somewhere else.

Three artifacts the authors' pipeline reads, which are fetched rather
than derived. Put them under `.export_assets/external_artifacts/`, or
set `REMED_ARTIFACT_ROOT` to wherever you keep them:

- `snub_bab6c07/integrated-ehr-pipeline-bab6c07acce4a617153fba7da4f68bc32d20652f`
  -- github.com/Jwoo5/integrated-ehr-pipeline at commit bab6c07,
  the `snub` branch the paper used. `REMED_SNUB_ROOT` overrides it.
- `Bio_ClinicalBERT/paper_era_9b5e0380b37eac696b3ff68b5f319c554523971f`
  -- huggingface.co/emilyalsentzer/Bio_ClinicalBERT at that revision,
  for the tokenizer. `REMED_TOKENIZER_ROOT` overrides it.
- `mappings/` -- the CCS and ICD-10-to-ICD-9 crosswalks the pipeline
  needs: `ccs_multi_dx_tool_2015.csv`, `ccs_multi_pr_tool_2015.csv`,
  `dxmlabel-13.csv` and `icd10cmtoicd9gem.csv`. `REMED_MAPPING_ROOT`
  overrides it. `README.md` here is the authors' own account of the
  pipeline and where these come from.

The dependency pins include a Transformers security refresh to 4.36.2.
Recreate the environment and rerun the export, cohort, and batch checks below
before relying on results; the previous frozen environment does not validate
the refreshed dependencies.

## 2. Point it at the data

Set the following in `workflows/data_paths.local.sh` at the release
root (copy it from `data_paths.example.sh` beside it):

- `MIMIC_IV_2_0_ROOT` -- MIMIC-IV v2.0
- `MIMIC_IV_ED_2_0_ROOT` -- MIMIC-IV-ED v2.0

The exporter verifies the release you point it at and refuses to run
against a substitute, because the paper's cohort is defined against
that exact version. Every script below sources this file itself.

## 3. Build this paper's source artifacts

The exporter reads intermediate artifacts under `.export_assets/`,
here the authors' released inputs. That directory is not part of the release: it runs
to tens of gigabytes per paper and is derived from credentialed
MIMIC, so it has to be rebuilt locally.

```
./.venv/bin/python prepare_reproduction_input.py
```

It is resumable and skips work already done, so re-running after an
interruption is safe. Everything below assumes it has finished.

## 4. Export the cohort

```
./export.sh los_7d_at_48h
./export.sh mortality_14d_at_48h
./export.sh readmission_at_48h
```

This paper exports more than one task, and `export.sh` takes the one
you want. Run it once per task; each writes its own directory and
each is fitted separately by the baseline.

This writes a MEDS cohort under `paper_tasks/remed/` containing
exactly the patients, features, labels and splits the paper's own model
was evaluated on. It refuses to overwrite an existing export, so remove
the task directory first if you are re-running it.

## 5. Verify it

```
./check_cohort.sh los_7d_at_48h
./check_batch.sh los_7d_at_48h
```

`check_cohort.sh` reconstructs the cohort independently and compares
it against the statistics the paper reports.
`check_batch.sh` replays the paper's own dataloader and compares every
exported row against what it produces.

Both exit non-zero on any mismatch. They are the evidence that the
exported cohort is the paper's cohort and not an approximation of it.

## Then run the baseline

The exported cohort is the input to the LightGBM baseline; see the
top-level `README.md`.

## The other files here

`README.md` is the original authors' own and describes their pipeline,
not this export. `AUTHOR_CODE_DIFF.md` is the complete difference between
their released code and the copy in this directory.
