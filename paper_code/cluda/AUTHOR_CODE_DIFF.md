# What we changed in the authors' code

`cluda` vendors the authors' released repository at the exact commit named
below. This file is the complete difference between that commit and the copy in
this directory, so every deviation from the published code is visible without
cloning anything.

It has three parts. **Modified upstream files** are the authors' files we had to
change, shown as unified diffs. **Deleted upstream files** are files we removed.
**Additive local files** are the files we wrote: the exporter, its checks, and
their support code. Nothing else in this directory differs from the authors'
release.

Regenerate with `scripts/check-paper-code-diff cluda`.

```
paper: cluda
upstream: https://github.com/oezyurty/CLUDA
commit: 60e0b10f0e967fbada08ee6c164fc7c97932c57b
path: .
tree: 6cd8bac5e20ba35f6e18a322c885221cb30b12fe
modified_upstream_files: 2
deleted_upstream_files: 0
additive_local_files: 25

MODIFIED UPSTREAM FILES
README.md
requirements.txt

ADDITIVE LOCAL FILES
.python-version
README_FAST_PATH.md
analyze_split_probe.R
check_batch.py
check_batch.sh
check_cohort.py
check_cohort.sh
cluda_los_filter_fast.R
cluda_split_rng_compat.R
cohort_source.py
diagnose_split_protocol.R
diagnose_split_protocol.py
environment-r.yml
export.sh
export_source.py
import_miiv_table.R
prepare_cohort_source.py
prepare_miiv_cohort.R
prepare_miiv_cohort_fast.R
probe_split_state.R
requirements-export.txt
split_rng_search_audit.json
test_export.py
test_los_filter_fast.R
test_split_rng_compat.R

status: UPSTREAM_FILES_MODIFIED
```


## Modified upstream files

```diff
--- a/README.md
+++ b/README.md
@@ -41,7 +41,11 @@

 ### CLUDA

-We used Python 3.6.5 in our experiments.
+The authors used Python 3.6.5 in their experiments. This maintained copy uses
+Python 3.10.20 (see `.python-version`) so Dependabot can process its requirements.
+The numerical and Torch packages were updated for Python 3.10 compatibility;
+use the earlier repository revision for the historical training environment.
+For cohort export and revalidation, follow [EXPORT_GUIDE.md](EXPORT_GUIDE.md).

 You can install the requirement libraries via `pip install -r requirements.txt` into your new virtual Python environment.

--- a/requirements.txt
+++ b/requirements.txt
@@ -10,7 +10,6 @@
 cffi==1.15.0
 charset-normalizer==2.0.12
 cycler==0.11.0
-dataclasses==0.8
 decorator==5.1.1
 defusedxml==0.7.1
 entrypoints==0.4
@@ -24,30 +23,30 @@
 ipython-genutils==0.2.0
 jedi==0.17.2
 Jinja2==3.0.3
-joblib==1.1.0
+joblib==1.1.1
 jsonschema==3.2.0
 jupyter-client==7.1.2
 jupyter-core==4.9.1
 jupyterlab-pygments==0.1.2
-kiwisolver==1.3.1
+kiwisolver==1.3.2
 Markdown==3.3.6
 MarkupSafe==2.0.1
-matplotlib==3.3.4
+matplotlib==3.5.3
 mistune==0.8.4
 nbclient==0.5.9
 nbconvert==6.0.7
 nbformat==5.1.3
 nest-asyncio==1.5.4
 notebook==6.4.8
-numpy==1.19.5
+numpy==1.21.6
 oauthlib==3.2.0
 packaging==21.3
-pandas==1.1.5
+pandas==1.3.5
 pandocfilters==1.5.0
 parso==0.7.1
 pexpect==4.8.0
 pickleshare==0.7.5
-Pillow==8.4.0
+Pillow==11.3.0
 #pkg_resources==0.0.0
 prometheus-client==0.13.1
 prompt-toolkit==3.0.28
@@ -58,7 +57,7 @@
 pycparser==2.21
 Pygments==2.11.2
 pyparsing==3.0.7
-pyrsistent==0.18.0
+pyrsistent==0.18.1
 python-dateutil==2.8.2
 pytorch_revgrad==0.2.0
 pytz==2021.3
@@ -66,8 +65,8 @@
 requests==2.27.1
 requests-oauthlib==1.3.1
 rsa==4.8
-scikit-learn==0.24.2
-scipy==1.5.4
+scikit-learn==1.0.2
+scipy==1.7.3
 Send2Trash==1.8.0
 six==1.16.0
 tensorboard==2.8.0
@@ -76,8 +75,8 @@
 terminado==0.12.1
 testpath==0.5.0
 threadpoolctl==3.1.0
-torch==1.10.2
-tornado==6.1
+torch==1.11.0
+tornado==6.2
 tqdm==4.62.3
 traitlets==4.3.3
 typing_extensions==4.0.1
```

## Joblib security maintenance

The maintained author requirements use upstream Joblib 1.1.1, which backports the CVE-2022-21797 fix; the independent export uses 1.2.0. Recreate each environment from its own requirements file and rerun its cohort checks. The version-only <1.2.0 scanner rule may continue to flag the upstream 1.1.1 backport; no finding suppression is added.

## Python runtime maintenance

Dependabot no longer supports Python 3.9. The maintained CLUDA environments
now pin Python 3.10.20, matching a version used by other papers in this
repository. NumPy, pandas, SciPy, scikit-learn, matplotlib, kiwisolver,
pyrsistent, Tornado, and Torch were updated to releases with Python 3.10
Linux wheels. The obsolete `dataclasses` backport was removed. The exporter,
released dataloader, and R cohort pipeline are unchanged. Recreate the
environment and rerun the cohort and batch checks before using its outputs
for experiments; synthetic checks alone do not verify published metrics.
