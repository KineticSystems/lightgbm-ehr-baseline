# What we changed in the authors' code

`dipro` vendors the authors' released repository at the exact commit named
below. This file is the complete difference between that commit and the copy in
this directory, so every deviation from the published code is visible without
cloning anything.

The baseline report below has three parts. **Modified upstream files** are the authors' files we had to
change, shown as unified diffs. **Deleted upstream files** are files we removed.
**Additive local files** are the files we wrote: the exporter, its checks, and
their support code. The subsequent security delta after that report records additional changes
to the baseline; read both to reconstruct the current local deviations.

Regenerate with `scripts/check-paper-code-diff dipro`.

```
paper: dipro
upstream: https://github.com/Chenliu-svg/DiPro.git
commit: 64b12ec6fc9455ba873af0597804500f0d25afc2
path: .
tree: 6e7361f7c7e8c5502b9a534e75f3b741a6af1b3e
modified_upstream_files: 0
deleted_upstream_files: 2
additive_local_files: 17

DELETED UPSTREAM FILES
figures/DiPro_poster.pdf
figures/DiPro_slides.pdf

ADDITIVE LOCAL FILES
.python-version
check_batch.sh
check_cohort.py
check_cohort.sh
check_real_multimodal_loader.py
check_real_multimodal_loader.sh
cohort_source.py
export.sh
export_source.py
prepare_multimodal_reproduction.py
reproduce_mortality_checkpoints.py
requirements-export.txt
requirements-gpu.txt
run_mortality_checkpoints.sh
setup_gpu_env.sh
verify_full_batch.py
verify_mortality_reproduction.py

status: UPSTREAM_FILES_CHANGED
```

## Subsequent security delta

The baseline report above predates the Lightning security upgrade. This delta
is relative to repository commit `44ad5613a618d679551cc02e75596dcff1138226` and adds changes to
the vendored training entry point and requirements. Additive export/GPU files
and guides also carry the corresponding environment changes.

```diff
diff --git a/paper_code/dipro/main.py b/paper_code/dipro/main.py
index dd708c2..ca3a3b8 100644
--- a/paper_code/dipro/main.py
+++ b/paper_code/dipro/main.py
@@ -471,15 +471,15 @@ if __name__ == "__main__":
         # default logger configs
         default_logger_cfgs = {
             
-            "testtube": {
-                "target": "pytorch_lightning.loggers.TestTubeLogger",
+            "tensorboard": {
+                "target": "pytorch_lightning.loggers.TensorBoardLogger",
                 "params": {
                     "name": "testtube",
                     "save_dir": logdir,
                 }
             },
         }
-        default_logger_cfg = default_logger_cfgs["testtube"]
+        default_logger_cfg = default_logger_cfgs["tensorboard"]
         if "logger" in lightning_config:
             logger_cfg = lightning_config.logger
         else:
diff --git a/paper_code/dipro/requirements.txt b/paper_code/dipro/requirements.txt
index dfea391..193821e 100644
--- a/paper_code/dipro/requirements.txt
+++ b/paper_code/dipro/requirements.txt
@@ -13,7 +13,7 @@ packaging==21.0
 pandas==2.0.3
 Pillow==10.4.0
 pudb==2024.1
-pytorch_lightning==1.4.2
+pytorch_lightning==1.8.6
 PyYAML==6.0.1
 Requests==2.31.0
 scikit_learn==1.3.0
@@ -21,7 +21,7 @@ setuptools==52.0.0
 torch_geometric==2.0.1
 tqdm==4.61.2
 transformers==4.40.2
-typing_extensions==3.10.0.2
+typing_extensions==4.13.2
 wandb==0.16.6
 torchmetrics==0.7.0
 test-tube
```
