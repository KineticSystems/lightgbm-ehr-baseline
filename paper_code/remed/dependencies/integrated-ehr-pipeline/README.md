# Integrated-EHR-Pipeline
- Pre-processing code refining project in [UniHPF](https://arxiv.org/abs/2207.09858)

## Install Requirements
- NOTE: This repository requires `python>=3.9` and `Java>=8`
- NOTE: The original pipeline recommended `transformers==4.29.1` for performance. Use `transformers==4.36.2` to include the fixes for CVE-2023-6730 and CVE-2023-7018; recheck performance and cohort outputs after rebuilding the environment.
```
pip install numpy pandas tqdm treelib transformers==4.36.2 pyspark
```
## How to Use
```
main.py --ehr {eicu, mimiciii, mimiciv}
```
- It automatically download the corresponding dataset from physionet, but requires appropriate certification.
- You can also use the downloaded dataset with `--data {data path}` option
- You can check sample implementation of pytorch `dataset` on `sample_dataset.py`
