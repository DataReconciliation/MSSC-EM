# MSSC-EM: A Multi-Semantic Self-Supervised Collaborative Entity Matching Framework

MSSC-EM is a multi-semantic self-supervised entity matching framework that integrates RAG-based Information Augmentation (RIA), Automatic Data Augmentation (ADA), and Collaborative Learning of Multi-Semantic Features (CL-MSF).

RIA retrieves external contextual evidence from a fixed Wikipedia corpus. ADA constructs reliable pseudo-labeled tuple pairs using bidirectional consistency, similarity-margin screening, and MC-Dropout-based uncertainty estimation. CL-MSF collaboratively learns digital, structural, and relational semantic features.

Under the self-supervised setting, MSSC-EM does not require manually labeled training pairs.

For additional technical details, please refer to the accompanying MSSC-EM manuscript.

## Requirements

The experiments reported in the paper were conducted using the following environment:

- Python 3.7
- PyTorch 1.7.1
- CUDA 11.0
- Hugging Face Transformers 4.4.2
- Sentence Transformers 1.0.4
- NVIDIA Apex for mixed-precision training
- NumPy
- Pandas
- scikit-learn
- NetworkX
- FAISS
- tqdm

### Environment Installation

1. Download the packaged experimental environment [`er.tar.gz`](https://drive.google.com/file/d/1MHRfyk5bp7jv1dz-dCByhnTL483G43tR/view?usp=sharing).

2. We recommend using `conda-pack` to reproduce the experimental environment:

```bash
pip install conda-pack
mkdir -p er
tar -xzf er.tar.gz -C er
source er/bin/activate
conda-unpack
```

3. Download and extract the pretrained language model from [`lm_model`](https://drive.google.com/file/d/13uzWfiZNfJewEkCtAfS4J1rX5td8CaWf/view?usp=sharing).

4. After extraction, update the corresponding pretrained-model path in `configs.json`.

## Datasets

We conduct experiments on eight representative and widely used entity matching benchmarks covering different domains and dataset sizes. These benchmark datasets were introduced or collected in the [DeepMatcher paper](http://pages.cs.wisc.edu/~anhai/papers1/deepmatcher-sigmod18.pdf).

The dataset paths and experimental configurations are provided in `configs.json`.

### Data Preparation

1. Download and extract the preprocessed benchmark datasets.

2. Create a `data/` directory in the repository root.

3. Place the extracted benchmark datasets in the `data/` directory following the paths specified in `configs.json`.

4. Check and, if necessary, update the dataset and pretrained-model paths in `configs.json`.

Dataset loading, tuple serialization, and preprocessing are implemented in `dataloader.py`. Attribute-level structural graph construction is implemented in `table2kg_attr.py`, while pseudo-labeled tuple-pair generation is implemented in `seeds.py`.

For example, pseudo-labeled pairs for the Fodors-Zagats dataset can be generated using:

```bash
python seeds.py \
  --data_name Structured/Fodors-Zagats \
  --seed 42 \
  --hard_sample
```

The generated tuple pairs are stored as `seeds.csv` in the corresponding dataset directory specified in `configs.json`.

The `--data_name` argument can be replaced with any dataset name defined in `configs.json`. For the three independent runs reported in the paper, use random seeds `42`, `52`, and `62`, respectively. The same random seed must be used for pseudo-label generation and the corresponding training run.

### Dataset Splitting and Leakage Control

For the supervised evaluation setting, each dataset is divided into training, validation, and test sets using a ratio of 3:1:1 before any training-dependent processing is performed.

- The training split is used for model training, pseudo-label generation, and training-graph construction.
- The validation split is used only for hyperparameter tuning and checkpoint selection.
- The test split is held out throughout training and model selection and is used only for final inference and performance evaluation.

Neither test-set labels nor test-derived training signals are used for model optimization, pseudo-label generation, training-graph construction, hyperparameter tuning, or checkpoint selection.

For the unsupervised evaluation setting, all benchmark tuples are treated as unlabeled inputs. Ground-truth labels are used only to compute the final evaluation metrics.

## Wikipedia Corpus and RIA Index

RIA uses the English Wikipedia dump `enwiki-20240301`, released on March 1, 2024 and downloaded from the official Wikimedia dump repository on March 5, 2024.

### Corpus Construction

The Wikipedia corpus is constructed using the following procedure:

1. Extract Wikipedia articles from the original dump.
2. Remove Wiki markup, HTML tags, references, tables, templates, and empty sections.
3. Retain the article titles and plain-text contents.
4. Divide the retained contents into passages of at most 256 tokens with a 32-token overlap.
5. Encode the passages using the Sentence Transformers model `all-MiniLM-L6-v2`.
6. Represent each passage as a 384-dimensional vector.
7. Apply L2 normalization to the passage embeddings.
8. Store the normalized embeddings in a FAISS `IndexFlatIP` index.

The resulting corpus contains approximately 14,621,897 passages extracted from 6,852,314 Wikipedia articles.

Because both passage and query embeddings are L2-normalized, inner-product retrieval using `IndexFlatIP` is equivalent to cosine-similarity retrieval.

Wikipedia corpus preprocessing, passage encoding, and FAISS index construction are performed only once. The resulting corpus and vector index remain fixed across all benchmark datasets, experimental runs, and evaluation settings.

The Wikipedia corpus and its vector index are constructed independently of the benchmark datasets. They contain no benchmark candidate pairs, match/non-match labels, or gold annotations.

### RIA Configuration

The RIA retrieval and tuple-augmentation procedure is implemented in `rag_enhancer.py`.

Before running the experiments, configure the following paths in `configs.json`:

- cleaned Wikipedia passages;
- Wikipedia passage embeddings;
- FAISS vector index;
- `all-MiniLM-L6-v2` model;
- benchmark datasets.

The principal RIA settings used in the experiments are:

```text
Wikipedia snapshot: enwiki-20240301
Passage length: 256 tokens
Passage overlap: 32 tokens
Passage encoder: all-MiniLM-L6-v2
Embedding dimension: 384
FAISS index: IndexFlatIP
Number of retrieved documents: K = 5
Document-level filtering threshold: tau = 0.5
Number of retained evidence sentences: L = 3
```

## Training with MSSC-EM

Before running the experiments, ensure that:

1. The required software dependencies have been installed.
2. The pretrained language model has been downloaded.
3. The benchmark datasets have been placed in the `data/` directory.
4. The Wikipedia passage embeddings and FAISS index are available.
5. The dataset, model, corpus, and index paths in `configs.json` are correct.
6. The required pseudo-labeled tuple pairs have been generated.
7. The random seed for the current run has been specified.

### Random Seeds

The random seed can be specified using the `--seed` argument. The selected seed is passed from `run_all.py` to `train.py`.

The main experimental results reported in the paper are obtained from three independent runs using random seeds `42`, `52`, and `62`.

Within each run, the random seed is applied to Python, NumPy, PyTorch, CUDA, and `PYTHONHASHSEED`:

```python
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
os.environ["PYTHONHASHSEED"] = str(seed)
```

Dataset partitions and hyperparameter settings remain fixed across the three runs, while model initialization, minibatch ordering, and stochastic dropout operations vary according to the specified seed.

Within each run, MC-Dropout performs multiple stochastic forward passes to estimate pair-level predictive uncertainty. This procedure is distinct from the three complete independent runs used to quantify run-to-run performance variability.

The final results are reported as the mean F1-score and sample standard deviation across the three independent runs.

### Running All Experiments

Generate the required pseudo-labeled pairs using the same random seed as the corresponding training run. Then run all configured experiments using:

```bash
python run_all.py --seed 42
python run_all.py --seed 52
python run_all.py --seed 62
```

Each command runs the datasets specified in `run_all.py` using the same dataset partitions and hyperparameter settings. The selected random seed is passed from `run_all.py` to `train.py`.

### Running One Dataset

The training and evaluation procedures are implemented in `train.py`.

For example, an experiment on the Fodors-Zagats dataset can be executed using:

```bash
python train.py \
  --data_name Structured/Fodors-Zagats \
  --seed 42
```

Additional feature settings, including `--literal`, `--digital`, `--structure`, `--name`, and `--use_rag`, are added by `run_all.py` according to the corresponding settings in `configs.json`.

### Experimental Outputs

Experimental logs are stored in:

```text
log/
```

Model checkpoints are stored in:

```text
checkpoint/
```

Evaluation-related code and outputs are located in:

```text
metrics/
```

The evaluation procedure reports F1-score, precision, and recall. The reported MSSC-EM results are obtained by aggregating the results of the three independent runs and calculating the mean and sample standard deviation.

## Main Experimental Settings

The principal settings used in the reported experiments are:

```text
Train/validation/test split: 3:1:1
Number of independent runs: 3
Random seeds: 42, 52, and 62
Number of MC-Dropout forward passes: 10
Uncertainty threshold: 0.05
DPLG similarity-margin threshold: 0.03
UNLG nearest neighbors: 10
UNLG negative prediction threshold: 0.5
RSF backbone: stsb-roberta-base
GCN embedding dimension: 128
Number of GCN layers: 2
Maximum sequence length: 256
Optimizer: AdamW
Learning rate: 2e-5
Mixed-precision training: fp16
```

Additional dataset-specific paths and experimental settings are provided in `configs.json`.

## Reproducing the Main Results

Use the following procedure to reproduce the main experimental results:

1. Reproduce or activate the provided software environment.
2. Download and configure the pretrained language model.
3. Download and place the benchmark datasets in the configured directories.
4. Prepare the fixed Wikipedia corpus, passage embeddings, and FAISS index.
5. Verify all paths and parameters in `configs.json`.
6. Generate the required pseudo-labeled tuple pairs using `seeds.py`.
7. Run `run_all.py` three times using random seeds `42`, `52`, and `62`.
8. Collect the evaluation results from the three independent runs.
9. Calculate the mean F1-score and sample standard deviation.

## Acknowledgement

We use code adapted from [DITTO](https://github.com/megagonlabs/ditto) and [AttrGNN](https://github.com/thunlp/explore-and-evaluate).
