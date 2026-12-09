# Semantic Ads Transfer

This project uses US ESCI relevance judgments to study how well search ranking transfers to Spain and Japan. The planned teacher will score and rank candidate products, then pass its judgments to a smaller student model. The current pipeline prepares the data for those experiments. A **slate** is one search query together with its candidate products. [Experiment design](01_ESCI_Semantic_Cross_Market_Ads_Ranking.md)

## Run preprocessing

### In Colab

Mount Drive and set the notebook working directory to the project root so Python can import `data` and `configs`. Use Python 3.10 or later with `pyarrow` and `datasets`. The current scratchpad loads a Hugging Face dataset saved on Drive. [Colab scratchpad](notebooks/scratchpad_data_proc.ipynb)

```python
from pathlib import Path

from datasets import load_from_disk

from configs.esci import load_esci_config
from data.process_esci import process_hf_esci

config = load_esci_config()
esci = load_from_disk(str(config.raw_dir))
manifest = process_hf_esci(esci, config=config)
```

If you already have the `DatasetDict` from `datasets.load_dataset("tasksource/esci")`, pass that object to `process_hf_esci`. The default output directory is `/content/drive/MyDrive/llm_expts/datasets/amazon_esci_processed`. For another run, pass an unused directory such as `output_dir=Path("/content/drive/MyDrive/llm_expts/datasets/amazon_esci_run_02")`.

### From the terminal

Run these commands from the project root. Choose `tasksource` for a saved Hugging Face dataset or cache and `raw` for Amazon's separate examples and products Parquet files.

```bash
python -m data.process_esci --source tasksource
python -m data.process_esci --source raw
```

The CLI accepts `--config`, `--raw-dir`, `--output-dir`, `--seed`, and `--log-level`. Explicit arguments override the corresponding JSON settings. For the same raw-file workflow from Python, call `process_esci(raw_dir=Path("raw_esci"), output_dir=Path("processed_esci"))` from a notebook or script after importing it from `data.process_esci`. Both Python entry points return the run manifest.

### Watch a run

The Python entry points turn on progress logging automatically. In Colab, the messages appear under the running cell. In the terminal, progress goes to standard error and the final JSON manifest goes to standard output. At the default `INFO` level, look for counts while reading judgments and Amazon product metadata, each market's split and exclusion counts, and the start and finish of each output file. Long reads and writes report progress at batch boundaries, at most once every 10 seconds by default. Missing product metadata appears as a warning.

Change `logging.level` or `logging.progress_interval_seconds` in the JSON config to adjust the console output. For a one-off CLI run, `--log-level WARNING` shows warnings and errors. [ESCI settings](configs/esci.json)

## How the code works

### 1. Load the settings and open the source

| Function or class | What it does |
| --- | --- |
| `load_esci_config(path)` | Reads the JSON settings, validates their values, and builds an `EsciConfig`. Call it directly to inspect the settings, load an alternate JSON file, or find the configured Drive paths. The processing functions load the defaults when no config is supplied. |
| `EsciConfig` | Holds the settings a run needs, including paths, release flags, per-market rules, gains, product fields, batch sizes, and logging. Edit the JSON file for routine settings changes. |
| `main()` | Handles the CLI. It reads arguments and settings, selects a source, opens a saved or cached Hugging Face dataset when requested, and prints the manifest. Invoke it with `python -m data.process_esci`. |
| `process_hf_esci(dataset)` | Coordinates a run for a Hugging Face `DatasetDict` with source `train` and `test` splits. Each judgment already carries its product attributes. |
| `process_esci(raw_dir, output_dir)` | Coordinates a run for the two original Amazon Parquet files. It builds and splits the slates before looking up product metadata for the candidates that will be exported. |
| `check_output_dir(output_dir)` | Stops a run early if its destination already exists. The entry points call it before they read the input. |

[Config loader](configs/esci.py) · [Processor](data/process_esci.py)

### 2. Turn judgments into query slates

A source row represents one judgment for a query and a product. A ranking experiment needs all the products for that query together. These helpers run automatically during processing.

| Function or class | What it does |
| --- | --- |
| `iter_hf_batches()` | Reads the required columns from the Hugging Face train and test sets in Arrow batches and adds the source split name to each batch. The raw-file reader gets that split name from the examples Parquet file. |
| `read_slates()` | Filters input rows to the configured release and locales, maps full labels such as `Exact` to short ESCI codes, and collects every candidate for each locale and query ID. Candidates stay together even when their rows arrive in different batches. |
| `Candidate` | Holds one product ID and its relevance judgment. It can also hold product text supplied with a joined Hugging Face row. |
| `Slate` | Holds the original query text, locale, query ID, and ordered list of candidates. It also stores a normalized query key used during splitting. |
| `normalize_query()` | Uses Unicode NFKC, case folding, and whitespace collapsing for text comparisons. For example, `"  ＣＡＦÉ   MOLIDO "` becomes `"café molido"` for overlap checks. Exports retain the original query text. |

### 3. Allocate train, validation, and distillation queries

`split_slates()` starts with the source train and test pools. It excludes training queries whose ID appears in test in the same locale, or whose normalized text appears in test in any configured locale. Then it applies each market's rule to the remaining eligible query IDs. The source test queries keep their candidates and judgments.

| Function or method | What it does |
| --- | --- |
| `SplitRule` | Specifies one market's labeled training quota and names the pool for the remaining eligible queries. Set it under `splits.locales` in the JSON. |
| `SplitRule.__post_init__()` | Runs when a rule is created. It checks that exactly one of `train_percent` and `train_queries` is set, validates its range, and checks the name of the remainder pool. |
| `SplitRule.training_count()` | Converts the configured rule and available query count into a training quota. For example, 70% of 11 eligible IDs rounds down to 7. A fixed quota of 500 requests 500 IDs. |
| `choose_training_groups()` | Selects whole groups of IDs that share the same normalized query text. Two IDs in one group count as two toward the quota and stay in one pool. The run reports an error if the exact quota cannot be met. |
| `split_order()` | Gives those groups a repeatable order using the run seed, locale, and normalized text. It is local to `choose_training_groups()`, so changing the input row order leaves membership unchanged. |

| Market | Labeled `train` | Remaining eligible queries |
| --- | --- | --- |
| US | 70%, rounded down | `validation` with labels |
| ES | 500 query IDs | `pseudo_train` for teacher labeling |
| JP | 500 query IDs | `pseudo_train` for teacher labeling |

### 4. Format product text and publish the files

| Function | What it does |
| --- | --- |
| `product_serializer()` | Builds the formatter using the order and display names in `products.fields`. Its inner function, `format_text()`, trims and collapses whitespace, skips empty fields, and joins attributes on separate lines. For example, the title `" Trail  Shoe "` becomes `"Title: Trail Shoe"`. |
| `load_product_text()` | For the separate Amazon files, matches metadata using both locale and product ID. A candidate with missing metadata is kept with empty text and counted. The Hugging Face path gets product text from the data in each judgment. |
| `write_slates()` | Writes one market split with one Parquet row per query. Each row includes `locale`, `query_id`, `query`, and a list of products. Labeled candidates have `product_id`, `product_text`, `esci_label`, and `gain`. `pseudo_train` candidates contain product ID and text only, so the teacher can supply the labels. |
| `publish_splits()` | Stages output files such as `us/train.parquet` and `jp/pseudo_train.parquet`, then moves the completed dataset to the configured destination. The resulting `manifest.json` records the source and settings, counts by split, query exclusions, and missing metadata. |

### 5. Report progress during processing

| Function or method | What it does |
| --- | --- |
| `configure_logging()` | Configures timestamped output on the project logger and reuses its handler across notebook runs. Both processing entry points call it automatically. |
| `ProgressLogger.__init__()` | Starts timing a batch operation and reports its expected size, when available. Reads count input rows and writes count query slates. |
| `ProgressLogger.advance()` | Adds the latest batch to the running count and emits an update when the configured interval has elapsed. |
| `ProgressLogger.finish()` | Reports the final count and elapsed time after the operation succeeds. |

[Logging implementation](project_logging.py)

## Progress report

1. Set up the repository structure, notebook workspace, and Git ignore rules for local environments and generated data.
2. Implemented both ESCI input paths, reproducible query-level splits, test-overlap checks, and unlabeled exports for distillation.
3. Centralized settings in JSON and documented the processor and configuration APIs. Verified both inputs, quota handling, test preservation, and label-free `pseudo_train` exports with local fixtures.
4. Recorded a completed Hugging Face ESCI run in the Colab scratchpad using the large release and seed 42. The saved manifest reports the following query counts. [Saved run output](notebooks/scratchpad_data_proc.ipynb)

   | Market | Train | Validation or pseudo-train | Test | Excluded from source train |
   | --- | ---: | ---: | ---: | ---: |
   | US | 52,361 | 22,441 validation | 22,458 | 86 |
   | ES | 500 | 10,776 pseudo-train | 3,844 | 60 |
   | JP | 500 | 12,923 pseudo-train | 4,667 | 37 |

5. Added console progress logging for notebook and CLI preprocessing.

The next milestone is an evaluation harness and a directly supervised multilingual ranking baseline.
