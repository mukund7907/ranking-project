# ESCI ranking project progress

The project uses Amazon Shopping Queries data to study how a US-trained relevance
teacher transfers to Spain and Japan. The first version trains the teacher to
assign one ESCI label to one query–product pair. The pipeline now prepares query
slates and turns them into model-specific chat inputs.
[Experiment design](01_ESCI_Semantic_Cross_Market_Ads_Ranking.md)

## ESCI preprocessing

- Load the saved Amazon ESCI dataset or use the Hugging Face cache. Group each
  query's candidates, clean their text, and map judgments to E, S, C or I and
  their configured ranking gains.
- Build reproducible market splits by query. Exclude source-train IDs that occur
  in same-market test and normalized texts that occur in any configured test
  market. Keep the official test judgments with their original queries.
- Save and reload market splits such as `us_train` and `jp_test`. Configuration
  controls the source and output paths, split quotas, gain mapping and logger.
  The Colab setup imports from the repo root, and the default JSON path resolves
  independently of the working directory.
  [Processor](src/data/data_processor.py) · [Config](src/configs/global_config.json) ·
  [Logger](src/logger.py)

The completed Colab preprocessing run recorded these query counts.

| Market | Training | Validation | Official test | Source-train queries excluded |
| --- | ---: | ---: | ---: | ---: |
| US | 52,361 | 22,441 | 22,458 | 86 |
| ES | 500 | 10,776 | 3,844 | 60 |
| JP | 500 | 12,923 | 4,667 | 37 |

## Pointwise chat preparation

- Expand each query slate into one independent prompt per product while
  retaining locale, query ID, product ID and candidate position. Evaluation
  can use those fields to group product predictions back into query slates.
- Render the model's chat template with a shared ESCI system instruction.
  A 384-token default budget reserves one position for the answer. Long
  examples shorten the product text while keeping the query and answer
  boundary intact.
- Append one verified E, S, C or I token in supervised splits and mask every
  prompt position with `-100`. Prompt-only splits end at the assistant answer
  boundary. Both modes keep any gold label and gain as separate evaluation
  metadata.
- Save each tokenizer's output in its own directory. The saved
  `tokenization.json` records the four class token IDs and run settings.
  The converter also returns up to two rendered chats from sampled queries
  and saves their full text in `chat_previews.txt`.
  [Pointwise converter](src/data/chat_and_tokenize.py)

### Run from the notebook

Install `requirements.txt` in the notebook environment and use the repo root as
the working directory. The tokenizer should match the model that will consume the
examples. [Requirements](requirements.txt) · [Hugging Face chat templates](https://huggingface.co/docs/transformers/en/chat_templating)

```python
from transformers import AutoTokenizer

from src.data.chat_and_tokenize import convert_to_chat_template
from src.data.data_processor import load_config

config = load_config()
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
tokenized, previews = convert_to_chat_template(
    config["paths"]["output_dir"],
    tokenizer,
    num_proc=2,
)
for preview in previews:
    print(preview["chat"], end="\n\n")
```

To inspect the format before a full run, import `preview_chat_templates` from
the same module and call it with the processed dataset path and tokenizer. It
returns the rendered prompts as strings for display in the notebook.

On a Colab CPU, compare `num_proc=2` against the default of 1 on a representative
subset. Fast tokenizers can already use threads in the notebook process, and
each worker adds its own slate batches and memory use. Compare the elapsed times
in the split logs before choosing a worker count for the full run.

By default, train and validation splits contain loss labels and test splits
contain prompts ready for scoring. For generation-based validation, pass only
the training split names in `supervised_splits`. With an existing supervised
row, slice `input_ids` and `attention_mask` at `prompt_length` to get the
same prompt. When batching supervised inputs for training, use a collator
that preserves the existing masks and pads the labels with `-100`.

## Verification and next milestone

Local regression tests cover the Colab import, market splits, test overlap,
save and reload, and the pointwise label mask. A small run with the real
Qwen3-0.6B tokenizer also verified all four single-token answers at the
assistant boundary and checked truncation on Japanese text.

The next milestone is a full tokenization run with the selected teacher
tokenizer, followed by a pointwise evaluation harness. That harness will
score the four class logits at the assistant boundary and group product
scores by query for ranking metrics before teacher fine-tuning and distillation.
