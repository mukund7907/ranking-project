"""Turn ESCI query slates into chat examples for pointwise relevance prediction.

Each candidate gets an independent prompt. Training rows add one assistant label
token and mask the prompt out of the loss. Inference rows end at the assistant
answer boundary. Both retain the IDs needed to join predictions back to slates.
"""

import json
import re
from bisect import bisect_right
from collections.abc import Collection, Mapping
from itertools import accumulate, chain
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import monotonic
from typing import TYPE_CHECKING
from uuid import uuid4

from datasets import Dataset, DatasetDict, Features, List, Value, load_from_disk

from .data_processor import load_config

# Older Colab notebooks may put src on sys.path and import data directly.
if __package__ == "data":
    from logger import Logger
else:
    from ..logger import Logger

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


ESCI_CODES = ("E", "S", "C", "I")
IGNORE_INDEX = -100

SYSTEM_PROMPT = """You judge how relevant one product is to a shopping query.
Use the query and product details as evidence. Respond with one uppercase letter.
E means Exact. The product matches the requested item and its important requirements.
S means Substitute. The product can serve the same purpose but differs in an important way.
C means Complement. The product is useful alongside the requested item, such as an accessory.
I means Irrelevant. The product does not meet the need and is not useful alongside the item.
Return only E, S, C or I."""


def _render_chats(
    tokenizer: "PreTrainedTokenizerBase",
    pairs: list[tuple[str, str]],
) -> list[str]:
    """Render query and product-text pairs as open assistant prompts."""

    conversations = [
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Query: {query}\n\nProduct:\n{product}"},
        ]
        for query, product in pairs
    ]

    return tokenizer.apply_chat_template(
        conversations,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


class _PointwiseTokenizer:
    """Render and encode prompt-only chats with a verified one-token answer.

    The tokenizer must support system and user messages and consistently end its
    rendered prompt at the assistant answer boundary. Reserve one token in the
    shared budget so the same query and product produce identical prompt tokens
    whether or not a supervised answer is appended.
    """

    def __init__(self, tokenizer: "PreTrainedTokenizerBase", max_length: int):
        """Initialize with a Hugging Face chat tokenizer and verify all four labels."""

        self.tokenizer = tokenizer
        self.prompt_budget = max_length - 1

        if not tokenizer.chat_template:
            raise ValueError("Use a tokenizer with a chat template.")

        # The probe's product marker identifies the fixed text the template
        # adds between the end of the user's content and the assistant answer.
        marker = "ESCI_PRODUCT_BOUNDARY_PROBE"
        probe = self.render([("running shoes", marker)])[0]
        _, found, self.answer_boundary = probe.rpartition(marker)
        if not found or not self.answer_boundary:
            raise ValueError("The chat template must end with a stable assistant answer boundary.")

        prompt_ids, *completions = self.encode([probe, *(probe + code for code in ESCI_CODES)])
        self.class_token_ids = {}

        for code, completed_ids in zip(ESCI_CODES, completions):
            if (
                len(completed_ids) != len(prompt_ids) + 1
                or completed_ids[:-1] != prompt_ids
                or completed_ids[-1] in tokenizer.all_special_ids
            ):
                raise ValueError(
                    f"The chat tokenizer must append {code!r} as exactly one token "
                    "at the assistant answer boundary."
                )
            self.class_token_ids[code] = completed_ids[-1]

        if len(set(self.class_token_ids.values())) != len(ESCI_CODES):
            raise ValueError("The four ESCI codes must have distinct token IDs.")

    def render(self, pairs: list[tuple[str, str]]) -> list[str]:
        """Render a batch of query and product-text pairs as open assistant chats.

        Each output string contains the common system instructions, one query,
        one product and the model's answer prefix. The template receives
        ``enable_thinking=False`` so models with a thinking mode can go straight
        to the label. Rendered strings preserve the original query language.
        """

        return _render_chats(self.tokenizer, pairs)

    def encode(self, texts: list[str]) -> list[list[int]]:
        """Return unpadded token ID lists for the supplied strings."""

        # The chat template already supplies the model's special tokens.
        return self.tokenizer(
            texts,
            add_special_tokens=False,
            padding=False,
            truncation=False,
            return_attention_mask=False,
            verbose=False,
        )["input_ids"]

    def fit(self, query: str, product: str, prompt: str, ids: list[int]) -> tuple[str, list[int]]:
        """Return the rendered prompt and IDs within the shared prompt budget.

        Accept the original query and product text along with their rendered
        prompt and IDs. Reuse the supplied prompt when it fits. For longer
        inputs, trim the end of the product text and render again so the query,
        system instructions and assistant boundary stay intact. The product
        title is serialized first by preprocessing and gets priority.

        Raises
        ------
        ValueError
            If the prompt still exceeds the budget with empty product text or
            if this row uses a different assistant answer boundary from the probe.
        """

        if len(ids) > self.prompt_budget:
            if self.tokenizer.is_fast:
                # Offsets let us keep the exact source prefix, including field
                # labels, line breaks and complete Unicode characters.
                offsets = self.tokenizer(
                    product,
                    add_special_tokens=False,
                    return_offsets_mapping=True,
                    verbose=False,
                )["offset_mapping"]
                keep = min(len(offsets), self.prompt_budget)
            else:
                offsets = None
                product_ids = self.encode([product])[0]
                keep = min(len(product_ids), self.prompt_budget)

            while True:
                if offsets is not None:
                    shortened = product[:offsets[keep - 1][1]] if keep else ""
                else:
                    shortened = self.tokenizer.decode(
                        product_ids[:keep],
                        clean_up_tokenization_spaces=False,
                    )

                prompt = self.render([(query, shortened)])[0]
                ids = self.encode([prompt])[0]

                if len(ids) <= self.prompt_budget:
                    break
                if keep == 0:
                    raise ValueError(
                        f"The system prompt and query {query!r} exceed the token budget. "
                        "Increase max_length."
                    )

                keep = max(0, keep - (len(ids) - self.prompt_budget))

        if not prompt.endswith(self.answer_boundary):
            raise ValueError("The rendered chat used a different assistant answer boundary.")

        return prompt, ids


def _tokenize_batch(
    batch: Mapping,
    *,
    encoder: _PointwiseTokenizer,
    split_name: str,
    supervised: bool,
) -> dict[str, list]:
    """Expand one batch of slates, keeping the original candidate order.

    Parameters
    ----------
    batch : Mapping
        Hugging Face column lists with ``locale``, ``query_id``, ``query`` and
        ``products`` from the slate processor.
    encoder : _PointwiseTokenizer
        Renderer and encoder configured for this run's tokenizer and budget.
    split_name : str
        Output split name, included in error messages.
    supervised : bool
        Append a gold token and make a causal loss mask when true. The other
        mode emits a prompt ending at the prediction position.

    Returns
    -------
    dict[str, list]
        Output columns with one element per candidate, including unpadded
        input IDs, attention masks and optional labels. Gold codes and gains
        are separate metadata used for evaluation.
    """

    fields = (
        "locale",
        "query_id",
        "product_id",
        "candidate_index",
        "esci_label",
        "gain",
        "input_ids",
        "attention_mask",
        "prompt_length",
    )
    output = {field: [] for field in fields}
    if supervised:
        output["labels"] = []

    candidates = [
        (locale, query_id, query, index, product)
        for locale, query_id, query, products in zip(
            batch["locale"],
            batch["query_id"],
            batch["query"],
            batch["products"],
        )
        for index, product in enumerate(products)
    ]
    if not candidates:
        return output

    pairs = [(query, product["product_text"]) for _, _, query, _, product in candidates]
    prompts = encoder.render(pairs)
    tokenized_prompts = encoder.encode(prompts)

    for candidate, prompt, prompt_ids in zip(candidates, prompts, tokenized_prompts):
        locale, query_id, query, index, product = candidate
        gold = product.get("esci_label")

        if (supervised or gold is not None) and gold not in encoder.class_token_ids:
            raise ValueError(
                f"Invalid ESCI label {gold!r} in {split_name}, "
                f"query {query_id!r}, product {product['product_id']!r}."
            )

        _, prompt_ids = encoder.fit(query, product["product_text"], prompt, prompt_ids)
        prompt_length = len(prompt_ids)

        if supervised:
            answer_id = encoder.class_token_ids[gold]
            input_ids = [*prompt_ids, answer_id]
            output["labels"].append([IGNORE_INDEX] * prompt_length + [answer_id])
        else:
            input_ids = prompt_ids

        output["locale"].append(locale)
        output["query_id"].append(query_id)
        output["product_id"].append(product["product_id"])
        output["candidate_index"].append(index)
        output["esci_label"].append(gold)
        output["gain"].append(product.get("gain"))
        output["input_ids"].append(input_ids)
        output["attention_mask"].append([1] * len(input_ids))
        output["prompt_length"].append(prompt_length)

    return output


def _build_previews(
    source: DatasetDict,
    tokenizer: "PreTrainedTokenizerBase",
    supervised_names: Collection[str],
) -> list[dict]:
    """Render up to two sampled query-product chats as plain text.

    Sample source queries across the available splits with a fixed seed. Skip
    duplicate query IDs within a locale and slates with no candidates, using
    source order to find replacements when necessary. Each preview shows the
    first product for the sampled query, with its full product text.

    Return the query and product IDs, rendered inference prompt, and the chat
    with the gold answer appended for supervised examples. Rendering here
    consists only of applying the chat template to the source text.
    """

    splits = [(name, split.with_format(None)) for name, split in source.items() if len(split)]
    if not splits:
        return []

    # Treat the splits as one row range to sample without copying slate data.
    split_ends = list(accumulate(len(split) for _, split in splits))
    positions = range(split_ends[-1])
    sample = Random(42).sample(positions, min(2, len(positions)))

    previews = []
    seen_queries = set()

    for position in chain(sample, positions):
        split_index = bisect_right(split_ends, position)
        split_name, split = splits[split_index]
        start = split_ends[split_index - 1] if split_index else 0
        slate = split[position - start]
        query_key = (slate["locale"], slate["query_id"])

        if not slate["products"] or query_key in seen_queries:
            continue

        product = slate["products"][0]
        prompt = _render_chats(tokenizer, [(slate["query"], product["product_text"])])[0]
        gold = product.get("esci_label")
        chat = prompt + gold if split_name in supervised_names and gold in ESCI_CODES else prompt

        previews.append(
            {
                "split": split_name,
                "query_id": slate["query_id"],
                "product_id": product["product_id"],
                "prompt": prompt,
                "chat": chat,
                "esci_label": gold,
            }
        )
        seen_queries.add(query_key)

        if len(previews) == 2:
            break

    return previews


def preview_chat_templates(
    path: str | Path,
    tokenizer: "PreTrainedTokenizerBase",
    *,
    split: str | None = None,
) -> list[str]:
    """Render two example prompts for inspection before tokenization.

    Sample up to two distinct queries and use the first product from each.
    Apply the same chat template settings as the converter to the full product
    text, stopping where the assistant would answer.

    Parameters
    ----------
    path : str or pathlib.Path
        Directory containing the saved, preprocessed ESCI DatasetDict.
    tokenizer : PreTrainedTokenizerBase
        Chat tokenizer for the model you plan to use for conversion.
    split : str or None, optional
        Split to sample, such as ``"us_train"``. Omit it to sample across all splits.

    Returns
    -------
    list[str]
        Up to two ready-to-print chat prompts from a repeatable sample.

    Raises
    ------
    ValueError
        If the saved dataset has the wrong type or the requested split is missing.
    """

    source = load_from_disk(Path(path).expanduser())
    if not isinstance(source, DatasetDict):
        raise ValueError("Expected a saved DatasetDict of ESCI query slates.")

    if split is not None:
        if split not in source:
            raise ValueError(f"Unknown source split {split!r}.")
        source = DatasetDict({split: source[split]})

    return [preview["prompt"] for preview in _build_previews(source, tokenizer, ())]


def _pair_features(slate_features: Features, supervised: bool) -> Features:
    """Define the output schema, including typed columns for an empty split.

    Accept the source slate schema and supervision mode. Preserve the source
    ID types, store token lists and the prompt length, and include causal loss
    labels only for supervised splits.
    """

    features = Features(
        {
            "locale": slate_features["locale"],
            "query_id": slate_features["query_id"],
            "product_id": slate_features["products"].feature["product_id"],
            "candidate_index": Value("int32"),
            "esci_label": Value("string"),
            "gain": Value("float64"),
            "input_ids": List(Value("int32")),
            "attention_mask": List(Value("int8")),
            "prompt_length": Value("int32"),
        }
    )
    if supervised:
        features["labels"] = List(Value("int32"))

    return features


def convert_to_chat_template(
    path: str | Path,
    tokenizer: "PreTrainedTokenizerBase",
    *,
    output_dir: str | Path | None = None,
    max_length: int = 384,
    batch_size: int = 32,
    num_proc: int = 1,
    supervised_splits: Collection[str] | None = None,
    logging_config: Mapping | None = None,
) -> tuple[DatasetDict, list[dict]]:
    """Save model-specific, pointwise chat inputs from a processed ESCI dataset.

    1. Open the saved slate DatasetDict and verify that each ESCI answer is
       a distinct single token at this tokenizer's assistant answer boundary.
    2. Sample up to two distinct queries and render one full chat per query
       for inspection.
    3. Expand each slate into one row per candidate. When requested, map
       portions of each split across CPU workers. Render the same prompt
       format across all splits, shortening product text to fit the token
       budget while keeping the query and assistant boundary intact.
    4. For supervised splits, append the gold answer token and set every
       prompt position in ``labels`` to -100. Other splits end at the assistant
       answer boundary and omit the loss-label column.
    5. Save the datasets, the class token IDs and settings in
       ``tokenization.json``, and the rendered samples in ``chat_previews.txt``.
       Reload the saved datasets for the caller.

    Parameters
    ----------
    path : str or pathlib.Path
        Directory produced by ``download_and_process_dataset`` or another
        DatasetDict with the same slate schema.
    tokenizer : PreTrainedTokenizerBase
        The chat tokenizer for the model that will consume the examples.
    output_dir : str or pathlib.Path, optional
        Unused destination directory. The default is a sibling of ``path``
        with a suffix derived from the tokenizer's model name.
    max_length : int, optional
        Maximum total tokens per example, including the label when present.
        Defaults to 384. All splits reserve the final position for the answer.
    batch_size : int, optional
        Number of source slates per worker batch. Each slate can emit many pairs.
    num_proc : int, optional
        Maximum number of CPU processes for mapping one split at a time.
        The default of 1 runs in the main process. For example, 2 maps larger
        splits across two workers and joins their results in input order.
        Each worker processes its own batch, so higher values can use more RAM.
    supervised_splits : collection of str, optional
        Exact names of splits that should carry an answer token and loss
        labels. Defaults to train and validation, including the market-prefixed
        names. Pass only train split names for generation-based validation,
        or an empty collection for prompt-only output on every split.
    logging_config : Mapping or None, optional
        Settings from the project's ``logging`` section. When omitted, the
        repository config supplies the settings. INFO messages show the source,
        tokenizer, split counts, elapsed times and output location.

    Returns
    -------
    tuple[DatasetDict, list[dict]]
        Reloaded tokenized splits and up to two rendered chats from distinct
        source queries. Previews contain full product text. Each dataset row
        keeps ``locale``, ``query_id``, ``product_id``, candidate
        position and any available gold metadata. The model inputs are
        ``input_ids`` and ``attention_mask``. To score a supervised example,
        slice both to ``row["prompt_length"]`` to exclude its answer token.

    Raises
    ------
    FileExistsError
        If the destination already exists.
    ValueError
        If the dataset, tokenizer, split selection, token budget or worker count is invalid.
    """

    if max_length < 2 or batch_size < 1:
        raise ValueError("max_length must be at least 2 and batch_size must be positive.")

    if type(num_proc) is not int or num_proc < 1:
        raise ValueError("num_proc must be a positive integer.")

    source_path = Path(path).expanduser().resolve()
    model_name = tokenizer.name_or_path or type(tokenizer).__name__

    if output_dir is None:
        suffix_name = Path(model_name).name if Path(model_name).is_absolute() else model_name
        suffix = re.sub(r"[^a-zA-Z0-9_.-]+", "--", suffix_name).strip(".-")
        destination = source_path.with_name(f"{source_path.name}_tokenized_{suffix}")
    else:
        destination = Path(output_dir).expanduser()

    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Choose an unused tokenization output directory: {destination}")

    if logging_config is None:
        logging_config = load_config().get("logging")
    logger = Logger("chat_and_tokenize", logging_config)

    logger.info("Loading slates from %s", source_path)
    source = load_from_disk(source_path)
    if not isinstance(source, DatasetDict):
        raise ValueError("Expected a saved DatasetDict of ESCI query slates.")

    if supervised_splits is None:
        supervised_names = {
            name
            for name in source
            if name in {"train", "validation"} or name.partition("_")[2] in {"train", "validation"}
        }
    else:
        supervised_names = set(supervised_splits)
        unknown = supervised_names.difference(source)
        if unknown:
            raise ValueError(f"Unknown supervised splits: {', '.join(sorted(unknown))}")

    logger.info("Preparing %s with a %s-token budget", model_name, f"{max_length:,}")
    encoder = _PointwiseTokenizer(tokenizer, max_length)
    logger.info("Verified ESCI answer token IDs %s", encoder.class_token_ids)
    previews = _build_previews(source, tokenizer, supervised_names)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".esci-tokens-", dir=destination.parent) as temporary_dir:
        work_dir = Path(temporary_dir)
        processed = DatasetDict()

        for name, split in source.items():
            split = split.with_format(None)
            supervised = name in supervised_names
            features = _pair_features(split.features, supervised)
            workers = min(num_proc, len(split))

            mode = "supervised" if supervised else "prompt-only"
            logger.info(
                "Tokenizing %s in %s mode (slates=%s, workers=%d)",
                name,
                mode,
                f"{len(split):,}",
                workers,
            )
            started = monotonic()

            if workers:
                fingerprint = uuid4().hex
                processed[name] = split.map(
                    _tokenize_batch,
                    batched=True,
                    batch_size=batch_size,
                    num_proc=workers if workers > 1 else None,
                    remove_columns=split.column_names,
                    features=features,
                    cache_file_name=str(work_dir / f"{fingerprint}.arrow"),
                    new_fingerprint=fingerprint,
                    fn_kwargs={
                        "encoder": encoder,
                        "split_name": name,
                        "supervised": supervised,
                    },
                    desc=f"Tokenizing {name}",
                )
            else:
                processed[name] = Dataset.from_dict(
                    {column: [] for column in features},
                    features=features,
                    split=name,
                )

            logger.info(
                "Finished %s in %.1fs (pairs=%s)",
                name,
                monotonic() - started,
                f"{len(processed[name]):,}",
            )

        # Create an Arrow shard even when a split has no pairs so it can reload.
        staged_output = work_dir / "output"
        empty_splits = {name: 1 for name, split in processed.items() if not len(split)}
        total_pairs = sum(len(split) for split in processed.values())

        logger.info("Saving %s query-product pairs to %s", f"{total_pairs:,}", destination)
        processed.save_to_disk(staged_output, num_shards=empty_splits)

        settings = {
            "tokenizer": model_name,
            "max_length": max_length,
            "num_proc": num_proc,
            "supervised_splits": sorted(supervised_names),
            "system_prompt": SYSTEM_PROMPT,
            "enable_thinking": False,
            "class_token_ids": encoder.class_token_ids,
        }
        (staged_output / "tokenization.json").write_text(
            json.dumps(settings, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        # A plain text file shows the actual chat formatting in an editor.
        preview_text = "\n\n".join(
            f"Example {index} ({preview['split']}, query {preview['query_id']}, "
            f"product {preview['product_id']})\n\n{preview['chat']}"
            for index, preview in enumerate(previews, start=1)
        )
        (staged_output / "chat_previews.txt").write_text(preview_text, encoding="utf-8")

        # Publish the dataset and its accompanying files together.
        del processed
        staged_output.rename(destination)

    saved = load_from_disk(destination)
    logger.info("Saved tokenized dataset to %s", destination)
    logger.info("Saved %d chat previews to %s", len(previews), destination / "chat_previews.txt")

    return saved, previews
