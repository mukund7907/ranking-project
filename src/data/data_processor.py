"""Prepare Amazon ESCI judgments for search-ranking experiments.

Each source row records the relevance of one product to a search query.
The processor groups those rows into slates, where each slate contains one
query and all of its candidate products, labels and gains.

Use :func:`download_and_process_dataset` from a notebook or script to build the
market splits. The same Hugging Face DatasetDict is saved to disk and returned.
"""

import json
import random
import unicodedata
from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from datasets import (
    ClassLabel,
    Dataset,
    DatasetDict,
    Features,
    List,
    Value,
    load_dataset,
    load_from_disk,
)

# Existing Colab notebooks may put src on sys.path and import data directly.
if __package__ == "data":
    from logger import Logger
else:
    from ..logger import Logger

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "global_config.json"
QUERY_COLUMNS = ("product_locale", "query_id", "query")
PRODUCT_FIELDS = {
    "product_title": "Title",
    "product_brand": "Brand",
    "product_color": "Color",
    "product_bullet_point": "Bullet points",
    "product_description": "Description",
}

QueryId = int | str


@dataclass
class Query:
    """Store the information needed to split a query and rebuild its slate.

    Attributes
    ----------
    text : str
        Display text from the first source row for this query ID, with
        whitespace collapsed. This is the text written to the output.
    normalized_text : str
        Comparison key used to group equivalent text and check for overlap
        with the official test set.
    rows : list[int]
        Zero-based positions in one source split. Positions are appended in
        source order and later used to retrieve the candidate judgments.
    """

    text: str
    normalized_text: str
    rows: list[int] = field(default_factory=list)


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    """Read the settings used by the processor and logger.

    Parameters
    ----------
    path : str or pathlib.Path, optional
        Path to a UTF-8 JSON file. The default points to
        ``src/configs/global_config.json`` inside the repository.

    Returns
    -------
    dict
        A fresh configuration dictionary. A notebook caller can edit values
        such as ``config["paths"]["output_dir"]`` before passing it to
        :func:`download_and_process_dataset`. Validation happens during processing.

    Raises
    ------
    OSError
        If the file cannot be opened or read.
    json.JSONDecodeError
        If the contents are invalid JSON.
    """

    with Path(path).expanduser().open(encoding="utf-8") as config_file:
        return json.load(config_file)


def _load_source(raw_dir: Path, dataset_id: str, logger: Logger) -> DatasetDict:
    """Open a local ESCI copy or let Hugging Face load the Hub dataset.

    Parameters
    ----------
    raw_dir : pathlib.Path
        Location of a local Hugging Face DatasetDict saved with
        ``save_to_disk``. An existing path is opened as a saved dataset.
    dataset_id : str
        Hub dataset ID, such as ``"tasksource/esci"``. When the local path is
        absent, Hugging Face uses its standard cache or downloads the dataset.
    logger : Logger
        Receives a message identifying the source selected for the run.

    Returns
    -------
    DatasetDict
        The source data with at least ``train`` and ``test`` splits.

    Raises
    ------
    ValueError
        If the loaded object lacks the expected DatasetDict structure.
        Errors opening the local dataset or fetching it from the Hub propagate
        to the caller.
    """

    if raw_dir.exists():
        logger.info("Loading source from %s", raw_dir)
        source = load_from_disk(raw_dir)
    else:
        logger.info("Loading %s from Hugging Face or its local cache", dataset_id)
        source = load_dataset(dataset_id)

    if not isinstance(source, DatasetDict) or not {"train", "test"} <= source.keys():
        raise ValueError("Expected a Hugging Face DatasetDict with train and test splits.")

    return source


def _clean_text(text: str | None) -> str:
    """Return display text with whitespace collapsed to single spaces.

    Accept a source string or ``None`` for missing text. Spelling, punctuation
    and case are preserved. For example, ``"  Trail\tShoe  "`` becomes
    ``"Trail Shoe"``, and ``None`` becomes an empty string.
    """

    return " ".join((text or "").split())


def _normalize_query(text: str) -> str:
    """Return a comparison key from a query string for split membership checks.

    Apply Unicode NFKC normalization, case folding and whitespace collapsing.
    Queries such as ``" ＣＡＦÉ   MOLIDO "`` and ``"café molido"`` produce the
    same key. The processor stores the key separately from the display text.
    """

    return _clean_text(unicodedata.normalize("NFKC", text).casefold())


def _index_queries(
    source: Dataset,
    split: str,
    locales: Mapping,
    logger: Logger,
) -> dict[str, dict[QueryId, Query]]:
    """Index the judgment rows that belong to each query in a source split.

    Read locale, query ID and query text in batches. The index lets split
    assignment work with query IDs and row offsets before the processor reads
    the larger product text columns. A query can span multiple input batches.

    Parameters
    ----------
    source : Dataset
        One source split in Python format, with columns ``product_locale``,
        ``query_id``, ``query``, ``product_id`` and ``esci_label``.
    split : str
        Source split name used in progress messages and errors.
    locales : Mapping
        Mapping whose keys are the markets to index, such as ``"us"``.
    logger : Logger
        Reports indexing progress and the query and judgment count per market.

    Returns
    -------
    dict[str, dict[QueryId, Query]]
        One dictionary per configured locale, keyed by query ID. Each Query
        stores its comparison key and ordered row offsets. For example,
        ``index["us"][42].rows == [3, 7]`` identifies the two candidate
        judgments for US query 42.

    Raises
    ------
    ValueError
        If a required column is missing, an indexed query ID or text is
        missing, or rows for the same market and query ID contain conflicting
        query text after normalization.
    """

    required = {*QUERY_COLUMNS, "product_id", "esci_label"}
    missing = required.difference(source.column_names)
    if missing:
        raise ValueError(f"Source {split} is missing columns: {', '.join(sorted(missing))}")

    markets: dict[str, dict[QueryId, Query]] = {locale: {} for locale in locales}

    metadata = source.select_columns(list(QUERY_COLUMNS))
    progress = logger.progress(f"Indexing source {split}", len(source), "judgments")
    offset = 0

    for batch in metadata.iter(batch_size=8192):
        for index, (locale, query_id, text) in enumerate(
            zip(batch["product_locale"], batch["query_id"], batch["query"])
        ):
            if locale not in markets:
                continue

            queries = markets[locale]
            query = queries.get(query_id)

            if query is None:
                cleaned = _clean_text(text)
                if query_id is None or not cleaned:
                    raise ValueError(f"Missing query ID or text in {split} row {offset + index}.")
                query = queries[query_id] = Query(cleaned, _normalize_query(cleaned))
            elif text != query.text and _normalize_query(text or "") != query.normalized_text:
                raise ValueError(f"Conflicting text for {split} query {query_id!r} in {locale}.")

            # Appending as we scan preserves the original candidate order.
            query.rows.append(offset + index)

        offset += len(batch["query_id"])
        progress.update(offset)

    progress.finish()
    for locale, queries in markets.items():
        logger.info(
            "Source %s/%s: %s queries, %s judgments",
            locale,
            split,
            f"{len(queries):,}",
            f"{sum(len(query.rows) for query in queries.values()):,}",
        )

    return markets


def _training_count(rule: Mapping, available: int) -> int:
    """Convert one market's split rule to its training quota in query IDs.

    Parameters
    ----------
    rule : Mapping
        A market rule with exactly one of ``train_queries`` or ``train_percent``.
        The count must be an integer between zero and ``available``. The
        percentage must be a number between 0 and 100.
    available : int
        Number of eligible source-train query IDs after removing test overlap.

    Returns
    -------
    int
        The requested number of training query IDs. A percentage rounds down,
        so 70 percent of 11 eligible IDs gives 7.

    Raises
    ------
    ValueError
        If the rule is ambiguous, out of range or larger than the available pool.
    """

    if ("train_queries" in rule) == ("train_percent" in rule):
        raise ValueError("Set exactly one of train_queries and train_percent for each locale.")

    if "train_queries" in rule:
        count = rule["train_queries"]
        if not isinstance(count, int) or isinstance(count, bool) or not 0 <= count <= available:
            raise ValueError(f"Expected train_queries between 0 and {available}, got {count!r}.")

        return count

    percent = rule["train_percent"]
    if (
        not isinstance(percent, (int, float))
        or isinstance(percent, bool)
        or not 0 <= percent <= 100
    ):
        raise ValueError(f"Expected train_percent between 0 and 100, got {percent!r}.")

    return int(available * percent / 100)


def _choose_training_ids(groups: list[list[QueryId]], count: int) -> set[QueryId]:
    """Select the requested number of training IDs while keeping groups intact.

    Try adding whole groups in the order supplied. If that leaves an unfilled
    quota, track which totals can be formed from the groups, then walk those
    totals backward to recover a selection. For example, with group sizes
    3, 2 and 2 and a quota of 4, the first pass takes the group of 3. The
    second pass finds the two groups of 2.

    Parameters
    ----------
    groups : list[list[QueryId]]
        Disjoint groups of query IDs for one locale. Each group shares a
        normalized query string. The caller sets the group order using the seed.
    count : int
        Validated target number of IDs to select across all groups.

    Returns
    -------
    set[QueryId]
        The chosen query IDs. Every group stays entirely inside or outside
        the training set.

    Raises
    ------
    ValueError
        If no combination of whole groups can reach the exact quota.
    """

    remaining = count
    training_ids = set()

    for group in groups:
        if len(group) <= remaining:
            training_ids.update(group)
            remaining -= len(group)

    if remaining == 0:
        return training_ids

    # Bit n records whether groups can make a total of n IDs. Keep a snapshot
    # after each group and mask off totals above the quota.
    possible = [1]
    mask = (1 << (count + 1)) - 1

    for group in groups:
        totals = possible[-1]
        possible.append((totals | (totals << len(group))) & mask)
        if possible[-1] >> count:
            break
    else:
        raise ValueError(
            f"Cannot select exactly {count} training queries without splitting a group."
        )

    # A group was needed if the previous snapshot could not make this total.
    training_ids.clear()
    for index in range(len(possible) - 2, -1, -1):
        if not (possible[index] >> count) & 1:
            training_ids.update(groups[index])
            count -= len(groups[index])

    return training_ids


def _split_queries(
    train: dict[str, dict[QueryId, Query]],
    test: dict[str, dict[QueryId, Query]],
    config: Mapping,
    logger: Logger,
) -> Iterator[tuple[str, str, str, dict[QueryId, Query]]]:
    """Apply the market quotas to indexed queries and keep the official test set.

    First collect the normalized text from the configured markets' test
    queries. For each market, exclude source-train queries whose ID occurs
    in that market's test set or whose normalized text occurs in any configured
    test market. This also catches a US training query repeated in ES or JP test.

    Group the remaining IDs by normalized text within each market. Sort the
    groups by text before shuffling them with the seed and market name, so the
    original row order has no effect on membership. Select whole groups up to
    the exact training quota and send the remaining groups to the configured
    remainder split.

    Parameters
    ----------
    train : dict[str, dict[QueryId, Query]]
        Source-train query index from :func:`_index_queries`, keyed by locale
        and query ID.
    test : dict[str, dict[QueryId, Query]]
        Source-test index with the same keys and structure as ``train``.
    config : Mapping
        The ``splits`` settings, containing a ``seed`` and per-market rules in
        ``locales``. The optional ``remainder`` name defaults to ``validation``.
    logger : Logger
        Reports the split sizes and the count of excluded training queries.

    Yields
    ------
    tuple[str, str, str, dict[QueryId, Query]]
        Output split name, original source split name, locale and the queries
        assigned to the split. For example, ``("us_validation", "train", "us",
        queries)`` tells the writer to fetch candidates from source train.
        Each market's test entry contains all its original test queries.

    Raises
    ------
    ValueError
        If a market has an invalid remainder name, an invalid quota or no
        combination of whole groups that satisfies the exact quota.
    """

    # A query used to train the US model can leak into ES/JP evaluation too.
    # Check test text across all markets and test IDs within each market.
    test_texts = {query.normalized_text for market in test.values() for query in market.values()}

    for locale, rule in config["locales"].items():
        remainder = rule.get("remainder", "validation")
        if (
            not isinstance(remainder, str)
            or not remainder.isidentifier()
            or remainder in {"train", "test"}
        ):
            raise ValueError(f"{locale}: invalid remainder split name {remainder!r}.")

        eligible = {
            query_id: query
            for query_id, query in train[locale].items()
            if query_id not in test[locale] and query.normalized_text not in test_texts
        }

        groups_by_text = defaultdict(list)
        for query_id, query in eligible.items():
            groups_by_text[query.normalized_text].append(query_id)

        # Sort before seeding the shuffle so row order cannot change membership.
        groups = [groups_by_text[text] for text in sorted(groups_by_text)]
        random.Random(f"{config['seed']}:{locale}").shuffle(groups)

        try:
            training_ids = _choose_training_ids(groups, _training_count(rule, len(eligible)))
        except ValueError as error:
            raise ValueError(f"{locale}: {error}") from error

        training = {key: query for key, query in eligible.items() if key in training_ids}
        validation = {key: query for key, query in eligible.items() if key not in training_ids}

        logger.info(
            "Split %s: train=%s %s=%s test=%s excluded from source train=%s",
            locale,
            f"{len(training):,}",
            remainder,
            f"{len(validation):,}",
            f"{len(test[locale]):,}",
            f"{len(train[locale]) - len(eligible):,}",
        )

        yield f"{locale}_train", "train", locale, training
        yield f"{locale}_{remainder}", "train", locale, validation
        yield f"{locale}_test", "test", locale, test[locale]


def _slate_rows(
    source: Dataset,
    queries: dict[QueryId, Query],
    locale: str,
    split_name: str,
    labels: Mapping,
    logger: Logger,
) -> Iterator[dict]:
    """Build slate rows for one assigned split by fetching its judgments in batches.

    Use the row offsets from the query index to fetch the relevant products.
    Preserve candidate order within each slate. Assemble product text from
    the available attributes, putting each field on its own line. If those
    fields are empty, use the source's ``product_text`` when available. If
    there is no text, the candidate still appears with an empty string.

    Decode Hugging Face ClassLabel values when present, map full ESCI labels
    to short codes and look up the gain. For example, with the default
    mappings, a product titled ``"  Trail Shoe "`` and labeled ``"Exact"``
    gets ``product_text="Title: Trail Shoe"``, ``esci_label="E"`` and
    ``gain=1.0``.

    Parameters
    ----------
    source : Dataset
        The original ``train`` or ``test`` dataset in Python format. Its row
        positions must match the offsets stored in ``queries``.
    queries : dict[QueryId, Query]
        The query IDs, display text and offsets assigned to this output split.
    locale : str
        Market code written to every output row.
    split_name : str
        Output split name used in progress messages and errors.
    labels : Mapping
        The ``labels`` settings, with a ``codes`` mapping from full names to
        short codes and a ``gains`` mapping from short codes to numeric gains.
        Source labels that already match a gain key can pass through directly.
    logger : Logger
        Reports progress as slate rows are generated.

    Yields
    ------
    dict
        One row per query with ``locale``, ``query_id``, ``query`` and
        ``products``. The product list holds ``product_id``, ``product_text``,
        ``esci_label`` and ``gain`` for each candidate.

    Raises
    ------
    ValueError
        If a source label cannot be resolved to a configured gain.
    """

    metadata_fields = {
        name: label
        for name, label in PRODUCT_FIELDS.items()
        if name in source.column_names
    }
    columns = ["product_id", "esci_label", *metadata_fields]
    if "product_text" in source.column_names:
        columns.append("product_text")

    products = source.select_columns(columns)
    label_feature = products.features["esci_label"]
    codes, gains = labels["codes"], labels["gains"]

    items = list(queries.items())
    batch_size = 256
    progress = logger.progress(f"Building {split_name}", len(items), "queries")

    for start in range(0, len(items), batch_size):
        query_batch = items[start:start + batch_size]
        rows = products[[row for _, query in query_batch for row in query.rows]]

        # The batch contains the products for each query in sequence, so a
        # single offset advances through the collected rows across slates.
        row = 0

        for query_id, query in query_batch:
            candidates = []

            for _ in query.rows:
                product_id = rows["product_id"][row]
                label = rows["esci_label"][row]

                if label is not None and isinstance(label_feature, ClassLabel):
                    label = label_feature.int2str(label)

                code = codes.get(label, label)
                if code not in gains:
                    raise ValueError(
                        f"Unknown ESCI label {label!r} in {split_name}, "
                        f"query {query_id!r}, product {product_id!r}."
                    )

                parts = []
                for column, field_name in metadata_fields.items():
                    value = _clean_text(rows[column][row])
                    if value:
                        parts.append(f"{field_name}: {value}")

                product_text = "\n".join(parts)
                if not product_text and "product_text" in rows:
                    product_text = _clean_text(rows["product_text"][row])

                candidates.append(
                    {
                        "product_id": product_id,
                        "product_text": product_text,
                        "esci_label": code,
                        "gain": float(gains[code]),
                    }
                )
                row += 1

            yield {
                "locale": locale,
                "query_id": query_id,
                "query": query.text,
                "products": candidates,
            }

        progress.update(start + len(query_batch))

    progress.finish()


def download_and_process_dataset(config: Mapping | str | Path | None = None) -> DatasetDict:
    """Build and save the query slates used for training, validation and testing.

    This is the entry point for notebooks and scripts. A run proceeds as follows.

    1. Resolve the settings and check that the output path is available.
       Open a saved DatasetDict from ``paths.raw_dir``, or use the configured
       Hugging Face dataset and its cache if that path is absent.
    2. Index the source train and test queries by market and ID. Each index
       entry records the row positions of its candidate products.
       :func:`_index_queries` builds these indexes from the query columns alone.
    3. Assign source-train queries to training or validation using
       :func:`_split_queries`. Exclude overlapping test queries before applying
       the quotas. The defaults allocate 70 percent of eligible US query IDs
       to training and 500 query IDs each for ES and JP training. Every
       configured market keeps its original test judgments.
    4. Fetch each split's products in batches and build one row per query.
       :func:`_slate_rows` cleans product text and adds ESCI codes and gains.
    5. Save the splits as Arrow-backed datasets in a temporary directory next
       to the destination. Move the completed DatasetDict into place, then
       reopen the saved copy for the caller.

    Parameters
    ----------
    config : Mapping, str, pathlib.Path or None, optional
        A complete settings mapping, the path to a JSON file, or ``None`` for
        the repository config. The settings supply paths, market split rules
        and label mappings. The input and logging sections have defaults.
        Relative dataset paths are interpreted from the current working directory.

    Returns
    -------
    DatasetDict
        One dataset per output split, with keys such as ``"us_train"``,
        ``"es_validation"`` and ``"jp_test"``. Each row has a locale,
        query ID, display query text and an ordered ``products`` list.
        For example, ``result["us_train"][0]["products"]`` gives the first US
        training query's candidates with their product text, labels and gains.

    Raises
    ------
    FileExistsError
        If ``paths.output_dir`` already exists or points to a symbolic link.
    ValueError
        If the paths, locales, source data or split rules are invalid.
        Errors reading or writing the dataset propagate to the caller.
    """

    if config is None:
        config = load_config()
    elif isinstance(config, (str, Path)):
        config = load_config(config)

    raw_dir = Path(config["paths"]["raw_dir"]).expanduser()
    output_dir = Path(config["paths"]["output_dir"]).expanduser()

    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Choose an unused paths.output_dir: {output_dir}")

    if raw_dir.resolve() == output_dir.resolve():
        raise ValueError("paths.raw_dir and paths.output_dir must differ.")

    locales = config["splits"]["locales"]
    if not locales or any(not locale.isidentifier() for locale in locales):
        raise ValueError("splits.locales must contain locale names such as us, es and jp.")

    logger = Logger("data_processor", config.get("logging"))

    dataset_id = config.get("input", {}).get("dataset_id", "tasksource/esci")
    source = _load_source(raw_dir, dataset_id, logger)

    # Restore Python formatting so column reads yield a dictionary of lists.
    train_source = source["train"].with_format(None)
    test_source = source["test"].with_format(None)

    train = _index_queries(train_source, "train", locales, logger)
    test = _index_queries(test_source, "test", locales, logger)
    splits = list(_split_queries(train, test, config["splits"], logger))

    # Stage the build beside the destination so the final rename stays on
    # the same filesystem and only a completed output reaches output_dir.
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=".esci-", dir=output_dir.parent) as work_dir:
        work_dir = Path(work_dir)
        processed = DatasetDict()

        for name, split, locale, queries in splits:
            source_split = train_source if split == "train" else test_source

            features = Features(
                {
                    "locale": Value("string"),
                    "query_id": source_split.features["query_id"],
                    "query": Value("string"),
                    "products": List(
                        {
                            "product_id": source_split.features["product_id"],
                            "product_text": Value("string"),
                            "esci_label": Value("string"),
                            "gain": Value("float64"),
                        }
                    ),
                }
            )

            if queries:
                # The cache is private to this run. An explicit fingerprint
                # avoids hashing the source dataset just to start the generator.
                processed[name] = Dataset.from_generator(
                    _slate_rows,
                    features=features,
                    cache_dir=str(work_dir / "cache"),
                    split=name,
                    fingerprint=uuid4().hex,
                    gen_kwargs={
                        "source": source_split,
                        "queries": queries,
                        "locale": locale,
                        "split_name": name,
                        "labels": config["labels"],
                        "logger": logger,
                    },
                )
            else:
                processed[name] = Dataset.from_dict(
                    {column: [] for column in features},
                    features=features,
                    split=name,
                )

        staged_output = work_dir / "output"
        logger.info("Saving processed dataset to %s", output_dir)

        # Some Datasets versions default to zero shards for an empty split.
        # Write an empty Arrow shard so its schema can still be reloaded.
        empty_split_shards = {name: 1 for name, dataset in processed.items() if not len(dataset)}
        processed.save_to_disk(staged_output, num_shards=empty_split_shards)

        # Release references to the temporary Arrow files before cleanup.
        del processed
        staged_output.rename(output_dir)

    logger.info("Saved processed dataset to %s", output_dir)

    return load_from_disk(output_dir)
