"""Exercise the ESCI processor and logger with small local fixtures.

The fixtures cover split membership and saved dataset structure. A mocked Hub
load exercises the fallback path using the same judgment format as a local copy.
"""

import io
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from datasets import Dataset, DatasetDict, load_from_disk

from src.data.data_processor import download_and_process_dataset, load_config
from src.logger import Logger


def judgment(locale, query_id, query, product_id, label="Exact", title=None):
    """Return one source-style ESCI judgment for use in ``Dataset.from_list``.

    Supply the market code, query ID and text, and product ID. The label may
    be a full ESCI name or a short code. An omitted title and the default
    missing brand let the fixture exercise optional product metadata.
    """

    return {
        "product_locale": locale,
        "query_id": query_id,
        "query": query,
        "product_id": product_id,
        "esci_label": label,
        "product_title": title,
        "product_brand": None,
    }


class DataProcessorTest(unittest.TestCase):
    """Check that query slates are divided and serialized as configured."""

    def test_colab_import_with_src_as_working_directory(self):
        """Check that the older Colab import can still read the default config.

        A fresh Python process with ``src`` as its working directory reproduces
        the notebook's top-level ``data`` import and its config lookup.
        """

        source_dir = Path(__file__).resolve().parents[1] / "src"
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "from data.data_processor import load_config; "
                "print(load_config()['input']['dataset_id'])",
            ],
            cwd=source_dir,
            capture_output=True,
            text=True,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), load_config()["input"]["dataset_id"])

    def test_default_market_quotas_and_official_test(self):
        """Verify default quotas, test exclusions and stable split membership.

        The US fixture includes two IDs with equivalent query text, one ID
        repeated in US test and one query repeated in ES test with different
        casing and width. The test checks that repeated training text stays
        together and both test overlaps are excluded. It also checks labeled
        product output, persistence and a second run with reordered source rows.
        """

        train = [
            judgment("us", i, f"US query {i}", f"US-{i}")
            for i in range(2, 10)
        ]
        train.extend(
            [
                judgment("us", 0, "Coffee machine", "coffee-0", title="  Whole  bean "),
                judgment("us", 1, "ＣＯＦＦＥＥ machine", "coffee-1"),
                judgment("us", 99, "Different wording, same test ID", "leak-id"),
                judgment("us", 100, " ＣＡＦÉ   MOLIDO ", "leak-text"),
                judgment("us", 0, "Coffee machine", "coffee-2", label="Complement"),
            ]
        )

        for locale in ("es", "jp"):
            train.extend(
                judgment(locale, i, f"{locale} query {i}", f"{locale}-{i}")
                for i in range(502)
            )

        test = [
            judgment("us", 99, "US test", "test-a", label="Substitute"),
            judgment("es", 900, "café molido", "test-b", label="I"),
            judgment("us", 99, "US test", "test-c"),
            judgment("jp", 900, "日本語の検索", "test-d"),
        ]
        source = DatasetDict(
            train=Dataset.from_list(train),
            test=Dataset.from_list(test),
        )

        with TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            config = load_config()
            config["logging"]["active"] = False
            config["paths"] = {"raw_dir": root / "raw", "output_dir": root / "processed"}
            source.save_to_disk(config["paths"]["raw_dir"])

            result = download_and_process_dataset(config)

            expected_counts = {"us": (7, 3), "es": (500, 2), "jp": (500, 2)}
            for locale, (train_count, validation_count) in expected_counts.items():
                with self.subTest(locale=locale):
                    self.assertEqual(len(result[f"{locale}_train"]), train_count)
                    self.assertEqual(len(result[f"{locale}_validation"]), validation_count)
                    self.assertEqual(len(result[f"{locale}_test"]), 1)

            us_train = set(result["us_train"]["query_id"])
            us_validation = set(result["us_validation"]["query_id"])

            self.assertFalse(us_train & us_validation)
            self.assertEqual(us_train | us_validation, set(range(10)))
            self.assertEqual(0 in us_train, 1 in us_train)

            slates = result["us_train"] if 0 in us_train else result["us_validation"]
            coffee = next(slate for slate in slates if slate["query_id"] == 0)

            self.assertEqual(
                coffee["products"],
                [
                    {
                        "product_id": "coffee-0",
                        "product_text": "Title: Whole bean",
                        "esci_label": "E",
                        "gain": 1.0,
                    },
                    {
                        "product_id": "coffee-2",
                        "product_text": "",
                        "esci_label": "C",
                        "gain": 0.01,
                    },
                ],
            )

            us_test = result["us_test"][0]["products"]
            self.assertEqual([entry["product_id"] for entry in us_test], ["test-a", "test-c"])
            self.assertEqual([entry["gain"] for entry in us_test], [0.1, 1.0])
            self.assertEqual(result["es_test"][0]["products"][0]["gain"], 0.0)

            saved = load_from_disk(config["paths"]["output_dir"])
            self.assertEqual(saved["us_test"][:], result["us_test"][:])

            with self.assertRaises(FileExistsError):
                download_and_process_dataset(config)

            # A reordered source still selects the same train IDs. Use that
            # run to check that a missing local source triggers a Hub lookup.
            config["paths"] = {"raw_dir": root / "missing", "output_dir": root / "other"}
            reordered = DatasetDict(train=Dataset.from_list(train[::-1]), test=source["test"])

            with patch("src.data.data_processor.load_dataset", return_value=reordered) as load:
                retry = download_and_process_dataset(config)
                load.assert_called_once_with("tasksource/esci")

            for locale in expected_counts:
                split = f"{locale}_train"
                self.assertEqual(set(result[split]["query_id"]), set(retry[split]["query_id"]))

    def test_empty_eligible_split_retains_schema(self):
        """Check that empty splits can be saved and reloaded with slate columns.

        Use the same query in source train and test, leaving zero eligible
        queries after the overlap check. Both derived splits should be empty
        and retain the same feature schema as the official test split.
        """

        source = Dataset.from_list([judgment("us", 0, "test query", "product")])

        with TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            config = load_config()
            config["logging"]["active"] = False
            config["splits"]["locales"] = {"us": {"train_percent": 70}}
            config["paths"] = {"raw_dir": root / "raw", "output_dir": root / "processed"}
            DatasetDict(train=source, test=source).save_to_disk(config["paths"]["raw_dir"])

            result = download_and_process_dataset(config)

            self.assertEqual(len(result["us_train"]), 0)
            self.assertEqual(len(result["us_validation"]), 0)
            self.assertEqual(result["us_train"].features, result["us_test"].features)


class LoggerTest(unittest.TestCase):
    """Check that the project settings control logger output."""

    def test_level_and_active_switch(self):
        """Verify severity filtering and the effect of disabling the logger."""

        messages = io.StringIO()
        logger = Logger("test", {"level": "warning"})
        logger.handlers[0].setStream(messages)

        logger.info("Hidden by level")
        logger.warning("Visible")

        quiet = Logger("test", {"active": False})
        quiet.handlers[0].setStream(messages)

        quiet.error("Hidden by active switch")

        self.assertIn("WARNING test | Visible", messages.getvalue())
        self.assertNotIn("Hidden", messages.getvalue())
