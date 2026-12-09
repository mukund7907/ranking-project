"""Check the pointwise chat format with a small offline Hugging Face tokenizer."""

import io
import json
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory

from datasets import Dataset, DatasetDict
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from src.data.chat_and_tokenize import convert_to_chat_template


def make_tokenizer() -> PreTrainedTokenizerFast:
    """Return a tiny tokenizer with one token per ESCI code and a chat template."""

    vocabulary = {
        word: index
        for index, word in enumerate((
            "[UNK]", "E", "S", "C", "I", "Title", ":", "shoe", "tail", "assistant",
        ))
    }
    backend = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()

    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        name_or_path="example/tiny-chat",
        unk_token="[UNK]",
        chat_template=(
            "{% for message in messages %}"
            "[{{ message.role }}]\n{{ message.content }}\n"
            "{% endfor %}"
            "{% if add_generation_prompt %}[assistant]\n{% endif %}"
        ),
    )


class ChatAndTokenizeTest(unittest.TestCase):
    """Verify pair expansion, the causal loss mask and the inference boundary."""

    def test_tokenized_splits_keep_matching_prompt_prefixes(self):
        """Check label placement, truncation, persistence and the run log."""

        slate = {
            "locale": "us",
            "query_id": 10,
            "query": "shoe",
            "products": [
                {
                    "product_id": "A",
                    "product_text": "Title: shoe\n" + "tail " * 200,
                    "esci_label": "E",
                    "gain": 1.0,
                },
                {
                    "product_id": "B",
                    "product_text": "Title: shoe",
                    "esci_label": "S",
                    "gain": 0.1,
                },
            ],
        }
        queries = Dataset.from_list([slate])
        source = DatasetDict(
            us_train=queries,
            us_validation=queries,
            us_test=queries,
            jp_test=queries.select([]),
            es_test=Dataset.from_list([{**slate, "products": []}], features=queries.features),
        )

        with TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "slates"
            source.save_to_disk(path, num_shards={"jp_test": 1})
            tokenizer = make_tokenizer()

            messages = io.StringIO()
            with redirect_stderr(messages):
                result, previews = convert_to_chat_template(
                    path,
                    tokenizer,
                    max_length=125,
                    supervised_splits={"us_train"},
                    logging_config={"active": True, "level": "INFO"},
                )

            out = path.resolve().with_name("slates_tokenized_example--tiny-chat")
            settings = json.loads((out / "tokenization.json").read_text(encoding="utf-8"))
            class_token_ids = settings["class_token_ids"]

            log = messages.getvalue()
            self.assertIn("Verified ESCI answer token IDs", log)
            self.assertIn("Tokenizing us_train in supervised mode (slates=1)", log)
            self.assertRegex(log, r"Finished us_test in .* \(pairs=2\)")
            self.assertIn(f"Saved tokenized dataset to {out}", log)

            self.assertEqual(list(class_token_ids), ["E", "S", "C", "I"])
            self.assertEqual(list(result["us_train"]["product_id"]), ["A", "B"])
            self.assertEqual(list(result["us_train"]["candidate_index"]), [0, 1])
            self.assertEqual(len(result["jp_test"]), 0)
            self.assertEqual(len(result["es_test"]), 0)

            for train, validation, test in zip(
                result["us_train"], result["us_validation"], result["us_test"]
            ):
                label = class_token_ids[train["esci_label"]]
                prompt_length = train["prompt_length"]

                self.assertEqual(train["labels"], [-100] * prompt_length + [label])
                self.assertEqual(train["input_ids"], [*test["input_ids"], label])
                self.assertEqual(train["attention_mask"], [1] * len(train["input_ids"]))
                self.assertLessEqual(len(train["input_ids"]), 125)
                self.assertEqual(validation["input_ids"], test["input_ids"])
                self.assertNotIn("labels", validation)
                self.assertNotIn("labels", test)

            self.assertEqual(len(previews), 2)
            self.assertIn("Query: shoe", previews[0]["prompt"])
            self.assertIn("Title: shoe", previews[0]["prompt"])
            self.assertLess(previews[0]["prompt"].count("tail"), 200)
            self.assertTrue(previews[0]["chat"].endswith("[assistant]\nE"))
            self.assertTrue(previews[1]["chat"].endswith("[assistant]\n"))
