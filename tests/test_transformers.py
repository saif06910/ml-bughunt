import copy

import numpy as np
import pytest
import torch
from hypothesis import given, settings, strategies as st
import transformers
from transformers import BertConfig, BertModel, BertTokenizer
from transformers import GPT2Config, GPT2LMHeadModel

from bughunt.oracle import check, measure

DOC = "https://huggingface.co/docs/transformers/en/"
TOKEN_DOC = DOC + "fast_tokenizers"
SAFE_SKIPS = {"test_fast_slow_tokenizers": "Transformers exposes a single BERT tokenizer implementation."}
TOKEN_IDS = st.lists(st.integers(5, 45), min_size=2, max_size=10)
torch.set_num_threads(1)


def output(model, values, **kwargs):
    with torch.inference_mode():
        result = model(torch.tensor(values, dtype=torch.long), **kwargs)
    return (result.logits if hasattr(result, "logits") else result.last_hidden_state).numpy()


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(529)
        bert = BertModel(BertConfig(
            vocab_size=48, hidden_size=16, intermediate_size=24, num_attention_heads=2,
            num_hidden_layers=1, max_position_embeddings=24, pad_token_id=0,
            attn_implementation="eager",
        )).eval()
        gpt2 = GPT2LMHeadModel(GPT2Config(
            vocab_size=48, n_positions=24, n_embd=16, n_head=2, n_layer=1,
            pad_token_id=0, attn_implementation="eager",
        )).eval()
    result = {}
    sample = [np.random.default_rng(593).integers(5, 46, 14).tolist()]
    for key, model in {"bert": bert, "gpt2": gpt2}.items():
        path = tmp_path_factory.mktemp(key)
        model.save_pretrained(path)
        restored = type(model).from_pretrained(
            path, attn_implementation="eager", local_files_only=True
        ).eval()
        high_precision = copy.deepcopy(model).double()
        noise = measure(output(high_precision, sample), output(model, sample), maximum=1.6e-5)
        result[key] = model, restored, noise
    return result


@settings(max_examples=16, deadline=None)
@given(ids=TOKEN_IDS, padding=st.integers(1, 5))
def test_single_padded_batch(models, ids, padding):
    model, _, noise = models["bert"]
    length = len(ids)
    second = [5 + (3 * i) % 40 for i in range(length + padding)]
    batch = [ids + [0] * padding, second]
    mask = [[1] * length + [0] * padding, [1] * len(second)]
    expected = output(model, [ids], attention_mask=torch.ones((1, length), dtype=torch.long))[0]
    actual = output(model, batch, attention_mask=torch.tensor(mask))[0, :length]
    check("BERT single/padded batch", expected, actual,
          case={"batch": batch, "attention_mask": mask}, noise=noise,
          source=DOC + "model_doc/bert#transformers.BertModel.forward")


@settings(max_examples=16, deadline=None)
@given(ids=TOKEN_IDS, fraction=st.floats(0, 1, width=32))
def test_cache(models, ids, fraction):
    model, _, noise = models["gpt2"]
    split = 1 + int(fraction * (len(ids) - 2))
    expected = output(model, [ids], use_cache=False)[0, split:]
    with torch.inference_mode():
        prefix = model(torch.tensor([ids[:split]]), use_cache=True)
        cache_name = "cache" if "cache" in prefix else "past_key_values"
        suffix = model(
            torch.tensor([ids[split:]]), **{cache_name: prefix[cache_name]},
            attention_mask=torch.ones((1, len(ids)), dtype=torch.long), use_cache=True,
        )
    check("GPT-2 cache off/on", expected, suffix.logits.numpy()[0],
          case={"input_ids": ids, "split": split}, noise=noise, source=DOC + "cache_explanation")


@pytest.mark.parametrize("kind", ["bert", "gpt2"])
@settings(max_examples=12, deadline=None)
@given(ids=TOKEN_IDS)
def test_save_load(models, kind, ids):
    model, restored, _ = models[kind]
    check(f"{kind} before/after load", output(model, [ids]), output(restored, [ids]),
          case={"model": kind, "input_ids": ids}, source=DOC + "main_classes/model#transformers.PreTrainedModel.save_pretrained")


@pytest.fixture(scope="module")
def bert_tokenizers(tmp_path_factory):
    fast_cls = getattr(transformers, "BertTokenizerFast", None)
    if fast_cls is BertTokenizer or not getattr(fast_cls, "slow_tokenizer_class", None):
        pytest.skip(SAFE_SKIPS["test_fast_slow_tokenizers"])
    root = tmp_path_factory.mktemp("tokenizer")
    vocab = root / "vocab.txt"
    vocab.write_text(
        "\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world",
                   ".", "!", "un", "##known", "cafe", "naive", "1", "a"]) + "\n",
        encoding="utf-8",
    )
    return BertTokenizer(vocab_file=str(vocab)), fast_cls(vocab_file=str(vocab))


pieces = st.sampled_from(["Hello", "world", ".", "!", "unknown", "Café", "NAÏVE", "1", "\t", "a"])


@settings(max_examples=18, deadline=None)
@given(words=st.lists(pieces, max_size=8))
def test_fast_slow_tokenizers(bert_tokenizers, words):
    slow, fast = bert_tokenizers
    text = " ".join(words)
    reference = slow(text, add_special_tokens=True)["input_ids"]
    actual = fast(text, add_special_tokens=True)["input_ids"]
    check("BERT slow/fast tokenizer", reference, actual, case={"text": text}, source=TOKEN_DOC)
