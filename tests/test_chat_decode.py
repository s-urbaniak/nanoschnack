import types
import unittest

import torch

from model import setup_paths

setup_paths()

import model.chat as chat_module
from model.chat import (
    _build_byte_decoder,
    _build_prompt,
    _cache_status_label,
    _checkpoint_status_label,
    _handle_lens_command,
    DEFAULT_SAMPLE_PROMPT,
    _handle_repl_command,
    _prompt_input_ids,
    _sample_replies,
    generate_reply_stream,
    inspect_logit_lens,
    logit_lens,
)
from model.gpt_kv_cached import GPTKVCached


class ChatDecodeTests(unittest.TestCase):
    """Exercise chat decoding fallbacks for invalid UTF-8 bytes.
    Simulates byte-level tokens that are not valid UTF-8.
    Ensures decoding falls back to tokenizer text without crashing.
    Uses a minimal dummy model and tokenizer for speed.
    """
    def test_generate_reply_stream_falls_back_on_decode_error(self):
        byte_decoder = _build_byte_decoder()
        token_char = next(key for key, value in byte_decoder.items() if value == 0x80)

        class _Tokenizer:
            def __init__(self, token):
                self._token = token
                self._vocab = {token: 0}

            def get_vocab(self):
                return self._vocab

            def encode(self, text):
                return types.SimpleNamespace(ids=[0])

            def decode(self, ids):
                return "fallback"

            def token_to_id(self, token):
                return self._vocab.get(token)

        class _Model(torch.nn.Module):
            def forward(self, input_ids):
                logits = torch.full((1, 1, 1), -1.0, device=input_ids.device)
                logits[..., 0] = 1.0
                return logits

        tokenizer = _Tokenizer(token_char)
        model = _Model()

        reply = "".join(
            generate_reply_stream(
                model,
                tokenizer,
                prompt="hi",
                context_len=8,
                max_new_tokens=1,
                temperature=0.0,
                top_k=0,
                device=torch.device("cpu"),
            )
        )

        self.assertEqual(reply, "fallback")

    def test_generate_reply_stream_uses_cached_decode_when_enabled(self):
        class _Tokenizer:
            def get_vocab(self):
                return {"a": 0, "<|EOS|>": 1}

            def encode(self, text):
                return types.SimpleNamespace(ids=[0])

            def decode(self, ids):
                return "a"

            def token_to_id(self, token):
                return {"<|EOS|>": 1}.get(token)

        class _CachedModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = []

            def forward(self, input_ids):
                raise AssertionError("full forward should not be used when cache is enabled")

            def forward_cached(self, input_ids, cache=None):
                self.calls.append((input_ids.clone(), cache))
                logits = torch.full((1, input_ids.shape[1], 2), -1.0, device=input_ids.device)
                logits[..., 0] = 1.0
                return logits, object()

        model = _CachedModel()
        tokenizer = _Tokenizer()

        reply = "".join(
            generate_reply_stream(
                model,
                tokenizer,
                prompt="hi",
                context_len=8,
                max_new_tokens=1,
                temperature=0.0,
                top_k=0,
                device=torch.device("cpu"),
                use_cache=True,
            )
        )

        self.assertEqual(reply, "a")
        self.assertEqual(len(model.calls), 2)
        self.assertEqual(model.calls[0][0].shape, (1, 1))
        self.assertEqual(model.calls[1][0].shape, (1, 1))

    def test_generate_reply_stream_rebuilds_cache_after_context_window_slides(self):
        class _Tokenizer:
            def get_vocab(self):
                return {"a": 0, "<|EOS|>": 1}

            def encode(self, text):
                return types.SimpleNamespace(ids=[0])

            def decode(self, ids):
                return "a"

            def token_to_id(self, token):
                return {"<|EOS|>": 1}.get(token)

        class _CachedModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = []

            @staticmethod
            def cache_seq_len(layer_cache):
                return layer_cache["seq_len"]

            def forward(self, input_ids):
                raise AssertionError("full forward should not be used when cache is enabled")

            def forward_cached(self, input_ids, cache=None):
                self.calls.append((input_ids.clone(), cache))
                logits = torch.full((1, input_ids.shape[1], 2), -1.0, device=input_ids.device)
                logits[..., 0] = 1.0
                next_cache = [{"seq_len": input_ids.shape[1] if cache is None else cache[0]["seq_len"] + input_ids.shape[1]}]
                return logits, next_cache

        model = _CachedModel()
        tokenizer = _Tokenizer()

        reply = "".join(
            generate_reply_stream(
                model,
                tokenizer,
                prompt="hi",
                context_len=2,
                max_new_tokens=3,
                temperature=0.0,
                top_k=0,
                device=torch.device("cpu"),
                stop_id=None,
                use_cache=True,
            )
        )

        self.assertEqual(reply, "aaa")
        self.assertEqual([call[0].shape for call in model.calls], [(1, 1), (1, 1), (1, 2), (1, 2)])
        self.assertIsNone(model.calls[2][1])
        self.assertIsNone(model.calls[3][1])

    def test_handle_repl_command_toggles_cache(self):
        class _CachedModel:
            def forward_cached(self):
                return None

        handled, message, temperature, top_k, show_tokens, use_cache = _handle_repl_command(
            "/cache on",
            temperature=0.8,
            top_k=50,
            show_tokens=False,
            use_cache=False,
            model=_CachedModel(),
        )

        self.assertTrue(handled)
        self.assertEqual(message, "KV cache enabled.")
        self.assertEqual(temperature, 0.8)
        self.assertEqual(top_k, 50)
        self.assertFalse(show_tokens)
        self.assertTrue(use_cache)

    def test_handle_repl_command_toggles_cache_without_arg(self):
        class _CachedModel:
            def forward_cached(self):
                return None

        handled, message, temperature, top_k, show_tokens, use_cache = _handle_repl_command(
            "/cache",
            temperature=0.8,
            top_k=50,
            show_tokens=False,
            use_cache=True,
            model=_CachedModel(),
        )

        self.assertTrue(handled)
        self.assertEqual(message, "KV cache disabled.")
        self.assertEqual(temperature, 0.8)
        self.assertEqual(top_k, 50)
        self.assertFalse(show_tokens)
        self.assertFalse(use_cache)

    def test_handle_repl_command_rejects_unknown_slash_command(self):
        handled, message, temperature, top_k, show_tokens, use_cache = _handle_repl_command(
            "/unknowncommand",
            temperature=0.8,
            top_k=50,
            show_tokens=False,
            use_cache=True,
            model=object(),
        )

        self.assertTrue(handled)
        self.assertEqual(message, "Unknown command: /unknowncommand")
        self.assertEqual(temperature, 0.8)
        self.assertEqual(top_k, 50)
        self.assertFalse(show_tokens)
        self.assertTrue(use_cache)

    def test_help_lists_lens_command(self):
        handled, message, *_ = _handle_repl_command(
            "/help",
            temperature=0.8,
            top_k=50,
            show_tokens=False,
            use_cache=True,
            model=object(),
        )

        self.assertTrue(handled)
        self.assertIn("/lens <text>", message)

    def test_cache_status_label(self):
        self.assertEqual(_cache_status_label(True), "enabled")
        self.assertEqual(_cache_status_label(False), "disabled")

    def test_checkpoint_status_label(self):
        self.assertEqual(_checkpoint_status_label(None), "none (random init)")
        self.assertEqual(_checkpoint_status_label("models/example.pt"), "models/example.pt")

    def test_default_sample_prompt(self):
        self.assertEqual(DEFAULT_SAMPLE_PROMPT, "Der Sinn des Lebens ist was?")

    def test_build_prompt_uses_completion_format_when_not_post_training(self):
        old_post_training = chat_module.config.POST_TRAINING
        chat_module.config.POST_TRAINING = False
        try:
            self.assertEqual(_build_prompt("Hallo"), "<|EOS|>Hallo")
        finally:
            chat_module.config.POST_TRAINING = old_post_training

    def test_sample_replies_runs_multiple_fresh_generations(self):
        class _Tokenizer:
            def get_vocab(self):
                return {"a": 0, "<|EOS|>": 1}

            def encode(self, text):
                return types.SimpleNamespace(ids=[0])

            def decode(self, ids):
                return "a"

            def token_to_id(self, token):
                return {"<|EOS|>": 1}.get(token)

        class _CachedModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def forward_cached(self, input_ids, cache=None):
                self.calls += 1
                logits = torch.full((1, input_ids.shape[1], 2), -1.0, device=input_ids.device)
                logits[..., 0] = 1.0
                return logits, object()

        tokenizer = _Tokenizer()
        model = _CachedModel()

        replies = _sample_replies(
            model,
            tokenizer,
            prompt="hi",
            context_len=8,
            num_samples=3,
            max_new_tokens=1,
            temperature=0.0,
            top_k=0,
            device=torch.device("cpu"),
            stop_id=None,
            use_cache=True,
        )

        self.assertEqual(replies, ["a", "a", "a"])
        self.assertEqual(model.calls, 6)


class LogitLensTests(unittest.TestCase):
    """Check that chat logit-lens inspection follows the normal model path.

    Uses a small real transformer so residual states, tied output weights, and
    full-vocabulary probabilities are exercised without loading a checkpoint.
    Keeps tokenizer behavior intentionally simple and deterministic.
    """
    class _Tokenizer:
        def __init__(self, vocab_size=8):
            self.vocab_size = vocab_size
            self.encoded_texts = []

        def encode(self, text):
            self.encoded_texts.append(text)
            return types.SimpleNamespace(ids=[index % self.vocab_size for index in range(len(text))])

        def decode(self, ids, skip_special_tokens=False):
            return f"token-{ids[0]}"

    @staticmethod
    def _model():
        torch.manual_seed(7)
        return GPTKVCached(
            vocab_size=8,
            embed_size=8,
            num_layers=2,
            num_heads=2,
            hidden_size=16,
            context_len=8,
            dropout=0.0,
        ).eval()

    def test_lens_separates_input_identity_and_reads_every_stage(self):
        model = self._model()
        input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)

        lens = logit_lens(model, input_ids)

        self.assertEqual(lens["input_id"], 3)
        self.assertEqual(
            [row["stage"] for row in lens["rows"]],
            ["embedding lens", "block 01", "block 02/final"],
        )
        for row in lens["rows"]:
            self.assertEqual(len(row["token_ids"]), 5)
            self.assertEqual(len(row["probabilities"]), 5)
            self.assertEqual(row["probabilities"], sorted(row["probabilities"], reverse=True))

    def test_final_lens_logits_match_normal_forward_and_use_full_softmax(self):
        model = self._model()
        input_ids = torch.tensor([[0, 4, 2]], dtype=torch.long)

        lens = logit_lens(model, input_ids)
        expected_logits = model(input_ids)[0, -1]
        expected_probabilities = torch.softmax(expected_logits, dim=-1)
        expected_probs, expected_ids = torch.topk(expected_probabilities, 5)

        torch.testing.assert_close(lens["rows"][-1]["logits"], expected_logits)
        self.assertEqual(lens["rows"][-1]["token_ids"], expected_ids.tolist())
        self.assertEqual(lens["rows"][-1]["probabilities"], expected_probs.tolist())
        self.assertLess(sum(lens["rows"][-1]["probabilities"]), 1.0)

    def test_inspection_uses_chat_prompt_history_and_generation_truncation(self):
        model = self._model()
        tokenizer = self._Tokenizer()
        old_post_training = chat_module.config.POST_TRAINING
        chat_module.config.POST_TRAINING = True
        try:
            history = "old-history"
            prompt = _build_prompt("hello", history=history)
            output = inspect_logit_lens(model, tokenizer, prompt, context_len=4, device=torch.device("cpu"))
        finally:
            chat_module.config.POST_TRAINING = old_post_training

        self.assertEqual(prompt, f"{history}<|USER|>hello<|END|><|ASSISTANT|>")
        self.assertEqual(tokenizer.encoded_texts, [prompt])
        expected_ids = [index % tokenizer.vocab_size for index in range(len(prompt))][-4:]
        self.assertEqual(
            _prompt_input_ids(tokenizer, prompt, 4, torch.device("cpu")).tolist(),
            [expected_ids],
        )
        self.assertIn("prompt tokens: 4/4", output)

    def test_lens_command_usage_does_not_generate_or_mutate_history(self):
        model = self._model()
        tokenizer = self._Tokenizer()
        history = "saved history"

        def forbidden_forward(*args, **kwargs):
            raise AssertionError("/lens must not call the generation forward path")

        model.forward = forbidden_forward

        handled, message = _handle_lens_command(
            "/lens",
            model,
            tokenizer,
            history,
            context_len=8,
            device=torch.device("cpu"),
        )

        self.assertTrue(handled)
        self.assertEqual(message, "Usage: /lens <text>")
        self.assertEqual(history, "saved history")

        handled, message = _handle_lens_command(
            "/lens inspect this",
            model,
            tokenizer,
            history,
            context_len=8,
            device=torch.device("cpu"),
        )

        self.assertTrue(handled)
        self.assertIn("Logit lens", message)
        self.assertEqual(history, "saved history")


if __name__ == "__main__":
    unittest.main()
