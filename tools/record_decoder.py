#!/usr/bin/env python3
"""Record transformers' decoders for the tests that hold dash-models' `Decoder` to them.

Requires torch and transformers (the CPU builds are enough; 5.15 wrote the fixtures).

    python tools/record_decoder.py tiny [out dir]
    python tools/record_decoder.py checkpoint <snapshot dir> [out dir]

The default out dir is `crates/dash-models/tests/fixtures/decoder` for `tiny`, and `decoder/` in
`$DASH_FIXTURES` (default `fixtures/`) for `checkpoint`.

`tiny`: two small models drawn from seed 0, one of each kind the family reads, small enough to
keep in the repository:

    qwen2   a bias on q, k and v, the embeddings tied
    llama   attention_bias (a bias on q, k, v and o), the output layer its own

For each `<kind>`: `<kind>/config.json` and `<kind>/model.safetensors` (f32), and, on token ids
`ids` [2, 7] from seed 1:

    <kind>/logits.f32         the forward's logits, f32 model, [2, 7, vocab], row-major
    <kind>/logits.bf16.f32    the same model cast to bf16, its logits widened to f32
    <kind>/greedy.json        12 tokens greedy from the f32 model after each row, with the cache

`checkpoint`: a published checkpoint of the family (a transformers snapshot directory), on one
prompt, `prompt.json` holding its ids: the last position's logits in f32 and in bf16
(`<stem>.last.f32`, `<stem>.last.bf16.f32`, [vocab]), and up to 32 tokens greedy in each, to
the end-of-turn token (`<stem>.greedy.json`). Greedy is by the scores alone, with none of the
checkpoint's generation settings. `<stem>` names the checkpoint. `record.json` says what wrote
them.

torch runs on one thread, in eager attention, so the sums are in one order.
"""
import json
import os
import sys

import torch
import transformers
from transformers import AutoModelForCausalLM, GenerationConfig, LlamaConfig, Qwen2Config

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
TINY = dict(
    vocab_size=128,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=64,
    rms_norm_eps=1e-6,
    rope_theta=10000.0,
)


def write_f32(path, t):
    with open(path, "wb") as f:
        f.write(t.detach().to(torch.float32).contiguous().numpy().tobytes())


def greedy(model, ids, n):
    # Greedy by the scores alone. transformers fills a field left unset from the checkpoint's own
    # generation config, and Qwen2.5-Instruct's has a repetition penalty of 1.1, which changes the
    # scores even with sampling off: so the penalty is set, to none.
    config = GenerationConfig(
        max_new_tokens=n,
        do_sample=False,
        repetition_penalty=1.0,
        use_cache=True,
        pad_token_id=0,
        eos_token_id=model.generation_config.eos_token_id,
    )
    with torch.no_grad():
        out = model.generate(ids, generation_config=config)
    return out[:, ids.shape[1]:].tolist()


def tiny(out):
    configs = {
        "qwen2": Qwen2Config(**TINY, tie_word_embeddings=True),
        "llama": LlamaConfig(**TINY, tie_word_embeddings=False, attention_bias=True),
    }
    gen = torch.Generator().manual_seed(1)
    ids = torch.randint(0, TINY["vocab_size"], (2, 7), generator=gen)
    for kind, config in configs.items():
        torch.manual_seed(0)
        config._attn_implementation = "eager"
        model = AutoModelForCausalLM.from_config(config, dtype=torch.float32).eval()
        # Biases drawn too, which transformers starts at 0, so that each is checked.
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name.endswith(".bias"):
                    p.normal_(0, 0.1)
        d = os.path.join(out, kind)
        os.makedirs(d, exist_ok=True)
        model.save_pretrained(d, safe_serialization=True)
        with torch.no_grad():
            write_f32(os.path.join(d, "logits.f32"), model(ids).logits)
            greedy_ids = greedy(model, ids, 12)
            bf16 = model.to(torch.bfloat16)
            write_f32(os.path.join(d, "logits.bf16.f32"), bf16(ids).logits)
        for name in ("generation_config.json",):
            path = os.path.join(d, name)
            if os.path.exists(path):
                os.remove(path)
        with open(os.path.join(d, "greedy.json"), "w") as f:
            json.dump({"ids": ids.tolist(), "greedy": greedy_ids}, f)
    record(out, {"tiny": list(configs)})


def checkpoint(snapshot, out):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(snapshot)
    messages = [{"role": "user", "content": "What is 17 times 23? Answer with the number."}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = torch.tensor([tok(text)["input_ids"]])
    os.makedirs(out, exist_ok=True)
    # A transformers snapshot is `models--<org>--<name>/snapshots/<hash>`.
    parts = os.path.normpath(snapshot).split(os.sep)
    named = [p for p in parts if p.startswith("models--")]
    stem = (named[-1].split("--")[-1] if named else parts[-1]).lower()
    result = {"ids": ids[0].tolist()}
    for dtype, suffix in ((torch.float32, ""), (torch.bfloat16, ".bf16")):
        model = AutoModelForCausalLM.from_pretrained(
            snapshot, dtype=dtype, attn_implementation="eager"
        ).eval()
        with torch.no_grad():
            write_f32(os.path.join(out, f"{stem}.last{suffix}.f32"), model(ids).logits[0, -1])
        result[f"greedy{suffix}"] = greedy(model, ids, 32)[0]
        del model
    with open(os.path.join(out, "prompt.json"), "w") as f:
        json.dump({"text": text, "ids": result["ids"]}, f)
    with open(os.path.join(out, f"{stem}.greedy.json"), "w") as f:
        json.dump(result, f)
    record(out, {"checkpoint": stem})


def record(out, what):
    with open(os.path.join(out, "record.json"), "w") as f:
        json.dump(
            {
                "what": what,
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "threads": torch.get_num_threads(),
            },
            f,
            indent=1,
        )


if __name__ == "__main__":
    if sys.argv[1:2] == ["tiny"]:
        tiny(sys.argv[2] if len(sys.argv) > 2 else
             os.path.join(HERE, "..", "crates/dash-models/tests/fixtures/decoder"))
    elif sys.argv[1:2] == ["checkpoint"]:
        fixtures = os.environ.get("DASH_FIXTURES", os.path.join(HERE, "..", "fixtures"))
        checkpoint(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else
                   os.path.join(fixtures, "decoder"))
    else:
        sys.exit(__doc__)
