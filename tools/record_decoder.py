#!/usr/bin/env python3
"""Record transformers' decoders for the tests that hold dash-models' `Decoder` to them.

Requires torch and transformers (the CPU builds are enough; 5.15 wrote the fixtures).

    python tools/record_decoder.py tiny [out dir]
    python tools/record_decoder.py checkpoint <snapshot dir> [out dir]

The default out dir is `crates/dash-models/tests/fixtures/decoder` for `tiny`, and `decoder/` in
`$DASH_FIXTURES` (default `fixtures/`) for `checkpoint`.

`tiny`: three small models drawn from seed 0, one of each kind the family reads, small enough to
keep in the repository:

    qwen2     a bias on q, k and v, the embeddings tied
    llama     attention_bias (a bias on q, k, v and o), the output layer its own
    qwen3_5   three layers of the gated delta rule, two value heads to a key head, then one of
              gated attention that rotates a quarter of a head's features; the output layer its own

For each `<kind>`: `<kind>/config.json` and `<kind>/model.safetensors` (f32), and, on token ids
`ids` from seed 1, [2, 7], or [2, 70] for `qwen3_5`, past the 64 tokens of a chunk of its rule:

    <kind>/logits.f32         the forward's logits, f32 model, [2, T, vocab], row-major
    <kind>/logits.bf16.f32    the same model cast to bf16, its logits widened to f32
    <kind>/greedy.json        12 tokens greedy from the f32 model after each row, with the cache

and for `qwen2` a PEFT adapter on every projection and its gradients (see `lora` below). PEFT is
needed for it (0.20 wrote the fixtures).

`checkpoint`: a published checkpoint of the family (a transformers snapshot directory), on one
prompt, `prompt.json` holding its ids: the last position's logits in f32 and in bf16
(`<stem>.last.f32`, `<stem>.last.bf16.f32`, [vocab]), and up to 32 tokens greedy in each, to
the end-of-turn token (`<stem>.greedy.json`). For a `qwen3_5` checkpoint the prompt is longer than
a chunk, its ids are in `<stem>.prompt.json`, and the logits each greedy token was taken from are
kept too, by transformers' steps through its cache (`<stem>.steps.f32`, `<stem>.steps.bf16.f32`,
[n, vocab], about 1 MB a token), the f32 run's tokens fed in both. Greedy is by the scores
alone, with none of the checkpoint's generation settings. `<stem>` names the checkpoint.
`record.json` says what wrote them.

torch runs on one thread, in eager attention, so the sums are in one order.
"""
import copy
import json
import os
import sys

import torch
import transformers
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    GenerationConfig,
    LlamaConfig,
    Qwen2Config,
    Qwen3_5TextConfig,
)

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
HYBRID = dict(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=48,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    max_position_embeddings=128,
    rms_norm_eps=1e-6,
    tie_word_embeddings=False,
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    linear_key_head_dim=8,
    linear_value_head_dim=12,
    rope_parameters={"rope_type": "default", "rope_theta": 1e4, "partial_rotary_factor": 0.25},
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
        # Every token counts: without a mask, `generate` takes those of the padding's id out.
        mask = torch.ones_like(ids)
        out = model.generate(ids, attention_mask=mask, generation_config=config)
    return out[:, ids.shape[1]:].tolist()


def tiny(out):
    configs = {
        "qwen2": Qwen2Config(**TINY, tie_word_embeddings=True),
        "llama": LlamaConfig(**TINY, tie_word_embeddings=False, attention_bias=True),
        "qwen3_5": Qwen3_5TextConfig(**HYBRID),
    }
    for kind, config in configs.items():
        gen = torch.Generator().manual_seed(1)
        length = 70 if kind == "qwen3_5" else 7
        ids = torch.randint(0, config.vocab_size, (2, length), generator=gen)
        torch.manual_seed(0)
        config._attn_implementation = "eager"
        model = AutoModelForCausalLM.from_config(config, dtype=torch.float32).eval()
        # Biases drawn too, which transformers starts at 0, so that each is checked; and all of the
        # hybrid's weights: at transformers' 0.02 the layers add little to the embedding and the
        # greedy tokens repeat, and at sizes that keep a layer's output as large as its input the
        # model multiplies rounding, transformers' own f32 5e-6 of the logits from an f64 run.
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name.endswith(".bias"):
                    p.normal_(0, 0.1)
                elif kind == "qwen3_5" and "norm" in name:
                    p.add_(torch.randn_like(p) * 0.3)
                elif name.endswith("dt_bias"):
                    p.normal_(0, 1)
                elif name.endswith("A_log"):
                    # Slow decays, as trained models have. transformers starts them so fast that a
                    # state holds one token, whose output the norm after it divides by nearly 0.
                    p.normal_(-2, 1)
                elif kind == "qwen3_5" and p.dim() > 1:
                    p.normal_(0, 0.25 * p[0].numel() ** -0.5)
        d = os.path.join(out, kind)
        os.makedirs(d, exist_ok=True)
        model.save_pretrained(d, safe_serialization=True)
        with torch.no_grad():
            write_f32(os.path.join(d, "logits.f32"), model(ids).logits)
            greedy_ids = greedy(model, ids, 12)
            # `to` converts a module in place: the bf16 run is on a copy.
            bf16 = copy.deepcopy(model).to(torch.bfloat16)
            write_f32(os.path.join(d, "logits.bf16.f32"), bf16(ids).logits)
        for name in ("generation_config.json",):
            path = os.path.join(d, name)
            if os.path.exists(path):
                os.remove(path)
        with open(os.path.join(d, "greedy.json"), "w") as f:
            json.dump({"ids": ids.tolist(), "greedy": greedy_ids}, f)
        if kind == "qwen2":
            lora(model, ids, d)
    record(out, {"tiny": list(configs), "lora": "qwen2"})


def lora(model, ids, d):
    """A PEFT adapter on every projection of the Qwen2-shaped model, both factors drawn (PEFT
    starts lora_B at 0, which would check nothing), in `qwen2/adapter/`; the logits with it
    (`logits.lora.f32`); and the gradient of the mean negative log-likelihood of each next token,
    `-mean(log_softmax(logits[:, :-1])[ids[:, 1:]])`, with respect to every factor
    (`lora_grads.safetensors`, PEFT's names, f32) and its value (`lora_loss.json`)."""
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import save_file

    torch.manual_seed(2)
    config = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
        ],
        lora_dropout=0.0,
        init_lora_weights=False,
    )
    peft = get_peft_model(model, config)
    peft.save_pretrained(os.path.join(d, "adapter"))
    os.remove(os.path.join(d, "adapter", "README.md"))
    logits = peft(ids).logits
    write_f32(os.path.join(d, "logits.lora.f32"), logits)
    logp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    loss = -logp.gather(-1, ids[:, 1:, None]).mean()
    loss.backward()
    grads = {
        f"base_model.model.{n.removeprefix('base_model.model.')}": p.grad.detach().contiguous()
        for n, p in peft.named_parameters()
        if p.requires_grad
    }
    save_file(grads, os.path.join(d, "lora_grads.safetensors"))
    with open(os.path.join(d, "lora_loss.json"), "w") as f:
        json.dump({"loss": loss.item()}, f)


SHORT = "What is 17 times 23? Answer with the number."
LONG = (
    "A library lends each reader at most four books for three weeks. A reader who returns a book "
    "late pays ten cents a day for it, and no more than two euros a book. Anna took four books on "
    "the first of March, returned two of them on the twentieth, one on the thirtieth, and the last "
    "on the twentieth of April. Which books were late, by how many days, and what does Anna pay "
    "in all? Explain each step before you give the sum."
)


def steps(model, ids, chosen):
    """The logits each of the tokens `chosen` was taken from, or would have been, after `ids`, by
    the prompt's pass and then a token a step through the cache: [n, vocab]."""
    with torch.no_grad():
        out = model(ids, use_cache=True)
        rows = [out.logits[0, -1]]
        for token in chosen[:-1]:
            step = torch.tensor([[token]])
            out = model(step, past_key_values=out.past_key_values, use_cache=True)
            rows.append(out.logits[0, -1])
    return torch.stack(rows)


def checkpoint(snapshot, out):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(snapshot)
    hybrid = AutoConfig.from_pretrained(snapshot).model_type.startswith("qwen3_5")
    messages = [{"role": "user", "content": LONG if hybrid else SHORT}]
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
        if hybrid:
            write_f32(os.path.join(out, f"{stem}.steps{suffix}.f32"),
                      steps(model, ids, result["greedy"]))
        del model
    prompt = f"{stem}.prompt.json" if hybrid else "prompt.json"
    with open(os.path.join(out, prompt), "w") as f:
        json.dump({"text": text, "ids": result["ids"]}, f)
    with open(os.path.join(out, f"{stem}.greedy.json"), "w") as f:
        json.dump(result, f)
    record(out, {"checkpoint": stem})


def peft_version():
    try:
        import peft

        return peft.__version__
    except ImportError:
        return None


def record(out, what):
    with open(os.path.join(out, "record.json"), "w") as f:
        json.dump(
            {
                "what": what,
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "peft": peft_version(),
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
