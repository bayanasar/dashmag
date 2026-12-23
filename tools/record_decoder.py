#!/usr/bin/env python3
"""Record transformers' decoders for the tests that hold dash-models' `Decoder` to them.

Requires torch and transformers (the CPU builds are enough; 5.15 wrote the fixtures).

    python tools/record_decoder.py tiny [out dir]
    python tools/record_decoder.py checkpoint <snapshot dir> [out dir]
    python tools/record_decoder.py tiny-gptq [out dir]
    python tools/record_decoder.py gptq <packed snapshot dir> <float snapshot dir> [out dir]

The default out dir is `crates/dash-models/tests/fixtures/decoder` for `tiny` and `tiny-gptq`, and
`decoder/` in `$DASH_FIXTURES` (default `fixtures/`) for `checkpoint` and `gptq`.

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
    qwen3_5/rounding.safetensors    of that model's first layer in bf16, on the first row: the
                              norm's input and output (`x`, `normed`), and what the gated norm after
                              the rule takes and gives (`ruled`, `gate`, `gated`)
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

`gptq`: a published checkpoint of the family packed in 4 bits as GPTQ stores it, on the prompt of
`checkpoint`, which must be recorded first. torch unpacks every weight here, `(q - zero) * scale`
in f32 with the zero read from the file, and transformers runs the family's float model over them:
no GPTQ kernel, and none of this repository's code. It writes what `checkpoint` does, under the
packed snapshot's directory name, and `<stem>.moved.json`: how far the last logits of the unpacked
weights are from the float snapshot's, both in f32, which is what the quantization itself does.

`tiny-gptq`: two small models drawn from seed 0 and packed the same way, each in two shards with
their index: groups of 128, the zero 8 stored as 7, `k_proj` left dense as some published files
leave a part of the projections. Each weight is rounded to its group's nearest of 16 values, which
is not GPTQ's choice of them; the format is. With their logits as `tiny` has them.

    qwen2-gptq     Qwen2-shaped
    qwen3_5-gptq   a layer of the gated delta rule and one of gated attention, as a model that also
                   sees images is published: the text part under `model.language_model.`, its
                   configuration inside the whole's, a tensor of a vision part (`model.visual.`) and
                   one of multi-token prediction (`mtp.`) beside it; `in_proj_a` and `in_proj_b`,
                   whose outputs are too few to pack, are dense too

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


def draw(model, hybrid):
    # Biases drawn too, which transformers starts at 0, so that each is checked; and all of the
    # hybrid's weights: at transformers' 0.02 the layers add little to the embedding and the greedy
    # tokens repeat, and at sizes that keep a layer's output as large as its input the model
    # multiplies rounding, transformers' own f32 5e-6 of the logits from an f64 run.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(".bias"):
                p.normal_(0, 0.1)
            elif hybrid and "norm" in name:
                p.add_(torch.randn_like(p) * 0.3)
            elif name.endswith("dt_bias"):
                p.normal_(0, 1)
            elif name.endswith("A_log"):
                # Slow decays, as trained models have. transformers starts them so fast that a
                # state holds one token, whose output the norm after it divides by nearly 0.
                p.normal_(-2, 1)
            elif hybrid and p.dim() > 1:
                p.normal_(0, 0.25 * p[0].numel() ** -0.5)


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
        draw(model, kind == "qwen3_5")
        d = os.path.join(out, kind)
        os.makedirs(d, exist_ok=True)
        model.save_pretrained(d, safe_serialization=True)
        with torch.no_grad():
            write_f32(os.path.join(d, "logits.f32"), model(ids).logits)
            greedy_ids = greedy(model, ids, 12)
            # `to` converts a module in place: the bf16 run is on a copy.
            bf16 = copy.deepcopy(model).to(torch.bfloat16)
            write_f32(os.path.join(d, "logits.bf16.f32"), bf16(ids).logits)
            if kind == "qwen3_5":
                rounding(bf16, ids[:1], os.path.join(d, "rounding.safetensors"))
        for name in ("generation_config.json",):
            path = os.path.join(d, name)
            if os.path.exists(path):
                os.remove(path)
        with open(os.path.join(d, "greedy.json"), "w") as f:
            json.dump({"ids": ids.tolist(), "greedy": greedy_ids}, f)
        if kind == "qwen2":
            lora(model, ids, d)
    record(out, {"tiny": list(configs), "lora": "qwen2"})


def rounding(model, ids, path):
    # What goes into two modules of the bf16 model and what comes out, where the order in which
    # they round is seen: the logits of a small model are as far from another order's.
    from safetensors.torch import save_file

    layer, kept = model.model.layers[0], {}

    def keep(names):
        def hook(_, inputs, output):
            values = [t.detach().contiguous().clone() for t in (*inputs, output)]
            kept.update(zip(names, values, strict=True))
        return hook

    hooks = [
        layer.input_layernorm.register_forward_hook(keep(["x", "normed"])),
        layer.linear_attn.norm.register_forward_hook(keep(["ruled", "gate", "gated"])),
    ]
    model(ids)
    for hook in hooks:
        hook.remove()
    assert all(t.dtype == torch.bfloat16 for t in kept.values())
    save_file(kept, path)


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


def unpack(tensors, group, stored_zero_offset):
    """A state dict with every packed projection's weight dense in f32, `[out, in]`."""
    out = {}
    for name, t in tensors.items():
        path, _, part = name.rpartition(".")
        if part == "qweight":
            words = t.to(torch.int64) & 0xFFFFFFFF
            q = torch.stack([(words >> (4 * i)) & 15 for i in range(8)], 1)
            q = q.reshape(-1, words.shape[1])
            zeros = tensors[path + ".qzeros"].to(torch.int64) & 0xFFFFFFFF
            zeros = torch.stack([(zeros >> (4 * i)) & 15 for i in range(8)], 2)
            zeros = zeros.reshape(zeros.shape[0], -1) + stored_zero_offset
            scales = tensors[path + ".scales"].to(torch.float32)
            index = torch.arange(q.shape[0]) // group
            assert torch.equal(tensors.get(path + ".g_idx", index).to(torch.int64), index)
            out[path + ".weight"] = ((q - zeros[index]).to(torch.float32) * scales[index]).T
        elif part not in ("qzeros", "scales", "g_idx"):
            out[name] = t.to(torch.float32)
    return out


def unpacked_model(config, tensors, dtype, group, stored_zero_offset):
    model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    state = unpack(tensors, group, stored_zero_offset)
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected and set(missing) <= {"lm_head.weight"}, (missing, unexpected)
    model.tie_weights()
    return model.to(dtype).eval()


def pack(w, group):
    """`[out, in]` to GPTQ's qweight, qzeros (the zero 8 stored as 7) and scales, each value the
    nearest of its group's 16."""
    w = w.T
    grouped = w.reshape(-1, group, w.shape[1])
    scales = (grouped.abs().amax(1) / 7.5).to(torch.float16)
    q = torch.round(grouped / scales.to(torch.float32)[:, None]).clamp(-8, 7) + 8
    q = q.to(torch.int64).reshape(-1, 8, w.shape[1])
    words = sum(q[:, i] << (4 * i) for i in range(8))
    signed = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)
    zeros = torch.full((scales.shape[0], w.shape[1] // 8), 0x77777777, dtype=torch.int32)
    return signed.contiguous(), zeros, scales.contiguous()


def tiny_gptq(out):
    wide = dict(vocab_size=64, hidden_size=128, intermediate_size=128, head_dim=32)
    configs = {
        "qwen2-gptq": Qwen2Config(**{**TINY, **wide, "tie_word_embeddings": True}),
        "qwen3_5-gptq": Qwen3_5TextConfig(**{
            **HYBRID,
            **wide,
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 32,
        }),
    }
    for kind, config in configs.items():
        config._attn_implementation = "eager"
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(config, dtype=torch.float32).eval()
        draw(model, kind.startswith("qwen3_5"))
        write_packed(os.path.join(out, kind), config, model)


def write_packed(d, config, model):
    from safetensors.torch import save_file

    hybrid = config.model_type == "qwen3_5_text"
    shards = [{}, {}]
    with torch.no_grad():
        for name, p in model.named_parameters():
            shard = shards[1 if ".layers.1." in name else 0]
            path = name.removesuffix(".weight")
            if ".layers." not in name or p.dim() != 2 or path.endswith(("k_proj", "_a", "_b")):
                shard[name] = p.detach().to(torch.float16).contiguous()
                continue
            qweight, qzeros, scales = pack(p, 128)
            shard[path + ".qweight"] = qweight
            shard[path + ".qzeros"] = qzeros
            shard[path + ".scales"] = scales
            shard[path + ".g_idx"] = (torch.arange(p.shape[1]) // 128).to(torch.int32)
    tensors = {**shards[0], **shards[1]}
    if hybrid:
        shards = [
            {n.replace("model.", "model.language_model.", 1): t for n, t in shard.items()}
            for shard in shards
        ]
        shards[0]["model.visual.patch_embed.proj.weight"] = torch.zeros(8, 3, 2, 4, 4)
        shards[1]["mtp.layers.0.mlp.up_proj.weight"] = torch.zeros(8, 8)
    os.makedirs(d, exist_ok=True)
    names = [f"model-0000{i + 1}-of-00002.safetensors" for i in range(2)]
    for name, shard in zip(names, shards):
        save_file(shard, os.path.join(d, name), metadata={"format": "pt"})
    with open(os.path.join(d, "model.safetensors.index.json"), "w") as f:
        weight_map = {t: name for name, shard in zip(names, shards) for t in sorted(shard)}
        json.dump({"metadata": {}, "weight_map": weight_map}, f, indent=1)
    written = config.to_dict()
    if hybrid:
        written = {
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5",
            "text_config": written,
            "tie_word_embeddings": config.tie_word_embeddings,
        }
    written["quantization_config"] = {
        "quant_method": "gptq",
        "bits": 4,
        "group_size": 128,
        "sym": True,
        "desc_act": False,
        "lm_head": False,
        "checkpoint_format": "gptq",
        "pack_dtype": "int32",
    }
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump(written, f, indent=1)
    gen = torch.Generator().manual_seed(1)
    ids = torch.randint(0, 64, (2, 70 if hybrid else 7), generator=gen)
    with torch.no_grad():
        exact = unpacked_model(config, tensors, torch.float32, 128, 1)
        write_f32(os.path.join(d, "logits.f32"), exact(ids).logits)
        greedy_ids = greedy(exact, ids, 12)
        bf16 = unpacked_model(config, tensors, torch.bfloat16, 128, 1)
        write_f32(os.path.join(d, "logits.bf16.f32"), bf16(ids).logits)
    with open(os.path.join(d, "greedy.json"), "w") as f:
        json.dump({"ids": ids.tolist(), "greedy": greedy_ids}, f)


def gptq(packed, dense, out):
    from safetensors.torch import load_file
    from transformers import AutoConfig

    with open(os.path.join(out, "prompt.json")) as f:
        ids = torch.tensor([json.load(f)["ids"]])
    config = AutoConfig.from_pretrained(packed)
    q = config.quantization_config
    group = q["group_size"]
    del config.quantization_config
    config._attn_implementation = "eager"
    tensors = {}
    for name in sorted(os.listdir(packed)):
        if name.endswith(".safetensors"):
            tensors.update(load_file(os.path.join(packed, name)))
    stored = {int(w) & 0xFFFFFFFF for n, t in tensors.items() if n.endswith("qzeros") for w in t.unique()}
    assert stored in ({0x77777777}, {0x88888888}), stored
    offset = 1 if stored == {0x77777777} else 0
    stem = os.path.basename(os.path.normpath(packed)).lower()
    result = {"ids": ids[0].tolist(), "stored_zeros": hex(stored.pop())}
    last = {}
    for dtype, suffix in ((torch.float32, ""), (torch.bfloat16, ".bf16")):
        model = unpacked_model(config, tensors, dtype, group, offset)
        model.generation_config = GenerationConfig.from_pretrained(dense)
        with torch.no_grad():
            last[suffix] = model(ids).logits[0, -1].to(torch.float32)
        write_f32(os.path.join(out, f"{stem}.last{suffix}.f32"), last[suffix])
        result[f"greedy{suffix}"] = greedy(model, ids, 32)[0]
        del model
    model = AutoModelForCausalLM.from_pretrained(
        dense, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    with torch.no_grad():
        exact = model(ids).logits[0, -1]
    moved = last[""] - exact
    with open(os.path.join(out, f"{stem}.moved.json"), "w") as f:
        json.dump({
            "rms": moved.pow(2).mean().sqrt().item(),
            "max": moved.abs().max().item(),
            "size": exact.abs().max().item(),
            "same_top": bool(last[""].argmax() == exact.argmax()),
        }, f)
    with open(os.path.join(out, f"{stem}.greedy.json"), "w") as f:
        json.dump(result, f)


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
    elif sys.argv[1:2] == ["tiny-gptq"]:
        tiny_gptq(sys.argv[2] if len(sys.argv) > 2 else
                  os.path.join(HERE, "..", "crates/dash-models/tests/fixtures/decoder"))
    elif sys.argv[1:2] == ["gptq"] and len(sys.argv) > 3:
        fixtures = os.environ.get("DASH_FIXTURES", os.path.join(HERE, "..", "fixtures"))
        gptq(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else
             os.path.join(fixtures, "decoder"))
    else:
        sys.exit(__doc__)
