"""
Diagnose.py
-----------
Finds out WHY the model is returning dead logits.

A suspect answering "[...]" means cache_ops.decode() refused to generate
because the logits carried no signal. That guard is working; the question
is what upstream produced them. This walks the whole path and reports the
first place the numbers go wrong.

    py Diagnose.py                    check the current setup
    py Diagnose.py --case cases/x.json    check a specific case
    py Diagnose.py --fp32             same, but in float32

Paste the whole output when reporting the problem.
"""

import argparse
import json
import sys
from pathlib import Path

import torch

import cache_ops as co

HERE = Path(__file__).parent


def rule(t=""):
    print("\n" + "=" * 62)
    if t:
        print(t)
        print("=" * 62)


def stat(name, t):
    """Describe a tensor honestly, including how it is broken."""
    if t is None:
        return f"{name}: None"
    f = torch.isfinite(t)
    n_nan = int(torch.isnan(t).sum())
    n_inf = int(torch.isinf(t).sum())
    if not bool(f.any()):
        return f"{name}: ALL non-finite  ({n_nan} NaN, {n_inf} inf)"
    v = t[f].float()
    return (f"{name}: min {v.min():+.3e}  max {v.max():+.3e}  "
            f"mean {v.mean():+.3e}  std {v.std():.3e}"
            + (f"   [{n_nan} NaN, {n_inf} inf]" if (n_nan or n_inf) else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default=None)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    # ---------------------------------------------------------- hardware
    rule("HARDWARE")
    print(f"torch            {torch.__version__}")
    print(f"cuda available   {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        cc = torch.cuda.get_device_capability(0)
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"card             {torch.cuda.get_device_name(0)}")
        print(f"compute cap      {cc[0]}.{cc[1]}")
        print(f"total VRAM       {total:.2f} GB")
        if cc[0] < 7:
            print()
            print("  NOTE: this is a pre-Volta card. Native fp16 arithmetic")
            print("  runs at a small fraction of fp32 throughput here, so")
            print("  fp16 buys memory but costs speed - and it is the")
            print("  precision most likely to overflow inside attention.")
            print("  If this run shows non-finite values, try --fp32.")

    # ---------------------------------------------------------- model
    rule("MODEL")
    import Model_setup
    name = args.model or Model_setup.pick_model()[0]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    from transformers import AutoModelForCausalLM, AutoTokenizer
    dt = torch.float32 if args.fp32 else (
        torch.float16 if device == "cuda" else torch.float32)
    print(f"loading {name} as {dt} on {device}")
    tok = AutoTokenizer.from_pretrained(name)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            name, dtype=dt, attn_implementation="eager")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            name, torch_dtype=dt, attn_implementation="eager")
    model = model.to(device).eval()
    print(f"  {sum(p.numel() for p in model.parameters())/1e9:.2f}B params, "
          f"{model.config.num_hidden_layers} layers, dtype {next(model.parameters()).dtype}")
    if device == "cuda":
        print(f"  {torch.cuda.memory_allocated()/1e9:.2f} GB weights resident")

    # are the weights themselves sane?
    bad = [n for n, p in model.named_parameters()
           if not bool(torch.isfinite(p).all())]
    print(f"  weights containing NaN/inf: {len(bad)}"
          + (f"  first: {bad[:3]}" if bad else "  (none)"))

    # ---------------------------------------------------------- case
    rule("CASE")
    path = Path(args.case) if args.case else HERE / "Case_Ashfield.json"
    if not path.exists():
        print(f"no case at {path}")
        return
    case = json.loads(path.read_text(encoding="utf-8"))
    print(f"{path.name}  \u2014  {case['title']}  "
          f"({len(case['suspects'])} suspects, by {case.get('generated_by','?')})")

    from Suspects import (make_shared_block, make_private_block,
                          compute_shared_len, build_base_ids)
    sb = make_shared_block(case)
    privs = [make_private_block(case, sp) for sp in case["suspects"]]
    n_shared, shared_ids = compute_shared_len(tok, sb, privs)
    bases = [len(build_base_ids(tok, sb, p)) for p in privs]
    print(f"shared prefix    {n_shared} tokens")
    print(f"per-suspect base {bases}")
    print(f"longest prompt   {max(bases)} tokens before any question")

    # ---------------------------------------------------------- prefill
    rule("PREFILL - where do the numbers die?")
    ids = torch.tensor([shared_ids], device=device)

    with torch.no_grad():
        out = model(input_ids=ids,
                    attention_mask=torch.ones(1, ids.shape[1], device=device),
                    position_ids=torch.arange(ids.shape[1], device=device).unsqueeze(0),
                    use_cache=True, output_hidden_states=True)

    hs = out.hidden_states
    print(f"hidden states: {len(hs)} (embedding + {len(hs)-1} layers)")
    first_bad = None
    for i, h in enumerate(hs):
        ok = bool(torch.isfinite(h).all())
        if not ok and first_bad is None:
            first_bad = i
        if i < 3 or i >= len(hs) - 2 or not ok:
            tag = "embedding" if i == 0 else f"layer {i-1:>2}"
            print(f"  {tag:<12} {stat('', h).lstrip(': ')}")
    if first_bad is not None:
        print(f"\n  >>> first non-finite hidden state: "
              + ("embedding" if first_bad == 0 else f"layer {first_bad-1}"))
        print("  >>> the forward pass is overflowing, not the cache layer")
    else:
        print("\n  all hidden states finite")

    print()
    print(" ", stat("logits", out.logits))
    health = co.logits_health(out.logits)
    print(f"  logits_health: {health}")

    last = out.logits[:, -1, :].float()
    top = last.topk(5)
    print(f"  top-5 ids     {top.indices[0].tolist()}")
    print(f"  top-5 values  {[round(float(v),3) for v in top.values[0]]}")
    print(f"  top-5 tokens  {[tok.decode([i]) for i in top.indices[0].tolist()]!r}")

    if health == "degenerate":
        print("\n  >>> the logits carry no signal but are finite.")
        print("  >>> that usually means the hidden states collapsed;")
        print("  >>> check which layer above first looks wrong.")
    elif health == "non_finite":
        print("\n  >>> the logits are NaN or inf. On fp16 this is an")
        print("  >>> overflow inside attention. Re-run with --fp32.")

    # ---------------------------------------------------------- generate
    rule("GENERATION")
    cache = co.normalise(out.past_key_values)
    text, _, produced = co.decode(model, tok, cache, out.logits,
                                  max_tokens=20, context_ids=shared_ids)
    print(f"produced {len(produced)} tokens")
    print(f"text: {text.strip()[:160]!r}")
    if not produced:
        print("\n  >>> decode() aborted, which is why answers show as [...]")

    # with the safeguards off, to separate cause from symptom
    text2, _, produced2 = co.decode(model, tok, cache, out.logits,
                                    max_tokens=20, context_ids=shared_ids,
                                    repetition_penalty=1.0, no_repeat_ngram=0)
    print(f"\nwithout penalty/ngram block: {len(produced2)} tokens")
    print(f"text: {text2.strip()[:160]!r}")
    print(f"ids : {produced2[:12]}")
    if produced2 and produced2[:6] == list(range(produced2[0], produced2[0] + 6)):
        print("  >>> consecutive ids: the logits are flat, confirmed")

    rule("VERDICT")
    if bad:
        print("The model weights themselves contain NaN. The download is")
        print("corrupt - clear the HuggingFace cache and re-download.")
    elif first_bad is not None:
        print(f"The forward pass overflows at "
              + ("the embedding" if first_bad == 0 else f"layer {first_bad-1}") + ".")
        print("This is a precision problem, not a cache problem.")
        print("Re-run with --fp32. If that fixes it, set the model to load")
        print("in float32 (see Model_setup.py).")
    elif health != "ok":
        print(f"Logits are {health} although every hidden state is finite.")
        print("Send this whole output - this combination is unusual.")
    elif not produced:
        print("Logits look healthy but decode still aborted. That is a bug")
        print("in the health check rather than the model. Send this output.")
    else:
        print("This path is healthy. If the game still shows [...], the")
        print("problem appears later - try --case with the exact case file")
        print("that fails.")


if __name__ == "__main__":
    main()