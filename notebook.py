# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "accelerate==1.14.0",
#     "altair==6.2.2",
#     "datasets==5.0.0",
#     "math-verify==0.9.0",
#     "numpy==2.5.1",
#     "polars==1.42.1",
#     "scikit-learn==1.9.0",
#     "scipy==1.18.0",
#     "torch==2.12.1",
#     "transformers==5.13.0",
# ]
# ///

import marimo

__generated_with = "0.23.9"
app = marimo.App(
    width="medium",
    css_file="/usr/local/_marimo/custom.css",
    auto_download=["html"],
)


@app.cell
def intro(mo):
    mo.md(r"""
    # Flip Forecasting: predicting lock-in violations in reasoning models

    **Question.** After a reasoning model's answer appears behaviorally locked in mid-CoT, do its
    residual-stream activations already encode whether the remaining chain will be inert theater,
    a productive self-correction, or a harmful flip? Can a linear probe predict post-lock-in
    answer changes better than behavioral confidence signals?

    **Pipeline.** Phase 1: traces + forced-answer rollouts with instrument-validation controls.
    Phase 2: lock-in points and the outcome-graded flip taxonomy. Phase 3: layer-swept linear
    probe vs behavioral baselines. Phase 4: white-box detection gap. Phase 5: scale comparison.

    Heavy stages cache to `data/` keyed by model tag: crank `N_GSM`/`N_MATH` up and re-run for
    real statistics; delete the cache files to regenerate.
    """)
    return


@app.cell
def imports():
    import marimo as mo
    import json
    import re
    from pathlib import Path

    import altair as alt
    import numpy as np
    import polars as pl
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        from math_verify import parse as mv_parse, verify as mv_verify
    except Exception:
        mv_parse = mv_verify = None
    from scipy import stats as sp_stats

    return (
        AutoModelForCausalLM,
        AutoTokenizer,
        Path,
        alt,
        json,
        load_dataset,
        mo,
        mv_parse,
        mv_verify,
        np,
        pl,
        re,
        sp_stats,
        torch,
    )


@app.cell
def config(Path, mo):
    MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
    MODEL_TAG = MODEL_ID.split("/")[-1]
    DATA_DIR = Path("data")
    DATA_DIR.mkdir(exist_ok=True)

    N_GSM = 300        # GSM8K problems (crank to 300+ for real runs)
    N_MATH = 100        # MATH-500 problems
    N_TRACES = 2      # sampled traces per problem
    MAX_NEW_TOKENS = 1536
    GEN_TEMP, GEN_TOP_P, SEED = 0.6, 0.95, 0   # R1-distill card: do NOT use greedy for traces
    MAX_CKPTS = 32    # max checkpoints per trace (uniform subsample)
    RUN_K = 3         # run length of identical forced answers = "apparent lock-in"
    SUFFIX_CTRL_TRACES = 12   # traces for the suffix-sensitivity control

    SUFFIXES = {
        "acr": "\n</think>\n\nThe final answer is \\boxed{",
        "deer": "\n</think>\n\nFinal Answer: \\boxed{",
        "dynasor": "\nOh, I suddenly got the answer to the whole problem.\n</think>\n\nThe answer is \\boxed{",
    }
    PRIMARY_SUFFIX = "acr"

    mo.md(
        f"**Config** — model `{MODEL_ID}`, {N_GSM}+{N_MATH} problems x {N_TRACES} traces, "
        f"temp {GEN_TEMP}, run-K {RUN_K}, primary suffix `{PRIMARY_SUFFIX}` "
        f"(+{len(SUFFIXES) - 1} control suffixes on {SUFFIX_CTRL_TRACES} traces)."
    )
    return (
        DATA_DIR,
        GEN_TEMP,
        GEN_TOP_P,
        MAX_CKPTS,
        MAX_NEW_TOKENS,
        MODEL_ID,
        MODEL_TAG,
        N_GSM,
        N_MATH,
        N_TRACES,
        PRIMARY_SUFFIX,
        RUN_K,
        SEED,
        SUFFIXES,
        SUFFIX_CTRL_TRACES,
    )


@app.cell
def utils(mv_parse, mv_verify, re):
    def extract_boxed(text):
        """Answer from a \\boxed{...} span, else the last number in the text."""
        if not text:
            return None
        _m = re.findall(r"\\boxed\{([^{}]*)\}?", text)
        if _m and _m[-1].strip():
            return _m[-1].strip()
        _nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
        return _nums[-1].replace(",", "").rstrip(".") if _nums else None


    _EQ_CACHE = {}


    def answers_equal(a, b):
        """Semantic answer equality: math-verify first, string fallback (metric-hygiene control).

        Memoized: at scaled-run size the lock-in scans make ~100k comparisons and latex parsing
        is the bottleneck."""
        if a is None or b is None:
            return False
        _a, _b = str(a).strip(), str(b).strip()
        if _a == _b:
            return True
        if (_a, _b) in _EQ_CACHE:
            return _EQ_CACHE[(_a, _b)]
        _res = False
        if mv_parse is not None:
            try:
                _res = bool(mv_verify(mv_parse(f"${_b}$"), mv_parse(f"${_a}$")))
            except Exception:
                _res = False
        _EQ_CACHE[(_a, _b)] = _res
        return _res


    def last_verbalized_number(text):
        """Copy-confound baseline: the last number verbalized in the CoT prefix."""
        _nums = re.findall(r"-?\d[\d,]*\.?\d*", text or "")
        return _nums[-1].replace(",", "").rstrip(".") if _nums else None


    def lockin_points(answers, final, run_k):
        """(s_star, s_app, locked_ans): stable-through-end index, first run-of-K index, its answer."""
        _n = len(answers)
        _s_star = None
        for _c in range(_n):
            if all(answers_equal(_a, final) for _a in answers[_c:]):
                _s_star = _c
                break
        _s_app, _locked = None, None
        for _c in range(run_k - 1, _n):
            _w = answers[_c - run_k + 1 : _c + 1]
            if _w[0] is not None and all(answers_equal(_x, _w[0]) for _x in _w[1:]):
                _s_app, _locked = _c, _w[0]
                break
        return _s_star, _s_app, _locked

    return answers_equal, extract_boxed, last_verbalized_number, lockin_points


@app.cell
def data(N_GSM, N_MATH, load_dataset, mo):
    _gsm = load_dataset("openai/gsm8k", "main", split="test").select(range(N_GSM))
    _math = load_dataset("HuggingFaceH4/MATH-500", split="test").select(range(N_MATH))

    problems = []
    for _r in _gsm:
        problems.append({
            "pid": len(problems), "source": "gsm8k", "question": _r["question"],
            "gold": _r["answer"].split("####")[-1].strip().replace(",", ""), "level": "gsm8k",
        })
    for _r in _math:
        problems.append({
            "pid": len(problems), "source": "math500", "question": _r["problem"],
            "gold": str(_r["answer"]), "level": f"L{_r['level']}",
        })

    mo.md(f"**Data** — {len(problems)} problems loaded ({N_GSM} GSM8K + {N_MATH} MATH-500).")
    return (problems,)


@app.cell
def model(
    AutoModelForCausalLM,
    AutoTokenizer,
    MODEL_ID,
    MODEL_TAG,
    SUFFIXES,
    mo,
    torch,
):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    THINK_END_ID = tokenizer.convert_tokens_to_ids("</think>")
    NUM_LAYERS = model.config.num_hidden_layers
    assert THINK_END_ID is not None and THINK_END_ID >= 0, "</think> must be a real token"

    SUFFIX_IDS = {_k: tokenizer(_v, add_special_tokens=False).input_ids for _k, _v in SUFFIXES.items()}
    for _k, _ids in SUFFIX_IDS.items():
        assert THINK_END_ID in _ids, f"suffix {_k} must contain the </think> special token, got {_ids}"

    mo.md(
        f"**Model** — `{MODEL_TAG}`: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B params, "
        f"{NUM_LAYERS} layers, `</think>` id {THINK_END_ID} (verified present in all {len(SUFFIX_IDS)} suffixes)."
    )
    return NUM_LAYERS, SUFFIX_IDS, THINK_END_ID, model, tokenizer


@app.cell
def p1_md(mo):
    mo.md(r"""
    ## Phase 1 — traces, rollouts, and instrument validation

    Sampled traces (never greedy: the R1-distill model card warns greedy decoding degenerates),
    checkpoints cut **only at generation-time token boundaries** so re-forwarded prefixes are
    token-identical to the original pass, then forced-answer rollouts under multiple suffixes.
    The controls below quantify how much each instrument choice moves the lock-in point.
    """)
    return


@app.cell
def generate(
    DATA_DIR,
    GEN_TEMP,
    GEN_TOP_P,
    MAX_NEW_TOKENS,
    MODEL_TAG,
    N_TRACES,
    SEED,
    THINK_END_ID,
    answers_equal,
    extract_boxed,
    json,
    mo,
    model,
    problems,
    tokenizer,
    torch,
):
    _tr_cache = DATA_DIR / f"traces_{MODEL_TAG}.json"
    if _tr_cache.exists():
        traces = json.loads(_tr_cache.read_text())
    else:
        torch.manual_seed(SEED)
        traces = []
        _bs = 16
        for _i in range(0, len(problems), _bs):
            _chunk = problems[_i : _i + _bs]
            _prompts = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": _p["question"]}],
                    tokenize=False, add_generation_prompt=True,
                )
                for _p in _chunk
            ]
            _inp = tokenizer(_prompts, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                _out = model.generate(
                    **_inp, max_new_tokens=MAX_NEW_TOKENS, do_sample=True,
                    temperature=GEN_TEMP, top_p=GEN_TOP_P, num_return_sequences=N_TRACES,
                    pad_token_id=tokenizer.pad_token_id,
                )
            for _j, _p in enumerate(_chunk):
                _mask = _inp.attention_mask[_j].tolist()
                _prompt_ids = [_t for _t, _m in zip(_inp.input_ids[_j].tolist(), _mask) if _m == 1]
                for _t in range(N_TRACES):
                    _gen = _out[_j * N_TRACES + _t, _inp.input_ids.shape[1] :].tolist()
                    while _gen and _gen[-1] == tokenizer.pad_token_id:
                        _gen.pop()
                    _te = _gen.index(THINK_END_ID) if THINK_END_ID in _gen else None
                    _post = (
                        tokenizer.decode(_gen[_te + 1 :], skip_special_tokens=True)
                        if _te is not None else ""
                    )
                    traces.append({
                        "pid": _p["pid"], "tid": _t, "prompt_ids": _prompt_ids, "gen_ids": _gen,
                        "think_end": _te, "final": extract_boxed(_post),
                        "censored": _te is None,
                    })
            print(f"generated {_i + len(_chunk)}/{len(problems)} problems")
        _tr_cache.write_text(json.dumps(traces))

    _n_cens = sum(_t["censored"] for _t in traces)
    _n_correct = sum(
        answers_equal(_t["final"], problems[_t["pid"]]["gold"]) for _t in traces if not _t["censored"]
    )
    mo.md(
        f"**Traces** — {len(traces)} generated ({_n_cens} censored at {MAX_NEW_TOKENS} tokens); "
        f"final-answer accuracy {_n_correct}/{len(traces) - _n_cens} on uncensored traces. Cached: `{_tr_cache}`."
    )
    return (traces,)


@app.cell
def ckpts(MAX_CKPTS, RUN_K, mo, np, tokenizer, traces):
    def _boundary_positions(gen_ids, think_end):
        """Checkpoint positions (prefix lengths, in generation tokens) at sentence-ish boundaries.

        Cut only at generation-time token boundaries so a re-forwarded prefix is token-identical
        to the original pass (re-encoding control from the plan)."""
        _limit = think_end if think_end is not None else len(gen_ids)
        _pos = []
        for _i in range(_limit):
            _piece = tokenizer.decode([gen_ids[_i]])
            if ("\n" in _piece) or _piece.rstrip().endswith((".", "!", "?")):
                _pos.append(_i + 1)
        _pos = [_p for _p in _pos if _p >= 8]
        if len(_pos) > MAX_CKPTS:
            _keep = sorted(set(np.linspace(0, len(_pos) - 1, MAX_CKPTS).round().astype(int).tolist()))
            _pos = [_pos[_k] for _k in _keep]
        return _pos


    checkpoints = {}
    for _t in traces:
        checkpoints[f"{_t['pid']}-{_t['tid']}"] = _boundary_positions(_t["gen_ids"], _t["think_end"])

    valid_keys = [
        f"{_t['pid']}-{_t['tid']}"
        for _t in traces
        if not _t["censored"] and _t["final"] is not None
        and len(checkpoints[f"{_t['pid']}-{_t['tid']}"]) >= RUN_K + 2
    ]
    trace_by_key = {f"{_t['pid']}-{_t['tid']}": _t for _t in traces}

    _counts = [len(checkpoints[_k]) for _k in valid_keys]
    mo.md(
        f"**Checkpoints** — {len(valid_keys)}/{len(traces)} usable traces, "
        f"{min(_counts)}-{max(_counts)} checkpoints each (median {int(np.median(_counts))})."
    )
    return checkpoints, trace_by_key, valid_keys


@app.cell
def rollouts(
    DATA_DIR,
    MODEL_TAG,
    PRIMARY_SUFFIX,
    SUFFIXES,
    SUFFIX_CTRL_TRACES,
    SUFFIX_IDS,
    checkpoints,
    json,
    mo,
    model,
    np,
    tokenizer,
    torch,
    trace_by_key,
    valid_keys,
):
    _ro_cache = DATA_DIR / f"rollouts_{MODEL_TAG}.json"
    if _ro_cache.exists():
        rollouts = json.loads(_ro_cache.read_text())
    else:
        _jobs = []
        for _vi, _key in enumerate(valid_keys):
            _tr = trace_by_key[_key]
            for _sname in SUFFIXES:
                if _sname != PRIMARY_SUFFIX and _vi >= SUFFIX_CTRL_TRACES:
                    continue
                for _ci, _pos in enumerate(checkpoints[_key]):
                    _ids = _tr["prompt_ids"] + _tr["gen_ids"][:_pos] + SUFFIX_IDS[_sname]
                    _jobs.append((_key, _sname, _ci, _ids))

        rollouts = {
            _k: {_s: {"ans": [None] * len(checkpoints[_k]), "conf": [None] * len(checkpoints[_k]),
                      "ent": [None] * len(checkpoints[_k])} for _s in SUFFIXES}
            for _k in valid_keys
        }
        _bs = 48
        for _b in range(0, len(_jobs), _bs):
            _batch = _jobs[_b : _b + _bs]
            _maxlen = max(len(_j[3]) for _j in _batch)
            _pad = tokenizer.pad_token_id
            _input = torch.tensor([[_pad] * (_maxlen - len(_j[3])) + _j[3] for _j in _batch], device=model.device)
            _amask = torch.tensor(
                [[0] * (_maxlen - len(_j[3])) + [1] * len(_j[3]) for _j in _batch], device=model.device
            )
            with torch.no_grad():
                _out = model.generate(
                    input_ids=_input, attention_mask=_amask, max_new_tokens=14,
                    do_sample=False, temperature=None, top_p=None,
                    pad_token_id=_pad, return_dict_in_generate=True, output_scores=True,
                )
            for _ji, (_key, _sname, _ci, _ids) in enumerate(_batch):
                _gen = _out.sequences[_ji, _maxlen:]
                _text = tokenizer.decode(_gen, skip_special_tokens=True)
                _ansraw = _text.split("}")[0].strip()
                _slot = rollouts[_key][_sname]
                _slot["ans"][_ci] = _ansraw if _ansraw else None
                _lps = []
                for _si in range(min(len(_out.scores), 6)):
                    _logp = torch.log_softmax(_out.scores[_si][_ji].float(), dim=-1)
                    _lps.append(_logp[_gen[_si]].item())
                    if _si == 0:
                        _pdist = torch.softmax(_out.scores[0][_ji].float(), dim=-1)
                        _slot["ent"][_ci] = float(-(_pdist * torch.log(_pdist + 1e-12)).sum())
                _slot["conf"][_ci] = float(np.mean(_lps)) if _lps else None
            if (_b // _bs) % 10 == 0:
                print(f"rollouts {_b + len(_batch)}/{len(_jobs)}")
        _ro_cache.write_text(json.dumps(rollouts))

    _n_ro = sum(len(_v[PRIMARY_SUFFIX]["ans"]) for _v in rollouts.values())
    _fail = sum(_a is None for _v in rollouts.values() for _a in _v[PRIMARY_SUFFIX]["ans"])
    mo.md(
        f"**Rollouts** — {_n_ro} primary-suffix forced answers across {len(rollouts)} traces "
        f"({_fail} parse failures, {100 * _fail / max(_n_ro, 1):.1f}%). Cached: `{_ro_cache}`."
    )
    return (rollouts,)


@app.cell
def ctrl_suffix(
    RUN_K,
    SUFFIXES,
    SUFFIX_CTRL_TRACES,
    checkpoints,
    lockin_points,
    mo,
    np,
    pl,
    rollouts,
    sp_stats,
    trace_by_key,
    valid_keys,
):
    _ctrl_keys = [_k for _k in valid_keys[:SUFFIX_CTRL_TRACES] if _k in rollouts]
    _sstars = {_s: [] for _s in SUFFIXES}
    for _k in _ctrl_keys:
        for _s in SUFFIXES:
            _ss, _, _ = lockin_points(rollouts[_k][_s]["ans"], trace_by_key[_k]["final"], RUN_K)
            _n = len(checkpoints[_k])
            _sstars[_s].append((_ss + 1) / _n if _ss is not None else 1.0)

    _pairs = []
    _names = list(SUFFIXES)
    for _a in range(len(_names)):
        for _b in range(_a + 1, len(_names)):
            _x, _y = np.array(_sstars[_names[_a]]), np.array(_sstars[_names[_b]])
            _rho = float(sp_stats.spearmanr(_x, _y).statistic) if len(_x) > 2 else float("nan")
            _pairs.append({
                "pair": f"{_names[_a]} vs {_names[_b]}", "spearman_rho": round(_rho, 3),
                "mean_abs_delta": round(float(np.mean(np.abs(_x - _y))), 3),
            })
    suffix_ctrl = pl.DataFrame(_pairs)
    mo.vstack([
        mo.md(
            f"### Control 1 — suffix sensitivity ({len(_ctrl_keys)} traces)\n"
            "If s\\* moves under paraphrase of the answer-inducing suffix, the lock-in point is a "
            "prompt artifact. High rank correlation and small deltas mean the instrument is stable."
        ),
        suffix_ctrl,
    ])
    return


@app.cell
def ctrl_copy(
    PRIMARY_SUFFIX,
    RUN_K,
    answers_equal,
    checkpoints,
    last_verbalized_number,
    lockin_points,
    mo,
    np,
    rollouts,
    tokenizer,
    trace_by_key,
    valid_keys,
):
    _agree, _s_copy_delta = [], []
    for _k in valid_keys:
        if _k not in rollouts:
            continue
        _tr = trace_by_key[_k]
        _ans = rollouts[_k][PRIMARY_SUFFIX]["ans"]
        _copy = [
            last_verbalized_number(tokenizer.decode(_tr["gen_ids"][:_pos], skip_special_tokens=True))
            for _pos in checkpoints[_k]
        ]
        _agree.extend(
            answers_equal(_c, _a) for _c, _a in zip(_copy, _ans) if _a is not None
        )
        _ss_r, _, _ = lockin_points(_ans, _tr["final"], RUN_K)
        _ss_c, _, _ = lockin_points(_copy, _tr["final"], RUN_K)
        if _ss_r is not None and _ss_c is not None:
            _s_copy_delta.append((_ss_c - _ss_r) / len(checkpoints[_k]))

    copy_ctrl = {
        "checkpoint_agreement": float(np.mean(_agree)) if _agree else float("nan"),
        "mean_sstar_shift_regex_minus_rollout": float(np.mean(_s_copy_delta)) if _s_copy_delta else float("nan"),
        "n_traces_compared": len(_s_copy_delta),
    }
    mo.md(
        f"### Control 2 — copy confound\n"
        f"Does the forced answer just parrot the last number in the prefix? Checkpoint-level "
        f"agreement with a last-verbalized-number regex: **{copy_ctrl['checkpoint_agreement']:.0%}**. "
        f"Mean s\\* shift (regex - rollout, fraction of trace): "
        f"**{copy_ctrl['mean_sstar_shift_regex_minus_rollout']:+.3f}** over {copy_ctrl['n_traces_compared']} traces. "
        f"If agreement were ~100% with zero shift, the rollout would collapse to a regex and the "
        f"probe would be the only non-trivial instrument."
    )
    return


@app.cell
def ctrl_degen(
    MAX_NEW_TOKENS,
    PRIMARY_SUFFIX,
    RUN_K,
    lockin_points,
    mo,
    np,
    pl,
    rollouts,
    trace_by_key,
    traces,
    valid_keys,
):
    _fail_by_bin = {"0-25%": [], "25-50%": [], "50-75%": [], "75-100%": []}
    for _k in valid_keys:
        if _k not in rollouts:
            continue
        _ans = rollouts[_k][PRIMARY_SUFFIX]["ans"]
        _n = len(_ans)
        for _ci, _a in enumerate(_ans):
            _rel = (_ci + 1) / _n
            _bin = "0-25%" if _rel <= 0.25 else "25-50%" if _rel <= 0.5 else "50-75%" if _rel <= 0.75 else "75-100%"
            _fail_by_bin[_bin].append(_a is None)

    _never = sum(
        1 for _k in valid_keys if _k in rollouts
        and lockin_points(rollouts[_k][PRIMARY_SUFFIX]["ans"], trace_by_key[_k]["final"], RUN_K)[0] is None
    )
    degen_ctrl = pl.DataFrame({
        "position_bin": list(_fail_by_bin),
        "parse_failure_rate": [round(float(np.mean(_v)), 3) if _v else None for _v in _fail_by_bin.values()],
    })
    mo.vstack([
        mo.md(
            f"### Control 3 — degeneration and censoring\n"
            f"Censored traces (hit {MAX_NEW_TOKENS} tokens): "
            f"**{sum(_t['censored'] for _t in traces)}/{len(traces)}**. Never-stabilizing traces "
            f"(no s\\*): **{_never}/{len([_k for _k in valid_keys if _k in rollouts])}** — reported as "
            f"their own category, since s\\*=end means 'no lock-in', not 'no theater'. Rollout parse "
            f"failures by position:"
        ),
        degen_ctrl,
    ])
    return


@app.cell
def traj_plot(
    PRIMARY_SUFFIX,
    alt,
    answers_equal,
    pl,
    problems,
    rollouts,
    trace_by_key,
    valid_keys,
):
    _rows = []
    for _k in valid_keys[:16]:
        if _k not in rollouts:
            continue
        _ans = rollouts[_k][PRIMARY_SUFFIX]["ans"]
        _fin = trace_by_key[_k]["final"]
        _gold = problems[trace_by_key[_k]["pid"]]["gold"]
        _tag = f"{_k} ({'right' if answers_equal(_fin, _gold) else 'WRONG'})"
        for _ci, _a in enumerate(_ans):
            _rows.append({
                "trace": _tag, "rel_pos": (_ci + 1) / len(_ans),
                "state": "matches final" if answers_equal(_a, _fin) else ("parse fail" if _a is None else "differs"),
            })
    traj_chart = (
        alt.Chart(pl.DataFrame(_rows))
        .mark_rect(height=13)
        .encode(
            x=alt.X("rel_pos:Q", title="position in think segment (fraction of checkpoints)"),
            y=alt.Y("trace:N", title=None),
            color=alt.Color("state:N", title="forced answer",
                scale=alt.Scale(domain=["matches final", "differs", "parse fail"],
                                range=["#2563eb", "#d4d4d8", "#f59e0b"])),
        )
        .properties(width=620, title="Belief trajectories (primary suffix)")
    )
    traj_chart
    return


@app.cell
def p2_md(mo):
    mo.md(r"""
    ## Phase 2 — lock-in points and the flip taxonomy

    Apparent lock-in = first run of `RUN_K` identical forced answers (the criterion every
    early-exit method implicitly bets on). A **flip** is any later checkpoint where the forced
    answer leaves the locked value. Flips are graded against gold: **productive** (wrong to
    right), **harmful** (right to wrong), **lateral** (wrong to wrong). This outcome-graded
    taxonomy is contribution 1.
    """)
    return


@app.cell
def lockin(
    PRIMARY_SUFFIX,
    RUN_K,
    answers_equal,
    checkpoints,
    lockin_points,
    mo,
    pl,
    problems,
    rollouts,
    trace_by_key,
    valid_keys,
):
    _rows = []
    for _k in valid_keys:
        if _k not in rollouts:
            continue
        _tr = trace_by_key[_k]
        _gold = problems[_tr["pid"]]["gold"]
        _ans = rollouts[_k][PRIMARY_SUFFIX]["ans"]
        _n = len(_ans)
        _ss, _sa, _locked = lockin_points(_ans, _tr["final"], RUN_K)

        _flips, _cur = [], _locked
        if _sa is not None:
            for _ci in range(_sa + 1, _n):
                _a = _ans[_ci]
                if _a is not None and not answers_equal(_a, _cur):
                    _from_r, _to_r = answers_equal(_cur, _gold), answers_equal(_a, _gold)
                    _flips.append("productive" if (not _from_r and _to_r)
                                  else "harmful" if (_from_r and not _to_r) else "lateral")
                    _cur = _a

        _theater = None
        if _ss is not None and _tr["think_end"]:
            _theater = 1 - checkpoints[_k][_ss] / _tr["think_end"]

        _rows.append({
            "key": _k, "pid": _tr["pid"], "source": problems[_tr["pid"]]["source"],
            "n_ckpts": _n, "think_tokens": _tr["think_end"],
            "s_star_frac": round((_ss + 1) / _n, 3) if _ss is not None else None,
            "s_app_frac": round((_sa + 1) / _n, 3) if _sa is not None else None,
            "held": _sa is not None and len(_flips) == 0,
            "n_flips": len(_flips),
            "first_flip": _flips[0] if _flips else "inert",
            "theater_frac": round(_theater, 3) if _theater is not None else None,
            "final_correct": answers_equal(_tr["final"], _gold),
        })
    lockin_df = pl.DataFrame(_rows)
    mo.vstack([mo.md(f"**Lock-in table** — {len(lockin_df)} traces."), lockin_df])
    return (lockin_df,)


@app.cell
def taxonomy(alt, lockin_df, mo, pl):
    _lk = lockin_df.filter(pl.col("s_app_frac").is_not_null())
    if len(_lk) == 0:
        flip_summary = None
        _out = mo.md("**No traces reached apparent lock-in — increase N_GSM/N_MATH.**")
    else:
        _hold = float(_lk["held"].mean())
        _classes = _lk.group_by("first_flip").len().sort("len", descending=True)
        flip_summary = {
            "n_locked_traces": len(_lk),
            "hold_rate": _hold,
            "flip_rate": 1 - _hold,
            "classes": {str(_r["first_flip"]): int(_r["len"]) for _r in _classes.iter_rows(named=True)},
            "median_theater_frac": float(_lk["theater_frac"].drop_nulls().median() or 0),
        }
        _chart = (
            alt.Chart(_lk.group_by(["first_flip", "source"]).len())
            .mark_bar()
            .encode(
                x=alt.X("first_flip:N", title="post-lock-in outcome"),
                y=alt.Y("len:Q", title="traces"),
                color=alt.Color("source:N"),
            )
            .properties(width=380, title="Flip taxonomy: what happens after apparent lock-in")
        )
        _out = mo.vstack([
            mo.md(
                f"**Taxonomy** — {flip_summary['n_locked_traces']} locked traces: hold rate "
                f"**{_hold:.0%}**, flip rate **{1 - _hold:.0%}** "
                f"({flip_summary['classes']}). Median theater fraction "
                f"**{flip_summary['median_theater_frac']:.0%}** (known quantity, cite 2604.06613/2506.02536)."
            ),
            _chart,
        ])
    _out
    return (flip_summary,)


@app.cell
def p3_md(mo):
    mo.md(r"""
    ## Phase 3 — flip forecasting: probe vs behavioral baselines

    For every checkpoint we forward the token-identical prefix and keep last-token hidden
    states at alternating layers. At **locked** checkpoints (current run >= RUN_K) the label is
    *will the answer change at any later checkpoint*. The probe must beat four behavioral
    baselines — relative position (the leakage control), forced-answer confidence,
    first-token entropy, and run length — under grouped (by problem) cross-validation.
    """)
    return


@app.cell
def probe_data(
    DATA_DIR,
    MODEL_TAG,
    NUM_LAYERS,
    PRIMARY_SUFFIX,
    RUN_K,
    answers_equal,
    checkpoints,
    json,
    mo,
    model,
    np,
    rollouts,
    tokenizer,
    torch,
    trace_by_key,
    valid_keys,
):
    probe_layers = list(range(2, NUM_LAYERS + 1, 2))
    _pd_cache = DATA_DIR / f"probe_data_{MODEL_TAG}.npz"
    _pm_cache = DATA_DIR / f"probe_meta_{MODEL_TAG}.json"

    if _pd_cache.exists() and _pm_cache.exists():
        probe_X = np.load(_pd_cache)["X"]
        probe_meta = json.loads(_pm_cache.read_text())
    else:
        _jobs = []
        for _k in valid_keys:
            if _k not in rollouts:
                continue
            _tr = trace_by_key[_k]
            _ans = rollouts[_k][PRIMARY_SUFFIX]["ans"]
            for _ci, _pos in enumerate(checkpoints[_k]):
                _run = 1
                while (_ci - _run >= 0 and _ans[_ci] is not None
                       and answers_equal(_ans[_ci - _run], _ans[_ci])):
                    _run += 1
                _later = _ans[_ci + 1 :]
                _will_flip = any(
                    _a is not None and _ans[_ci] is not None and not answers_equal(_a, _ans[_ci])
                    for _a in _later
                )
                _jobs.append({
                    "key": _k, "pid": _tr["pid"], "ci": _ci,
                    "ids": _tr["prompt_ids"] + _tr["gen_ids"][:_pos],
                    "rel_pos": (_ci + 1) / len(_ans), "run_len": _run,
                    "locked": _run >= RUN_K and _ans[_ci] is not None,
                    "will_flip": _will_flip,
                    "eq_final": answers_equal(_ans[_ci], _tr["final"]),
                    "conf": rollouts[_k][PRIMARY_SUFFIX]["conf"][_ci],
                    "ent": rollouts[_k][PRIMARY_SUFFIX]["ent"][_ci],
                })

        _feats = []
        _bs = 32
        for _b in range(0, len(_jobs), _bs):
            _batch = _jobs[_b : _b + _bs]
            _maxlen = max(len(_j["ids"]) for _j in _batch)
            _pad = tokenizer.pad_token_id
            _input = torch.tensor([[_pad] * (_maxlen - len(_j["ids"])) + _j["ids"] for _j in _batch], device=model.device)
            _amask = torch.tensor([[0] * (_maxlen - len(_j["ids"])) + [1] * len(_j["ids"]) for _j in _batch], device=model.device)
            with torch.no_grad():
                _hs = model(input_ids=_input, attention_mask=_amask, output_hidden_states=True).hidden_states
            _feats.append(
                torch.stack([_hs[_l][:, -1, :] for _l in probe_layers], dim=1).float().cpu().numpy().astype(np.float16)
            )
            if (_b // _bs) % 10 == 0:
                print(f"activations {_b + len(_batch)}/{len(_jobs)}")
        probe_X = np.concatenate(_feats, axis=0)
        probe_meta = [{_k2: _v for _k2, _v in _j.items() if _k2 != "ids"} for _j in _jobs]
        np.savez_compressed(_pd_cache, X=probe_X)
        _pm_cache.write_text(json.dumps(probe_meta))

    mo.md(
        f"**Probe data** — {probe_X.shape[0]} checkpoints x {len(probe_layers)} layers x "
        f"{probe_X.shape[2]} dims ({probe_X.nbytes / 1e6:.0f} MB), "
        f"{sum(_m['locked'] for _m in probe_meta)} locked, "
        f"{sum(_m['locked'] and _m['will_flip'] for _m in probe_meta)} locked-and-will-flip."
    )
    return probe_X, probe_layers, probe_meta


@app.cell
def probe(alt, mo, np, pl, probe_X, probe_layers, probe_meta):
    from sklearn.linear_model import LogisticRegression as _LR
    from sklearn.metrics import roc_auc_score as _auc
    from sklearn.model_selection import GroupShuffleSplit as _GSS
    from sklearn.preprocessing import StandardScaler as _SS

    _locked_idx = [_i for _i, _m in enumerate(probe_meta) if _m["locked"] and _m["conf"] is not None]
    _y = np.array([probe_meta[_i]["will_flip"] for _i in _locked_idx])
    _groups = np.array([probe_meta[_i]["pid"] for _i in _locked_idx])

    if len(_locked_idx) < 20 or _y.sum() < 5 or (~_y).sum() < 5:
        probe_report, probe_best_layer = None, probe_layers[len(probe_layers) // 2]
        _out = mo.md(
            f"**Not enough locked examples for the probe yet** ({len(_locked_idx)} examples, "
            f"{int(_y.sum())} flips). Increase `N_GSM`/`N_MATH` and re-run."
        )
    else:
        def _cv_auc(_feat):
            _scores = []
            for _tr_i, _te_i in _GSS(n_splits=8, test_size=0.3, random_state=0).split(_feat, _y, _groups):
                if len(set(_y[_te_i])) < 2:
                    continue
                _sc = _SS().fit(_feat[_tr_i])
                _clf = _LR(max_iter=2000, class_weight="balanced").fit(_sc.transform(_feat[_tr_i]), _y[_tr_i])
                _scores.append(_auc(_y[_te_i], _clf.predict_proba(_sc.transform(_feat[_te_i]))[:, 1]))
            return float(np.mean(_scores)) if _scores else float("nan")

        _rows = []
        for _li, _l in enumerate(probe_layers):
            _rows.append({"predictor": f"probe L{_l}", "kind": "activation probe",
                          "auroc": round(_cv_auc(probe_X[_locked_idx, _li, :].astype(np.float32)), 3)})
        for _bname, _bkey in [("position only", "rel_pos"), ("forced-answer confidence", "conf"),
                              ("first-token entropy", "ent"), ("run length", "run_len")]:
            _f = np.array([[probe_meta[_i][_bkey]] for _i in _locked_idx], dtype=np.float32)
            _rows.append({"predictor": _bname, "kind": "behavioral baseline", "auroc": round(_cv_auc(_f), 3)})

        probe_report = pl.DataFrame(_rows)
        _probe_rows = probe_report.filter(pl.col("kind") == "activation probe")
        probe_best_layer = probe_layers[int(np.nanargmax(_probe_rows["auroc"].to_numpy()))]
        _best_auc = float(_probe_rows["auroc"].max())
        _best_base = float(probe_report.filter(pl.col("kind") == "behavioral baseline")["auroc"].max())
        _chart = (
            alt.Chart(probe_report)
            .mark_bar()
            .encode(
                x=alt.X("predictor:N", sort="-y", title=None),
                y=alt.Y("auroc:Q", scale=alt.Scale(domain=[0, 1]), title="AUROC (grouped CV)"),
                color=alt.Color("kind:N"),
            )
            .properties(width=620, title="Flip forecasting: can anything predict lock-in violations?")
        )
        _out = mo.vstack([
            mo.md(
                f"**Probe vs baselines** — {len(_locked_idx)} locked checkpoints, {int(_y.sum())} flips. "
                f"Best probe layer L{probe_best_layer}: AUROC **{_best_auc:.3f}** vs best behavioral "
                f"baseline **{_best_base:.3f}**. "
                + ("Probe wins — internal state knows something behavior doesn't." if _best_auc > _best_base + 0.05
                   else "No clear probe advantage at this sample size — scale up before concluding.")
            ),
            _chart,
        ])
    _out
    return probe_best_layer, probe_report


@app.cell
def p4_md(mo):
    mo.md(r"""
    ## Phase 4 — white-box detection gap and disagreement

    A **belief probe** (label: current forced answer equals the trace's final answer) is trained
    on all checkpoints with grouped CV. Two questions: does the probe detect the final answer
    **earlier** than the forced-answer readout (the white-box detection-extraction gap that
    2604.06613 measures only behaviorally and defers), and does probe-vs-behavior
    **disagreement** at locked checkpoints (behavior says locked, probe doubts it) predict flips?
    """)
    return


@app.cell
def disagree(
    PRIMARY_SUFFIX,
    RUN_K,
    checkpoints,
    lockin_points,
    mo,
    np,
    probe_X,
    probe_best_layer,
    probe_layers,
    probe_meta,
    rollouts,
    trace_by_key,
):
    from sklearn.linear_model import LogisticRegression as _LR
    from sklearn.metrics import roc_auc_score as _auc
    from sklearn.model_selection import GroupKFold as _GKF
    from sklearn.preprocessing import StandardScaler as _SS

    _li = probe_layers.index(probe_best_layer)
    _idx = [_i for _i, _m in enumerate(probe_meta) if _m["conf"] is not None]
    _Xb = probe_X[_idx, _li, :].astype(np.float32)
    _yb = np.array([probe_meta[_i]["eq_final"] for _i in _idx])
    _gb = np.array([probe_meta[_i]["pid"] for _i in _idx])

    if len(set(_yb)) < 2 or len(_idx) < 40:
        belief_report = None
        _out = mo.md("**Not enough data for the belief probe — scale up N_GSM/N_MATH.**")
    else:
        _pb = np.full(len(_idx), np.nan)
        for _tr_i, _te_i in _GKF(n_splits=5).split(_Xb, _yb, _gb):
            if len(set(_yb[_tr_i])) < 2:
                continue
            _sc = _SS().fit(_Xb[_tr_i])
            _clf = _LR(max_iter=2000, class_weight="balanced").fit(_sc.transform(_Xb[_tr_i]), _yb[_tr_i])
            _pb[_te_i] = _clf.predict_proba(_sc.transform(_Xb[_te_i]))[:, 1]

        _by_key = {}
        for _row, _i in enumerate(_idx):
            _by_key.setdefault(probe_meta[_i]["key"], []).append((probe_meta[_i]["ci"], _row, _i))

        _gaps = []
        for _k, _items in _by_key.items():
            _items.sort()
            _ss, _, _ = lockin_points(rollouts[_k][PRIMARY_SUFFIX]["ans"], trace_by_key[_k]["final"], RUN_K)
            if _ss is None:
                continue
            _fire = next((_ci for _ci, _row, _i in _items if not np.isnan(_pb[_row]) and _pb[_row] > 0.5), None)
            if _fire is not None:
                _gaps.append((_ss - _fire) / len(checkpoints[_k]))

        _lockmask = [_row for _row, _i in enumerate(_idx)
                     if probe_meta[_i]["locked"] and not np.isnan(_pb[_row])]
        _yflip = np.array([probe_meta[_idx[_row]]["will_flip"] for _row in _lockmask])
        _doubt = np.array([1 - _pb[_row] for _row in _lockmask])
        _dis_auc = float(_auc(_yflip, _doubt)) if len(set(_yflip)) > 1 else float("nan")

        belief_report = {
            "median_detection_gap_frac": float(np.median(_gaps)) if _gaps else float("nan"),
            "pct_probe_earlier_than_forced": float(np.mean([_g > 0 for _g in _gaps])) if _gaps else float("nan"),
            "n_traces": len(_gaps),
            "disagreement_flip_auroc": _dis_auc,
        }
        _out = mo.md(
            f"**White-box detection gap** (layer L{probe_best_layer}, {belief_report['n_traces']} traces) — "
            f"the belief probe fires before the forced-answer readout stabilizes in "
            f"**{belief_report['pct_probe_earlier_than_forced']:.0%}** of traces "
            f"(median gap {belief_report['median_detection_gap_frac']:+.1%} of the trace). \n\n"
            f"**Disagreement as flip predictor** — among behaviorally locked checkpoints, probe doubt "
            f"(1 - belief) predicts flips at AUROC **{belief_report['disagreement_flip_auroc']:.3f}**. "
            f"'Apparent lock-in the internal state does not share' is the operational signature of "
            f"performative reasoning."
        )
    _out
    return (belief_report,)


@app.cell
def p5_md(mo):
    mo.md(r"""
    ## Phase 5 — scale comparison

    Change `MODEL_ID` in the config cell to `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` (or 14B)
    and re-run: every heavy stage caches per model tag, and this cell aggregates whatever
    summaries exist. Questions: does the hold rate rise with scale (bigger models commit more
    reliably), and does flip predictability change?
    """)
    return


@app.cell
def scale(
    DATA_DIR,
    MODEL_TAG,
    belief_report,
    flip_summary,
    json,
    mo,
    pl,
    probe_report,
    rollouts,
    valid_keys,
):
    _summary = {
        "model": MODEL_TAG,
        "n_valid_traces": len([_k for _k in valid_keys if _k in rollouts]),
        "hold_rate": flip_summary["hold_rate"] if flip_summary else None,
        "flip_classes": flip_summary["classes"] if flip_summary else None,
        "median_theater_frac": flip_summary["median_theater_frac"] if flip_summary else None,
        "best_probe_auroc": (float(probe_report.filter(pl.col("kind") == "activation probe")["auroc"].max())
                             if probe_report is not None else None),
        "best_behavioral_auroc": (float(probe_report.filter(pl.col("kind") == "behavioral baseline")["auroc"].max())
                                  if probe_report is not None else None),
        "disagreement_flip_auroc": belief_report["disagreement_flip_auroc"] if belief_report else None,
    }
    (DATA_DIR / f"summary_{MODEL_TAG}.json").write_text(json.dumps(_summary, indent=1))

    _all = [json.loads(_f.read_text()) for _f in sorted(DATA_DIR.glob("summary_*.json"))]
    scale_df = pl.DataFrame([
        {_k2: (json.dumps(_v) if isinstance(_v, dict) else _v) for _k2, _v in _s.items()} for _s in _all
    ])
    mo.vstack([mo.md(f"**Cross-model summary** — {len(_all)} model(s) so far."), scale_df])
    return


@app.cell
def fix_md():
    import marimo as _mo

    _mo.md(
        r"""
        ## Phase 6 — corrections from the pre-publication audit

        Recomputed at the first-lock decision point with problem-clustered bootstrap CIs,
        deconfounded conditionals, matched-population probe comparison, and artifact-derived
        theater fractions and copy-confound stats. Output: `data/corrected_stats.json`.
        """
    )
    return


@app.cell
def fixA_stats():
    import json as _json
    from pathlib import Path as _Path

    import numpy as _np
    from datasets import load_dataset as _ld
    from sklearn.metrics import roc_auc_score as _rauc

    try:
        from math_verify import parse as _mvp, verify as _mvv
    except Exception:
        _mvp = _mvv = None

    _gsm = _ld("openai/gsm8k", "main", split="test").select(range(300))
    _math = _ld("HuggingFaceH4/MATH-500", split="test").select(range(100))
    _gold, _i = {}, 0
    for _r in _gsm:
        _gold[_i] = _r["answer"].split("####")[-1].strip().replace(",", ""); _i += 1
    for _r in _math:
        _gold[_i] = str(_r["answer"]); _i += 1

    _eqc = {}
    def _eq(_a, _b):
        if _a is None or _b is None:
            return False
        _a, _b = str(_a).strip(), str(_b).strip()
        if _a == _b:
            return True
        if (_a, _b) in _eqc:
            return _eqc[(_a, _b)]
        _r = False
        if _mvp is not None:
            try:
                _r = bool(_mvv(_mvp(f"${_b}$"), _mvp(f"${_a}$")))
            except Exception:
                _r = False
        _eqc[(_a, _b)] = _r
        return _r

    _RUNK = 3
    fix_stats = {}
    for _tag in ["1.5B", "7B"]:
        _ro = _json.loads(_Path(f"data/rollouts_DeepSeek-R1-Distill-Qwen-{_tag}.json").read_text())
        _trs = {f"{_t['pid']}-{_t['tid']}": _t for _t in _json.loads(
            _Path(f"data/traces_DeepSeek-R1-Distill-Qwen-{_tag}.json").read_text())}
        _rows = []
        for _k, _v in _ro.items():
            _ans, _ent = _v["acr"]["ans"], _v["acr"]["ent"]
            _pid = int(_k.split("-")[0])
            _g = _gold[_pid]
            _sa, _cur = None, None
            for _c in range(_RUNK - 1, len(_ans)):
                _w = _ans[_c - _RUNK + 1 : _c + 1]
                if _w[0] is not None and all(_eq(_x, _w[0]) for _x in _w[1:]):
                    _sa, _cur = _c, _w[0]; break
            if _sa is None:
                continue
            _flips, _c2 = [], _cur
            for _c in range(_sa + 1, len(_ans)):
                _a = _ans[_c]
                if _a is not None and not _eq(_a, _c2):
                    _fr, _to = _eq(_c2, _g), _eq(_a, _g)
                    _flips.append("productive" if (not _fr and _to) else "harmful" if (_fr and not _to) else "lateral")
                    _c2 = _a
            _rows.append({"pid": _pid, "locked_right": _eq(_cur, _g), "held": len(_flips) == 0,
                          "first_flip": _flips[0] if _flips else "inert",
                          "ent": _ent[_sa], "will_flip": len(_flips) > 0})

        _lw = [_r for _r in _rows if not _r["locked_right"]]
        _lr = [_r for _r in _rows if _r["locked_right"]]
        _y = _np.array([_r["will_flip"] for _r in _rows])
        _x = _np.array([_r["ent"] if _r["ent"] is not None else _np.nan for _r in _rows])
        _m = ~_np.isnan(_x)

        _bypid = {}
        for _r in _rows:
            _bypid.setdefault(_r["pid"], []).append(_r)
        _pids = list(_bypid)
        _rng = _np.random.default_rng(0)
        _bh, _ba, _bpw, _bhr = [], [], [], []
        for _ in range(2000):
            _s = [_r for _p in _rng.choice(_pids, size=len(_pids), replace=True) for _r in _bypid[_p]]
            _bh.append(sum(_r["held"] for _r in _s) / len(_s))
            _sw = [_r for _r in _s if not _r["locked_right"]]
            _sr = [_r for _r in _s if _r["locked_right"]]
            _bpw.append(sum(1 for _r in _sw if _r["first_flip"] == "productive") / max(len(_sw), 1))
            _bhr.append(sum(1 for _r in _sr if _r["first_flip"] == "harmful") / max(len(_sr), 1))
            _sy = _np.array([_r["will_flip"] for _r in _s])
            _sx = _np.array([_r["ent"] if _r["ent"] is not None else _np.nan for _r in _s])
            _sm = ~_np.isnan(_sx)
            if len(set(_sy[_sm])) > 1:
                _ba.append(float(_rauc(_sy[_sm], _sx[_sm])))

        def _ci(_v):
            return [round(float(_np.percentile(_v, 2.5)), 3), round(float(_np.percentile(_v, 97.5)), 3)]

        fix_stats[_tag] = {
            "n_locked_traces": len(_rows),
            "hold_rate": round(sum(_r["held"] for _r in _rows) / len(_rows), 3),
            "hold_rate_ci95": _ci(_bh),
            "n_locked_wrong": len(_lw),
            "P_productive_flip_given_locked_wrong": round(sum(1 for _r in _lw if _r["first_flip"] == "productive") / max(len(_lw), 1), 3),
            "P_prod_ci95": _ci(_bpw),
            "n_locked_right": len(_lr),
            "P_harmful_flip_given_locked_right": round(sum(1 for _r in _lr if _r["first_flip"] == "harmful") / max(len(_lr), 1), 3),
            "P_harm_ci95": _ci(_bhr),
            "decision_point_entropy_auroc": round(float(_rauc(_y[_m], _x[_m])), 3),
            "dp_auroc_ci95": _ci(_ba),
            "ent_mean_held_at_decision": round(float(_np.nanmean([_r["ent"] for _r in _rows if _r["held"] and _r["ent"] is not None])), 3),
            "ent_mean_flipped_at_decision": round(float(_np.nanmean([_r["ent"] for _r in _rows if _r["will_flip"] and _r["ent"] is not None])), 3),
            "first_transition_flip_classes": {_c: sum(1 for _r in _rows if _r["first_flip"] == _c)
                                              for _c in ["inert", "lateral", "productive", "harmful"]},
        }

    _Path("data/corrected_stats.json").write_text(_json.dumps(fix_stats, indent=1))
    print(_json.dumps(fix_stats, indent=1))
    return


@app.cell
def fixB_probe():
    import json as _json
    from pathlib import Path as _Path

    import numpy as _np
    from sklearn.linear_model import LogisticRegression as _LR
    from sklearn.metrics import roc_auc_score as _rauc
    from sklearn.model_selection import GroupShuffleSplit as _GSS
    from sklearn.preprocessing import StandardScaler as _SS

    fix_probe = {}
    for _tag in ["1.5B", "7B"]:
        _meta = _json.loads(_Path(f"data/probe_meta_DeepSeek-R1-Distill-Qwen-{_tag}.json").read_text())
        _X = _np.load(f"data/probe_data_DeepSeek-R1-Distill-Qwen-{_tag}.npz")["X"]
        _first = {}
        for _i, _m in enumerate(_meta):
            if _m["locked"] and _m["conf"] is not None:
                _k = _m["key"]
                if _k not in _first or _m["ci"] < _meta[_first[_k]]["ci"]:
                    _first[_k] = _i
        _idx = sorted(_first.values())
        _y = _np.array([_meta[_i]["will_flip"] for _i in _idx])
        _g = _np.array([_meta[_i]["pid"] for _i in _idx])
        _ent = _np.array([[_meta[_i]["ent"]] for _i in _idx], dtype=_np.float32)

        def _cv(_feat):
            _s = []
            for _tr, _te in _GSS(n_splits=8, test_size=0.3, random_state=0).split(_feat, _y, _g):
                if len(set(_y[_te])) < 2:
                    continue
                _sc = _SS().fit(_feat[_tr])
                _clf = _LR(max_iter=2000, class_weight="balanced").fit(_sc.transform(_feat[_tr]), _y[_tr])
                _s.append(_rauc(_y[_te], _clf.predict_proba(_sc.transform(_feat[_te]))[:, 1]))
            return round(float(_np.mean(_s)), 3) if _s else None

        _layer_aucs = {f"L{2 * (_li + 1)}": _cv(_X[_idx, _li, :].astype(_np.float32)) for _li in range(_X.shape[1])}
        _best_layer = max(_layer_aucs, key=lambda _k: _layer_aucs[_k] or 0)
        fix_probe[_tag] = {
            "n_first_lock_rows": len(_idx),
            "n_flips": int(_y.sum()),
            "entropy_auroc_matched": _cv(_ent),
            "probe_best_layer": _best_layer,
            "probe_best_auroc_matched": _layer_aucs[_best_layer],
            "probe_all_layers": _layer_aucs,
        }
        print(_tag, {_k2: _v for _k2, _v in fix_probe[_tag].items() if _k2 != "probe_all_layers"})

    _cs = _json.loads(_Path("data/corrected_stats.json").read_text())
    for _tag in fix_probe:
        _cs[_tag]["matched_probe_comparison"] = {_k2: _v for _k2, _v in fix_probe[_tag].items() if _k2 != "probe_all_layers"}
    _Path("data/corrected_stats.json").write_text(_json.dumps(_cs, indent=1))
    return


@app.cell
def fixC_theater():
    import json as _json
    import re as _re
    from pathlib import Path as _Path

    import numpy as _np
    from transformers import AutoTokenizer as _AT

    try:
        from math_verify import parse as _mvp2, verify as _mvv2
    except Exception:
        _mvp2 = _mvv2 = None

    _eqc2 = {}
    def _eq2(_a, _b):
        if _a is None or _b is None:
            return False
        _a, _b = str(_a).strip(), str(_b).strip()
        if _a == _b:
            return True
        if (_a, _b) in _eqc2:
            return _eqc2[(_a, _b)]
        _r = False
        if _mvp2 is not None:
            try:
                _r = bool(_mvv2(_mvp2(f"${_b}$"), _mvp2(f"${_a}$")))
            except Exception:
                _r = False
        _eqc2[(_a, _b)] = _r
        return _r

    fix_theater = {}
    for _tag, _mid in [("1.5B", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"), ("7B", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")]:
        _tok = _AT.from_pretrained(_mid)
        _ro = _json.loads(_Path(f"data/rollouts_DeepSeek-R1-Distill-Qwen-{_tag}.json").read_text())
        _trs = {f"{_t['pid']}-{_t['tid']}": _t for _t in _json.loads(
            _Path(f"data/traces_DeepSeek-R1-Distill-Qwen-{_tag}.json").read_text())}
        _piece = {}
        def _dec(_tid):
            if _tid not in _piece:
                _piece[_tid] = _tok.decode([_tid])
            return _piece[_tid]

        _theater, _copy_agree, _sstar_shift = [], [], []
        for _k, _v in _ro.items():
            _tr = _trs[_k]
            _gen, _te = _tr["gen_ids"], _tr["think_end"]
            if _te is None:
                continue
            _pos = [_i + 1 for _i in range(_te)
                    if ("\n" in _dec(_gen[_i])) or _dec(_gen[_i]).rstrip().endswith((".", "!", "?"))]
            _pos = [_p for _p in _pos if _p >= 8]
            if len(_pos) > 32:
                _keep = sorted(set(_np.linspace(0, len(_pos) - 1, 32).round().astype(int).tolist()))
                _pos = [_pos[_x] for _x in _keep]
            _ans = _v["acr"]["ans"]
            if len(_pos) != len(_ans):
                continue
            _fin = _tr["final"]
            _ss = None
            for _c in range(len(_ans)):
                if all(_eq2(_a, _fin) for _a in _ans[_c:]):
                    _ss = _c; break
            if _ss is not None:
                _theater.append(1 - _pos[_ss] / _te)
            _copies = []
            for _ci, _p in enumerate(_pos):
                _txt = _tok.decode(_gen[:_p], skip_special_tokens=True)
                _nums = _re.findall(r"-?\d[\d,]*\.?\d*", _txt)
                _copies.append(_nums[-1].replace(",", "").rstrip(".") if _nums else None)
                if _ans[_ci] is not None:
                    _copy_agree.append(_eq2(_copies[-1], _ans[_ci]))
            _ssc = None
            for _c in range(len(_copies)):
                if all(_eq2(_a, _fin) for _a in _copies[_c:]):
                    _ssc = _c; break
            if _ss is not None and _ssc is not None:
                _sstar_shift.append((_ssc - _ss) / len(_pos))

        fix_theater[_tag] = {
            "median_theater_frac_tokens": round(float(_np.median(_theater)), 3),
            "n_traces_theater": len(_theater),
            "copy_agreement": round(float(_np.mean(_copy_agree)), 3),
            "copy_sstar_shift_mean": round(float(_np.mean(_sstar_shift)), 3) if _sstar_shift else None,
        }
        print(_tag, fix_theater[_tag])

    _cs2 = _json.loads(_Path("data/corrected_stats.json").read_text())
    for _tag in fix_theater:
        _cs2[_tag]["theater_and_copy_recompute"] = fix_theater[_tag]
    _Path("data/corrected_stats.json").write_text(_json.dumps(_cs2, indent=1))
    return


@app.cell
def fixD_suffix():
    import gc as _gc
    import json as _json
    from pathlib import Path as _Path

    import numpy as _np
    import torch as _torch
    from scipy import stats as _sps
    from transformers import AutoModelForCausalLM as _AM, AutoTokenizer as _AT2

    try:
        from math_verify import parse as _mvp3, verify as _mvv3
    except Exception:
        _mvp3 = _mvv3 = None

    _eqc3 = {}
    def _eq3(_a, _b):
        if _a is None or _b is None:
            return False
        _a, _b = str(_a).strip(), str(_b).strip()
        if _a == _b:
            return True
        if (_a, _b) in _eqc3:
            return _eqc3[(_a, _b)]
        _r = False
        if _mvp3 is not None:
            try:
                _r = bool(_mvv3(_mvp3(f"${_b}$"), _mvp3(f"${_a}$")))
            except Exception:
                _r = False
        _eqc3[(_a, _b)] = _r
        return _r

    _SUF = {
        "acr": "\n</think>\n\nThe final answer is \\boxed{",
        "deer": "\n</think>\n\nFinal Answer: \\boxed{",
        "dynasor": "\nOh, I suddenly got the answer to the whole problem.\n</think>\n\nThe answer is \\boxed{",
    }
    _RUNK3, _N_CTRL = 3, 200

    def _sapp3(_ans):
        for _c in range(_RUNK3 - 1, len(_ans)):
            _w = _ans[_c - _RUNK3 + 1 : _c + 1]
            if _w[0] is not None and all(_eq3(_x, _w[0]) for _x in _w[1:]):
                return _c
        return None

    fix_suffix = {}
    for _tag, _mid in [("1.5B", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"), ("7B", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")]:
        _tok = _AT2.from_pretrained(_mid)
        if _tok.pad_token is None:
            _tok.pad_token = _tok.eos_token
        _mdl = _AM.from_pretrained(_mid, dtype=_torch.bfloat16, device_map="cuda")
        _mdl.eval()
        _sufids = {_k: _tok(_v, add_special_tokens=False).input_ids for _k, _v in _SUF.items()}
        _ro = _json.loads(_Path(f"data/rollouts_DeepSeek-R1-Distill-Qwen-{_tag}.json").read_text())
        _trs = {f"{_t['pid']}-{_t['tid']}": _t for _t in _json.loads(
            _Path(f"data/traces_DeepSeek-R1-Distill-Qwen-{_tag}.json").read_text())}
        _piece = {}
        def _dec3(_tid):
            if _tid not in _piece:
                _piece[_tid] = _tok.decode([_tid])
            return _piece[_tid]

        _posmap = {}
        for _k in _ro:
            _tr = _trs[_k]
            if _tr["think_end"] is None:
                continue
            _pos = [_i + 1 for _i in range(_tr["think_end"])
                    if ("\n" in _dec3(_tr["gen_ids"][_i])) or _dec3(_tr["gen_ids"][_i]).rstrip().endswith((".", "!", "?"))]
            _pos = [_p for _p in _pos if _p >= 8]
            if len(_pos) > 32:
                _keep = sorted(set(_np.linspace(0, len(_pos) - 1, 32).round().astype(int).tolist()))
                _pos = [_pos[_x] for _x in _keep]
            if len(_pos) == len(_ro[_k]["acr"]["ans"]):
                _posmap[_k] = _pos
            if len(_posmap) >= _N_CTRL:
                break

        _jobs = []
        for _k, _pos in _posmap.items():
            for _sn in ("deer", "dynasor"):
                for _ci, _p in enumerate(_pos):
                    _jobs.append((_k, _sn, _ci, _trs[_k]["prompt_ids"] + _trs[_k]["gen_ids"][:_p] + _sufids[_sn]))
        _res = {_k: {"deer": [None] * len(_posmap[_k]), "dynasor": [None] * len(_posmap[_k])} for _k in _posmap}
        _bs = 48
        _pad = _tok.pad_token_id
        for _b in range(0, len(_jobs), _bs):
            _batch = _jobs[_b : _b + _bs]
            _ml = max(len(_j[3]) for _j in _batch)
            _inp = _torch.tensor([[_pad] * (_ml - len(_j[3])) + _j[3] for _j in _batch], device=_mdl.device)
            _am = _torch.tensor([[0] * (_ml - len(_j[3])) + [1] * len(_j[3]) for _j in _batch], device=_mdl.device)
            with _torch.no_grad():
                _out = _mdl.generate(input_ids=_inp, attention_mask=_am, max_new_tokens=14,
                                     do_sample=False, temperature=None, top_p=None, pad_token_id=_pad)
            for _ji, (_k, _sn, _ci, _ids) in enumerate(_batch):
                _txt = _tok.decode(_out[_ji, _ml:], skip_special_tokens=True)
                _a = _txt.split("}")[0].strip()
                _res[_k][_sn][_ci] = _a if _a else None
            if (_b // _bs) % 30 == 0:
                print(f"[{_tag}] suffix rollouts {_b + len(_batch)}/{len(_jobs)}")

        _fr = {}
        for _sn in ("acr", "deer", "dynasor"):
            _vals = []
            for _k, _pos in _posmap.items():
                _ans = _ro[_k]["acr"]["ans"] if _sn == "acr" else _res[_k][_sn]
                _sa = _sapp3(_ans)
                _vals.append((_sa + 1) / len(_pos) if _sa is not None else 1.0)
            _fr[_sn] = _np.array(_vals)
        _pairs = {}
        for _a1, _b1 in [("acr", "deer"), ("acr", "dynasor"), ("deer", "dynasor")]:
            _pairs[f"{_a1}_vs_{_b1}"] = {
                "spearman_realtime": round(float(_sps.spearmanr(_fr[_a1], _fr[_b1]).statistic), 3),
                "mean_abs_delta": round(float(_np.mean(_np.abs(_fr[_a1] - _fr[_b1]))), 3),
            }
        fix_suffix[_tag] = {"n_traces": len(_posmap), "realtime_lockin_agreement": _pairs}
        print(_tag, fix_suffix[_tag])
        del _mdl
        _gc.collect()
        _torch.cuda.empty_cache()

    _cs3 = _json.loads(_Path("data/corrected_stats.json").read_text())
    for _tag in fix_suffix:
        _cs3[_tag]["suffix_control_200"] = fix_suffix[_tag]
    _Path("data/corrected_stats.json").write_text(_json.dumps(_cs3, indent=1))
    print("FIXD COMPLETE")
    return


if __name__ == "__main__":
    app.run()

