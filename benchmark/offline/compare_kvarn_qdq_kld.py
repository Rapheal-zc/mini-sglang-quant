from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

os.environ.setdefault("MINISGL_DISABLE_OVERLAP_SCHEDULING", "1")

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

import torch

from minisgl.core import SamplingParams
from minisgl.kvcache.kvarn_qdq import build_hadamard, validate_kvarn_qdq_config
from minisgl.llm import LLM


EPS = 1e-12

AIME_QUERY_TEMPLATE = """Solve the following AIME-style math problem.

Think carefully, but keep the solution controlled:
- Prefer structural arguments over long brute-force enumeration.
- Do not repeat the same sentence, definition, or computation.
- If an approach becomes repetitive, abandon it and use a different approach.
- If you are running out of useful progress, make the best supported conclusion and finish.
- The final answer is an integer from 0 to 999.
- End with exactly one final line in the form: Answer: N

{question}"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare mini-sglang store-side KVarN QDQ against full precision with top-k KLD."
    )
    parser.add_argument("--model", default="/nvme_data/hf_models/Qwen/Qwen3-8B")
    parser.add_argument(
        "--dataset-type",
        default="auto",
        choices=["auto", "wikitext", "aime-jsonl"],
        help="Input builder to use. auto selects aime-jsonl for local .jsonl files.",
    )
    parser.add_argument("--dataset", default="Salesforce/wikitext")
    parser.add_argument("--dataset-config", default="wikitext-2-raw-v1")
    parser.add_argument("--split", default="test")
    parser.add_argument("--eval-samples", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--decode-steps", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--kvarn-qdq-mode", default="hadamard", choices=["raw", "hadamard"])
    parser.add_argument("--kvarn-qdq-bits", type=int, default=4)
    parser.add_argument("--kvarn-qdq-group-size", type=int, default=128)
    parser.add_argument(
        "--prefill-chunk-size",
        type=int,
        default=256,
        help="Set mini-sglang max_extend_tokens. Use 0 for the default full-prefill budget.",
    )
    parser.add_argument("--reference-cache-dir", default="kld_reference_cache_minisgl")
    parser.add_argument("--rebuild-reference-cache", action="store_true")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--page-size", type=int, default=1)
    parser.add_argument("--num-pages", type=int, default=None)
    parser.add_argument("--max-running-req", type=int, default=1)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--memory-ratio", type=float, default=0.9)
    parser.add_argument("--attention-backend", default="auto")
    parser.add_argument(
        "--cuda-graph-max-bs",
        type=int,
        default=32,
        help="Enable decode CUDA graph capture up to this batch size. Use 0 to disable.",
    )
    parser.add_argument(
        "--thinking",
        default="none",
        choices=["none", "on", "off"],
        help="Pass enable_thinking to tokenizer.apply_chat_template when supported.",
    )
    return parser.parse_args()


def _torch_dtype(name: str) -> torch.dtype:
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float32":
        return torch.float32
    raise ValueError(f"unknown dtype: {name}")


def _path_fingerprint(path: str) -> dict[str, Any] | None:
    root = Path(path)
    if not root.exists():
        return None

    names = [
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "generation_config.json",
    ]
    fingerprint: dict[str, Any] = {"path": str(root.resolve()), "files": {}}
    for name in names:
        file_path = root / name
        if file_path.exists():
            stat = file_path.stat()
            fingerprint["files"][name] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return fingerprint


def reference_cache_path(args: argparse.Namespace) -> tuple[Path, dict[str, Any]] | None:
    if not args.reference_cache_dir:
        return None

    key = {
        "version": 1,
        "model": args.model,
        "model_fingerprint": _path_fingerprint(args.model),
        "dataset_type": resolve_dataset_type(args),
        "dataset": args.dataset,
        "dataset_config": args.dataset_config,
        "split": args.split,
        "eval_samples": args.eval_samples,
        "seq_len": args.seq_len,
        "seed": args.seed,
        "decode_steps": args.decode_steps,
        "top_k": args.top_k,
        "prefill_chunk_size": args.prefill_chunk_size,
        "dtype": args.dtype,
        "page_size": args.page_size,
        "max_seq_len": args.max_seq_len,
        "cuda_graph_max_bs": args.cuda_graph_max_bs,
        "thinking": args.thinking,
    }
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return Path(args.reference_cache_dir) / f"refs_{digest}.pt", key


def save_reference_cache(
    cache_path: Path | None,
    cache_key: dict[str, Any] | None,
    references: list[dict[str, torch.Tensor]],
    complete: bool,
) -> None:
    if cache_path is None:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    torch.save({"key": cache_key, "references": references, "complete": complete}, tmp_path)
    tmp_path.replace(cache_path)
    state = "complete" if complete else "partial"
    print(f"saved {state} reference cache: {cache_path}", flush=True)


def build_wikitext_inputs(tokenizer: Any, args: argparse.Namespace) -> list[list[int]]:
    from datasets import load_dataset

    dataset = load_dataset(args.dataset, args.dataset_config, split=args.split)
    text = "\n\n".join(x for x in dataset["text"] if len(x.strip()) > 0)
    token_ids = tokenizer(text, return_tensors="pt").input_ids[0].to(torch.int64)

    if token_ids.numel() <= args.seq_len:
        raise ValueError("eval text is shorter than --seq-len")

    generator = torch.Generator().manual_seed(args.seed)
    max_start = token_ids.numel() - args.seq_len - 1
    inputs = []
    for _ in range(args.eval_samples):
        start = torch.randint(0, max_start, (1,), generator=generator).item()
        inputs.append(token_ids[start : start + args.seq_len].tolist())
    return inputs


def resolve_dataset_type(args: argparse.Namespace) -> str:
    if args.dataset_type != "auto":
        return args.dataset_type
    if args.dataset.endswith(".jsonl") or args.dataset.endswith(".jsonl.gz"):
        return "aime-jsonl"
    return "wikitext"


def _first_present(row: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return row[key]
    return ""


def _open_text(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")


def tokenize_chat_prompt(tokenizer: Any, prompt: str, args: argparse.Namespace) -> list[int]:
    messages = [{"role": "user", "content": prompt}]
    if hasattr(tokenizer, "apply_chat_template"):
        kwargs: dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": True,
            "return_tensors": "pt",
        }
        if args.thinking != "none":
            kwargs["enable_thinking"] = args.thinking == "on"
        try:
            token_ids = tokenizer.apply_chat_template(messages, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            token_ids = tokenizer.apply_chat_template(messages, **kwargs)
        if isinstance(token_ids, dict):
            token_ids = token_ids["input_ids"]
        return token_ids[0].to(torch.int64).tolist()

    return tokenizer(prompt, return_tensors="pt").input_ids[0].to(torch.int64).tolist()


def build_aime_jsonl_inputs(tokenizer: Any, args: argparse.Namespace) -> list[list[int]]:
    inputs: list[list[int]] = []
    with _open_text(args.dataset) as f:
        for line_no, line in enumerate(f, start=1):
            if args.eval_samples > 0 and len(inputs) >= args.eval_samples:
                break
            if not line.strip():
                continue
            row = json.loads(line)
            question = str(
                _first_present(row, ("Question", "question", "Problem", "problem", "prompt"))
            ).strip()
            if not question:
                raise ValueError(f"AIME JSONL row {line_no} is missing a question/problem field")
            prompt = AIME_QUERY_TEMPLATE.format(question=question)
            inputs.append(tokenize_chat_prompt(tokenizer, prompt, args))

    if not inputs:
        raise ValueError(f"No AIME prompts loaded from {args.dataset}")
    return inputs


def build_inputs(tokenizer: Any, args: argparse.Namespace) -> list[list[int]]:
    dataset_type = resolve_dataset_type(args)
    if dataset_type == "wikitext":
        return build_wikitext_inputs(tokenizer, args)
    if dataset_type == "aime-jsonl":
        return build_aime_jsonl_inputs(tokenizer, args)
    raise ValueError(f"Unknown dataset type: {dataset_type}")


def topk_prob(logits: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    topk_logits, topk_indices = torch.topk(logits, top_k, dim=-1)
    topk_probs = torch.softmax(topk_logits.float(), dim=-1)
    return topk_indices.cpu(), topk_probs.cpu()


def compute_topk_kld_and_top1_changed(
    logits_q: torch.Tensor,
    ref_indices: torch.Tensor,
    ref_probs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_probs = torch.softmax(logits_q.float().gather(-1, ref_indices), dim=-1)
    q_probs = torch.clamp(q_probs, EPS, 1.0)
    ref_probs = torch.clamp(ref_probs, EPS, 1.0)
    token_kld = (ref_probs * (ref_probs / q_probs).log()).sum(dim=-1)
    top1_changed = ref_indices[..., 0] != torch.argmax(logits_q, dim=-1)
    return token_kld.cpu(), top1_changed.cpu()


def set_qdq_mode(
    llm: LLM,
    mode: str,
    bits: int,
    group_size: int,
) -> None:
    validate_kvarn_qdq_config(mode, bits)
    kv_cache = llm.engine.kv_cache
    kv_cache._kvarn_qdq_mode = mode
    kv_cache._kvarn_qdq_bits = bits
    kv_cache._kvarn_qdq_group_size = group_size
    if mode == "hadamard" and kv_cache._kvarn_hadamard is None:
        kv_cache._kvarn_hadamard = build_hadamard(kv_cache._storage_shape[-1], kv_cache.device)


@contextmanager
def trace_generation(
    llm: LLM,
    forced_tokens: list[int] | None = None,
) -> Iterator[dict[str, list[torch.Tensor]]]:
    from minisgl.scheduler.prefill import ChunkedReq

    captured: dict[str, list[torch.Tensor]] = {"prefill": [], "decode": []}
    pending = list(forced_tokens) if forced_tokens is not None else None
    original_forward = llm.engine.model.forward
    original_forward_batch = llm.engine.forward_batch
    original_sample = llm.engine.sampler.sample

    def wrapped_forward() -> torch.Tensor:
        logits = original_forward()
        batch = llm.engine.ctx.batch
        if batch.is_prefill:
            captured["prefill"].append(logits.detach().float().cpu())
        return logits

    def wrapped_forward_batch(batch: Any, args: Any) -> Any:
        llm.engine._kld_current_batch = batch
        try:
            return original_forward_batch(batch, args)
        finally:
            del llm.engine._kld_current_batch

    def traced_sample(logits: torch.Tensor, args: Any) -> torch.Tensor:
        batch = getattr(llm.engine, "_kld_current_batch", None)
        if batch is not None and all(isinstance(req, ChunkedReq) for req in batch.reqs):
            return original_sample(logits, args)

        if batch is not None and batch.is_decode:
            captured["decode"].append(logits.detach().float().cpu())

        if pending is None:
            return original_sample(logits, args)
        if not pending:
            raise RuntimeError("forced token queue is empty")
        return torch.tensor([pending.pop(0)], device=logits.device, dtype=torch.int64)

    llm.engine.model.forward = wrapped_forward
    llm.engine.forward_batch = wrapped_forward_batch
    llm.engine.sampler.sample = traced_sample
    try:
        yield captured
    finally:
        llm.engine.sampler.sample = original_sample
        llm.engine.forward_batch = original_forward_batch
        llm.engine.model.forward = original_forward


def run_and_capture(
    llm: LLM,
    prompt_tokens: list[int],
    max_tokens: int,
    forced_tokens: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    sampling_params = SamplingParams(temperature=0.0, ignore_eos=True, max_tokens=max_tokens)
    with trace_generation(llm, forced_tokens) as captured:
        outputs = llm.generate([prompt_tokens], sampling_params)
    torch.cuda.synchronize(llm.engine.device)
    if not captured["prefill"]:
        raise RuntimeError("no prefill logits were captured")
    if len(captured["decode"]) < max_tokens - 1:
        raise RuntimeError(
            f"captured only {len(captured['decode'])} decode logits; need {max_tokens - 1}"
        )

    prefill_logits = torch.cat(captured["prefill"], dim=0)
    decode_logits = torch.cat(captured["decode"][: max_tokens - 1], dim=0)
    return prefill_logits, decode_logits, list(outputs[0]["token_ids"])


def collect_reference(llm: LLM, prompt_tokens: list[int], args: argparse.Namespace) -> dict[str, Any]:
    set_qdq_mode(llm, "none", args.kvarn_qdq_bits, args.kvarn_qdq_group_size)
    prefill_logits, decode_logits, generated_tokens = run_and_capture(
        llm,
        prompt_tokens,
        max_tokens=args.decode_steps + 1,
    )
    prefill_indices, prefill_probs = topk_prob(prefill_logits, args.top_k)
    decode_indices, decode_probs = topk_prob(decode_logits, args.top_k)
    return {
        "prefill_tokens": torch.tensor(prompt_tokens, dtype=torch.int32),
        "decode_tokens": torch.tensor(generated_tokens[: args.decode_steps], dtype=torch.int32),
        "prefill_indices": prefill_indices,
        "prefill_probs": prefill_probs,
        "decode_indices": decode_indices,
        "decode_probs": decode_probs,
    }


def load_or_collect_references(
    llm: LLM,
    inputs: list[list[int]],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    cache_info = reference_cache_path(args)
    cache_path = None
    cache_key = None
    references: list[dict[str, Any]] = []
    if cache_info is not None:
        cache_path, cache_key = cache_info
        if cache_path.exists() and not args.rebuild_reference_cache:
            print(f"load reference cache: {cache_path}", flush=True)
            payload = torch.load(cache_path, map_location="cpu")
            if payload.get("key") == cache_key:
                references = payload.get("references", [])
                if payload.get("complete", True):
                    return references
                print(f"resume partial reference cache: {len(references)}/{len(inputs)}", flush=True)
            else:
                print("reference cache key mismatch; rebuilding", flush=True)

    if len(references) > len(inputs):
        references = references[: len(inputs)]
    if references:
        print(f"skip cached references: {len(references)}/{len(inputs)}", flush=True)

    for sample_idx, prompt_tokens in enumerate(inputs[len(references) :], start=len(references)):
        print(f"collect reference {sample_idx + 1}/{len(inputs)}", flush=True)
        references.append(collect_reference(llm, prompt_tokens, args))
        save_reference_cache(cache_path, cache_key, references, complete=False)
    save_reference_cache(cache_path, cache_key, references, complete=True)
    return references


def test_quant_model(
    llm: LLM,
    reference: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    set_qdq_mode(llm, args.kvarn_qdq_mode, args.kvarn_qdq_bits, args.kvarn_qdq_group_size)
    prompt_tokens = reference["prefill_tokens"].tolist()
    decode_tokens = reference["decode_tokens"].tolist()
    if not decode_tokens:
        raise ValueError("--decode-steps must be positive")
    forced = decode_tokens + [decode_tokens[-1]]
    prefill_logits_q, decode_logits_q, _ = run_and_capture(
        llm,
        prompt_tokens,
        max_tokens=args.decode_steps + 1,
        forced_tokens=forced,
    )
    prefill_kld, prefill_top1_changed = compute_topk_kld_and_top1_changed(
        prefill_logits_q,
        reference["prefill_indices"],
        reference["prefill_probs"],
    )
    decode_kld, decode_top1_changed = compute_topk_kld_and_top1_changed(
        decode_logits_q,
        reference["decode_indices"],
        reference["decode_probs"],
    )
    return prefill_kld, prefill_top1_changed, decode_kld, decode_top1_changed


def print_metrics(name: str, kld_list: list[torch.Tensor], top1_changed_list: list[torch.Tensor]) -> None:
    kld = torch.cat(kld_list)
    top1_changed = torch.cat(top1_changed_list)
    last_kld = torch.stack([x[-1] for x in kld_list]).mean()

    print(f"mean {name} KLD:", kld.mean().item())
    print(f"mean last {name} KLD:", last_kld.item())
    print(f"p95 {name} KLD:", torch.quantile(kld, 0.95).item())
    print(f"p99 {name} KLD:", torch.quantile(kld, 0.99).item())
    print(f"max {name} KLD:", kld.max().item())
    print(f"{name} top1 changed rate:", top1_changed.float().mean().item())


def validate_args(args: argparse.Namespace) -> None:
    validate_kvarn_qdq_config(args.kvarn_qdq_mode, args.kvarn_qdq_bits)
    if args.decode_steps <= 0:
        raise ValueError("--decode-steps must be positive")
    if args.top_k <= 0:
        raise ValueError("--top-k must be positive")
    if args.max_running_req != 1:
        raise ValueError("this teacher-forced KLD script expects --max-running-req 1")
    if resolve_dataset_type(args) == "aime-jsonl" and not os.path.exists(args.dataset):
        raise ValueError(f"AIME JSONL dataset does not exist: {args.dataset}")
    if args.prefill_chunk_size > 0 and args.prefill_chunk_size % args.kvarn_qdq_group_size != 0:
        raise ValueError(
            "--prefill-chunk-size must be a multiple of --kvarn-qdq-group-size; "
            f"got {args.prefill_chunk_size} and {args.kvarn_qdq_group_size}."
        )


def main() -> None:
    args = parse_args()
    validate_args(args)
    max_extend_tokens = args.prefill_chunk_size if args.prefill_chunk_size > 0 else 8192
    prompt_budget = max(args.seq_len, 2048) if resolve_dataset_type(args) == "aime-jsonl" else args.seq_len
    max_seq_len = args.max_seq_len or (prompt_budget + args.decode_steps + 8)

    llm = LLM(
        args.model,
        dtype=_torch_dtype(args.dtype),
        cache_type="naive",
        cuda_graph_max_bs=args.cuda_graph_max_bs,
        max_running_req=args.max_running_req,
        max_extend_tokens=max_extend_tokens,
        max_seq_len_override=max_seq_len,
        num_page_override=args.num_pages,
        page_size=args.page_size,
        memory_ratio=args.memory_ratio,
        attention_backend=args.attention_backend,
        kvarn_qdq_mode="none",
        kvarn_qdq_bits=args.kvarn_qdq_bits,
        kvarn_qdq_group_size=args.kvarn_qdq_group_size,
    )

    try:
        inputs = build_inputs(llm.tokenizer, args)
        references = load_or_collect_references(llm, inputs, args)

        prefill_kld_list: list[torch.Tensor] = []
        prefill_top1_changed_list: list[torch.Tensor] = []
        decode_kld_list: list[torch.Tensor] = []
        decode_top1_changed_list: list[torch.Tensor] = []
        for sample_idx, reference in enumerate(references):
            print(f"test quant {sample_idx + 1}/{len(references)}", flush=True)
            prefill_kld, prefill_top1_changed, decode_kld, decode_top1_changed = test_quant_model(
                llm,
                reference,
                args,
            )
            prefill_kld_list.append(prefill_kld)
            prefill_top1_changed_list.append(prefill_top1_changed)
            decode_kld_list.append(decode_kld)
            decode_top1_changed_list.append(decode_top1_changed)

        print("mode:", args.kvarn_qdq_mode)
        print("bits:", args.kvarn_qdq_bits)
        print("kvarn group size:", args.kvarn_qdq_group_size)
        print("prefill chunk size:", args.prefill_chunk_size)
        print("cache type:", "naive")
        print("cuda graph max bs:", args.cuda_graph_max_bs)
        print("dataset:", args.dataset)
        print("dataset type:", resolve_dataset_type(args))
        print("dataset config:", args.dataset_config)
        print("thinking:", args.thinking)
        print("split:", args.split)
        print("eval samples:", args.eval_samples)
        print("seq len:", args.seq_len)
        print("decode steps:", args.decode_steps)
        print("top_k:", args.top_k)
        print("comparison:", "minisgl_store_qdq_topk_teacher_forced")
        print("prefill tokens:", sum(len(x) for x in inputs))
        print("decode tokens:", len(inputs) * args.decode_steps)
        print_metrics("prefill", prefill_kld_list, prefill_top1_changed_list)
        print_metrics("decode", decode_kld_list, decode_top1_changed_list)
    finally:
        llm.shutdown()


if __name__ == "__main__":
    main()
