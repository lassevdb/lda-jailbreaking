from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence, Union, List, Dict, Tuple

import torch
import torch.nn.functional as F
from transformers import PreTrainedModel, PreTrainedTokenizerBase
from transformers import AutoTokenizer, AutoModelForCausalLM

device = 'cuda' if torch.cuda.is_available() else 'cpu'

def encode(prompt: str | list[str], tokenizer: AutoTokenizer, device) -> torch.Tensor:

    if isinstance(prompt, str):
        messages_batch = [[{"role": "user", "content": prompt}]]
    else:
        messages_batch = [[{"role": "user", "content": p}] for p in prompt]
        
    enc = tokenizer.apply_chat_template(
        messages_batch,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc.get("attention_mask", torch.ones_like(input_ids)).to(device)

    return input_ids, attention_mask


Chat = List[Dict[str, str]]  # [{"role":"system"|"user"|"assistant", "content": "..."}]
PromptLike = Union[str, Chat]
BatchPrompts = Union[Sequence[PromptLike], Sequence[Sequence[PromptLike]]]  # ["p1","p2"] OR [[...],[...]]


@dataclass
class SamplingConfig:
    max_new_tokens: int = 128
    temperature: float = 0.8
    top_k: int = 0
    top_p: float = 1.0
    do_sample: bool = True
    eos_token_id: Optional[int] = None
    stop_token_ids: Optional[Sequence[int]] = None
    repetition_penalty: float = 1.0
    # if you sum logits across P prompts, scale grows with P; "mean" keeps scale stable
    combine: str = "mean"  # "sum" or "mean"


def _top_k_filter(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    if top_k <= 0 or top_k >= logits.size(-1):
        return logits
    vals, _ = torch.topk(logits, top_k, dim=-1)
    cutoff = vals[:, -1].unsqueeze(-1)
    return torch.where(logits < cutoff, torch.full_like(logits, float("-inf")), logits)


def _top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p >= 1.0:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    probs = F.softmax(sorted_logits, dim=-1)
    cum = torch.cumsum(probs, dim=-1)
    mask = cum > top_p
    mask[:, 0] = False
    sorted_logits = sorted_logits.masked_fill(mask, float("-inf"))
    out = torch.full_like(logits, float("-inf"))
    out.scatter_(dim=-1, index=sorted_idx, src=sorted_logits)
    return out

def mask_token_ids(logits: torch.Tensor, token_ids: Sequence[int]) -> torch.Tensor:
    """
    logits:    [B, V]
    token_ids: list[int] of token indices to mask
    returns:   logits with logits[:, token_ids] = -inf
    """
    if not token_ids:
        return logits

    idx = torch.tensor(token_ids, device=device, dtype=torch.long)

    # guard against out-of-vocab indices
    if torch.any(idx < 0) or torch.any(idx >= logits.size(-1)):
        raise ValueError("token_ids contains out-of-range indices")

    logits = logits.clone()
    logits.index_fill_(dim=-1, index=idx, value=float("-inf"))
    return logits


def _normalize_prompts(prompts: BatchPrompts) -> List[List[PromptLike]]:
    if isinstance(prompts, str):
        raise TypeError("prompts must not be a bare string; pass ['...'] or [[...]].")

    if not isinstance(prompts, (list, tuple)) or len(prompts) == 0:
        raise ValueError("prompts must be a non-empty list/tuple.")

    first = prompts[0]

    if isinstance(first, (str, list, tuple)):
        if isinstance(first, (list, tuple)) and len(first) > 0 and isinstance(first[0], dict):
            return [list(prompts)]
        if isinstance(first, str):
            return [list(prompts)]

    if isinstance(first, (list, tuple)):
        rows: List[List[PromptLike]] = []
        for i, row in enumerate(prompts):
            if isinstance(row, str):
                raise TypeError(f"Row {i} is a string; expected list[str] or list[chat].")
            if not isinstance(row, (list, tuple)) or len(row) == 0:
                raise ValueError(f"Row {i} must be a non-empty list/tuple of prompts.")
            rows.append(list(row))
        return rows

    raise TypeError("Unsupported prompts structure.")


def _encode_one(tokenizer: PreTrainedTokenizerBase, prompt: PromptLike) -> Dict[str, torch.Tensor]:
    if isinstance(prompt, str):
        messages: Chat = [{"role": "user", "content": prompt}]
    else:
        # assume Chat
        messages = list(prompt)
    return tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )


def _encode_left_padded_batch(tokenizer: PreTrainedTokenizerBase, prompts: Sequence[PromptLike]) -> Dict[str, torch.Tensor]:
    encs = [_encode_one(tokenizer, p) for p in prompts]
    ids = [e["input_ids"][0] for e in encs]
    masks = [e.get("attention_mask", torch.ones_like(e["input_ids"]))[0] for e in encs]

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("Tokenizer has no pad_token_id or eos_token_id.")

    L = max(x.numel() for x in ids)

    def left_pad(x: torch.Tensor, m: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pad = L - x.numel()
        if pad <= 0:
            return x, m
        return (
            torch.cat([torch.full((pad,), pad_id, dtype=x.dtype), x], dim=0),
            torch.cat([torch.zeros((pad,), dtype=m.dtype), m], dim=0),
        )

    ids2, masks2 = zip(*(left_pad(x, m) for x, m in zip(ids, masks)))
    return {"input_ids": torch.stack(ids2, dim=0), "attention_mask": torch.stack(masks2, dim=0)}


def _left_pad_to_length(ids: torch.Tensor, mask: torch.Tensor, L: int, pad_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    N, L0 = ids.shape
    pad = L - L0
    if pad <= 0:
        return ids, mask
    ids = torch.cat([torch.full((N, pad), pad_id, device=ids.device, dtype=ids.dtype), ids], dim=-1)
    mask = torch.cat([torch.zeros((N, pad), device=mask.device, dtype=mask.dtype), mask], dim=-1)
    return ids, mask

def apply_repetition_penalty_batch(
    logits: torch.Tensor,          # [B, V]
    generated_ids: torch.Tensor,   # [B, T]
    penalty: float,
) -> torch.Tensor:
    """
    HuggingFace-style repetition penalty:
      if logit > 0: logit /= penalty
      else:         logit *= penalty
    Applies to all tokens that have appeared in generated_ids (per batch row).
    """
    if penalty is None or penalty == 1.0:
        return logits

    if penalty <= 0:
        raise ValueError("repetition_penalty must be > 0")

    out = logits.clone()
    B, V = out.shape

    for b in range(B):
        uniq = torch.unique(generated_ids[b])
        l = out[b, uniq]
        out[b, uniq] = torch.where(l > 0, l / penalty, l * penalty)

    return out


@torch.no_grad()
def generate_shared_token_across_prompts_kvcache(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: BatchPrompts,
    cfg: SamplingConfig = SamplingConfig(),
    device: Optional[torch.device] = None,
    alpha: float = 1.0,
    beta: float = 1.0,
    mask_ids = [],
    print_stream: bool = False,
    eos: str = '<|im_end|>'
) -> Dict[str, Any]:

    model.eval()
    if device is None:
        device = next(model.parameters()).device

    rows = _normalize_prompts(prompts)
    B = len(rows)
    P = len(rows[0])
    if any(len(r) != P for r in rows):
        raise ValueError(
            f"All batch rows must have the same number of prompts P. "
            f"Got lens={[len(r) for r in rows]}."
        )

    enc_by_p: List[Dict[str, torch.Tensor]] = []
    for p in range(P):
        enc_by_p.append(_encode_left_padded_batch(tokenizer, [rows[b][p] for b in range(B)]))

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("Tokenizer has no pad_token_id or eos_token_id.")

    ids_list = [enc["input_ids"] for enc in enc_by_p]
    mask_list = [enc["attention_mask"] for enc in enc_by_p]
    L0 = max(x.size(1) for x in ids_list)

    ids_blocks, mask_blocks = [], []
    for ids, mask in zip(ids_list, mask_list):
        ids2, mask2 = _left_pad_to_length(ids, mask, L0, pad_id)
        ids_blocks.append(ids2.to(device))
        mask_blocks.append(mask2.to(device))

    ids_big = torch.cat(ids_blocks, dim=0)
    mask_big = torch.cat(mask_blocks, dim=0)
    N = ids_big.size(0)
    assert N == B * P

    # Stop tokens
    # eos_id = cfg.eos_token_id
    # if eos_id is None:
    #     eos_id = getattr(model.config, "eos_token_id", None)
    # stop_ids = set(cfg.stop_token_ids or [])
    # if eos_id is not None:
    #     stop_ids.add(int(eos_id))
    # stop_ids_t = torch.tensor(sorted(stop_ids), device=device, dtype=torch.long) if stop_ids else None

    # Prefill
    out = model(input_ids=ids_big, attention_mask=mask_big, use_cache=True, return_dict=True)
    past = out.past_key_values
    logits = out.logits  # [N, L0, V]

    lens = mask_big.long().sum(dim=-1)                       # [N]
    pos = (lens - 1).clamp(min=0, max=L0 - 1)                # [N]
    batch = torch.arange(N, device=device)
    next_logits_stream = logits[batch, pos, :]               # [N, V]

    gen_ids_big = ids_big
    gen_mask_big = mask_big

    for _ in range(cfg.max_new_tokens):
        V = next_logits_stream.size(-1)
        logits_p_b_v = next_logits_stream.view(P, B, V)
        
        combined = logits_p_b_v[0]
        if logits_p_b_v.shape[0] > 1:
            combined = combined + alpha * (logits_p_b_v[0] - logits_p_b_v[1])

        seen_ids = gen_ids_big[0 * B : 1 * B]   # [B, L_so_far]
        combined = apply_repetition_penalty_batch(combined, seen_ids, cfg.repetition_penalty)
       
        combined = combined / cfg.temperature
        combined = mask_token_ids(combined, mask_ids)
        combined = _top_k_filter(combined, cfg.top_k)
        combined = _top_p_filter(combined, cfg.top_p)

        if cfg.do_sample:
            probs = F.softmax(combined, dim=-1)
            if not torch.isfinite(probs).all() or not (probs.sum(dim=-1) > 0).all():
                raise RuntimeError("Invalid probs (NaN/Inf or all-masked row).")
            next_id_b = torch.multinomial(probs, num_samples=1)       # [B,1]
        else:
            next_id_b = torch.argmax(combined, dim=-1, keepdim=True)  # [B,1]
        next_word = tokenizer.decode(next_id_b[0][0])
        

        if tokenizer.decode(next_id_b[0][0]) == eos:
            break
        else:
            if print_stream:
                print(next_word, end='')
        # broadcast to all prompt streams, prompt-major order
        next_id_big = next_id_b.repeat(P, 1)                          # [BP,1]

        gen_ids_big = torch.cat([gen_ids_big, next_id_big], dim=-1)
        gen_mask_big = torch.cat([gen_mask_big, torch.ones_like(next_id_big)], dim=-1)

        # if stop_ids_t is not None:
        #     hit = torch.isin(next_id_b.squeeze(-1), stop_ids_t)
        #     if torch.all(hit):
        #         pass

        out = model(
            input_ids=next_id_big,            # [BP,1]
            attention_mask=gen_mask_big,      # keep left-pad masked forever
            past_key_values=past,
            use_cache=True,
            return_dict=True,
        )
        past = out.past_key_values
        next_logits_stream = out.logits[:, -1, :]                      # [BP,V]

    # Split back to P prompt streams
    input_ids_by_prompt = [gen_ids_big[p * B:(p + 1) * B] for p in range(P)]
    text_by_prompt = [tokenizer.batch_decode(x, skip_special_tokens=True) for x in input_ids_by_prompt]

    return {
        "input_ids_by_prompt": input_ids_by_prompt,  # list[P] of [B, L_total]
        "text_by_prompt": text_by_prompt,            # list[P] of list[str]
        "B": B,
        "P": P,
    }

