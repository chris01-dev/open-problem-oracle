"""Fitting the embedding model to this corpus.

The published model has never seen these problems. A small low-rank adapter is trained on questions whose
answers are known (an informal statement and its formal claim, a claim and the hypotheses it was reduced
to), with the other answers in each batch as the wrong ones to tell apart. Only questions answered before
a cut-off day are used, so the adapter can be scored on later ones.

On an 11,000-claim sample and questions from after the cut-off, 8,000 pairs and twelve minutes of training
moved "find the steps this claim reduces to" from 51% to 88% of answers among the first ten, and "find the
formal statement" from 83% to 91%. An index has to be rebuilt with the tuned model before it is used:
queries and documents must come from the same model.
"""

import json
import random
from collections.abc import Sequence
from pathlib import Path

NOTES = "notes.json"
MAX_CHARS = 1500


def training_pairs(
    questions: dict[str, Sequence],
    texts: dict[str, str],
    prompts: dict[str, str],
    per_question: int = 2,
    limit: int | None = None,
    seed: int = 0,
) -> list[tuple[str, str]]:
    """(query, answer) text pairs. ``texts`` maps chunk ids to their text; answers it lacks are skipped."""
    pairs = []
    for relation, asked in questions.items():
        for q in asked:
            held = sorted(r for r in q.relevant if r in texts)
            for answer in held[:per_question]:
                pairs.append((prompts[relation] + q.text[:MAX_CHARS], texts[answer]))
    random.Random(seed).shuffle(pairs)
    return pairs[:limit] if limit else pairs


def read_notes(folder: Path | str) -> dict:
    path = Path(folder) / NOTES
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def tune(
    model_name: str,
    pairs: Sequence[tuple[str, str]],
    out: Path,
    notes: dict | None = None,
    batch: int = 8,
    max_tokens: int = 256,
    rank: int = 16,
    rate: float = 1e-4,
    temperature: float = 0.03,
    progress=None,
) -> Path:
    """Train the adapter and save it to ``out``. Needs a GPU of 12 GB or more for a 4B model."""
    import torch
    from peft import LoraConfig, get_peft_model
    from sentence_transformers import SentenceTransformer

    torch.manual_seed(0)
    model = SentenceTransformer(
        model_name,
        model_kwargs={"torch_dtype": torch.bfloat16},
        device="cuda",
        tokenizer_kwargs={"padding_side": "left"},
    )
    model.max_seq_length = max_tokens
    core = model[0].auto_model
    # Recomputing activations on the way back costs time and saves most of the memory.
    core.gradient_checkpointing_enable()
    core.enable_input_require_grads()
    config = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, target_modules=["q_proj", "v_proj"])
    core = get_peft_model(core, config)
    model[0].auto_model = core
    weights = [p for p in core.parameters() if p.requires_grad]
    steps = len(pairs) // batch
    optimiser = torch.optim.AdamW(weights, lr=rate, weight_decay=0.0)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=rate, total_steps=max(steps, 2), pct_start=0.05
    )

    def embed(batch_texts: list[str]):
        features = model.tokenize(batch_texts)
        features = {k: (v.to("cuda") if hasattr(v, "to") else v) for k, v in features.items()}
        return torch.nn.functional.normalize(model(features)["sentence_embedding"].float(), dim=-1)

    model.train()
    for step in range(steps):
        chunk = pairs[step * batch : (step + 1) * batch]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            queries, answers = embed([c[0] for c in chunk]), embed([c[1] for c in chunk])
        scores = queries @ answers.T / temperature
        target = torch.arange(len(chunk), device="cuda")
        # Each query should pick its own answer among the batch's answers, and each answer its own query.
        loss = (
            torch.nn.functional.cross_entropy(scores, target)
            + torch.nn.functional.cross_entropy(scores.T, target)
        ) / 2
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights, 1.0)
        optimiser.step()
        schedule.step()
        optimiser.zero_grad(set_to_none=True)
        if progress:
            progress(step + 1, steps, float(loss))
    out.mkdir(parents=True, exist_ok=True)
    core.save_pretrained(str(out))
    (out / NOTES).write_text(
        json.dumps({**(notes or {}), "pairs": len(pairs), "steps": steps}, indent=1), encoding="utf-8"
    )
    return out
