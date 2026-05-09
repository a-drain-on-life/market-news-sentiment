import time

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import BATCH_SIZE, MODEL_NAME

# ProsusAI/finbert label order: 0=positive, 1=negative, 2=neutral
_LABEL_ORDER = ["positive", "negative", "neutral"]


def load_model() -> tuple:
    """Load FinBERT in FP16 on CUDA."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not found. Ensure PyTorch is installed with CUDA support.")

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"  GPU      : {gpu_name}  ({vram_gb:.1f} GB VRAM)")
    print(f"  Model    : {MODEL_NAME}  (FP16)")
    print(f"  Batch sz : {BATCH_SIZE}")
    print("  Downloading / loading weights ...", flush=True)

    t0 = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
    ).to("cuda").eval()
    print(f"  Model ready in {time.monotonic() - t0:.1f}s")
    return tokenizer, model


def run_sentiment(
    headlines: list[str],
    tokenizer,
    model,
) -> np.ndarray:
    """
    Run FinBERT over all headlines in GPU batches.

    Returns ndarray of shape (N, 3): columns = [positive, negative, neutral].
    """
    n_batches = (len(headlines) + BATCH_SIZE - 1) // BATCH_SIZE
    print(f"  Headlines: {len(headlines):,}  ->  {n_batches} batches of {BATCH_SIZE}")

    all_scores: list[np.ndarray] = []
    t0 = time.monotonic()

    bar = tqdm(range(0, len(headlines), BATCH_SIZE), desc="GPU inference", unit="batch")
    for i in bar:
        batch = headlines[i : i + BATCH_SIZE]

        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        ).to("cuda")

        with torch.no_grad(), torch.amp.autocast("cuda"):
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).cpu().float().numpy()

        all_scores.append(probs)

        done = min(i + BATCH_SIZE, len(headlines))
        elapsed = time.monotonic() - t0
        throughput = done / elapsed if elapsed > 0 else 0
        bar.set_postfix({"done": f"{done:,}/{len(headlines):,}", "h/s": f"{throughput:.0f}"})

    elapsed = time.monotonic() - t0
    print(
        f"  Inference done: {len(headlines):,} headlines in {elapsed:.1f}s "
        f"({len(headlines) / elapsed:.0f} headlines/sec)"
    )

    return np.vstack(all_scores)
