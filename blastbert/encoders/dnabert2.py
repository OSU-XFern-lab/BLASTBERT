from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import torch


DEFAULT_MODEL_ID = "zhihan1996/DNABERT-2-117M"


class DNABert2Encoder:
    """Mean-pool DNABERT-2 token states into one vector per DNA sequence."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str = "cuda",
        max_tokens: int = 512,
        revision: str | None = None,
    ) -> None:
        if model_id != DEFAULT_MODEL_ID:
            config_path = Path(model_id) / "config.json"
            if not config_path.is_file():
                raise ValueError(f"Use {DEFAULT_MODEL_ID} or a local DNABERT-2 checkpoint directory")
            with config_path.open() as handle:
                config = json.load(handle)
            architecture = config.get("auto_map", {}).get("AutoModel", "").rsplit("--", 1)[-1]
            if architecture != "bert_layers.BertModel" or "alibi_starting_size" not in config:
                raise ValueError(f"Expected a DNABERT-2 checkpoint at {model_id}")
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        requested = torch.device(device)
        self.device = requested if requested.type != "cuda" or torch.cuda.is_available() else torch.device("cpu")
        self.model_id = model_id
        self.max_tokens = int(max_tokens)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, revision=revision, trust_remote_code=True
        )
        try:
            self.model = AutoModel.from_pretrained(
                model_id, revision=revision, trust_remote_code=True
            )
        except ValueError as exc:
            # DNABERT-2's remote BertModel declares the upstream BertConfig,
            # while some Transformers releases instantiate its remote
            # configuration subclass. AutoModel rejects that harmless class
            # mismatch before loading; direct dynamic-class loading does not.
            if "config_class" not in str(exc):
                raise
            from transformers.dynamic_module_utils import get_class_from_dynamic_module

            config = AutoConfig.from_pretrained(
                model_id, revision=revision, trust_remote_code=True
            )
            model_class = get_class_from_dynamic_module(
                config.auto_map["AutoModel"], model_id, revision=revision
            )
            self.model = model_class.from_pretrained(
                model_id, revision=revision, config=config
            )
        # Use DNABERT-2's native PyTorch attention on both CPU and CUDA.
        # Its optional upstream Triton kernel can be imported on CPU but fails at forward time.
        source = sys.modules[type(self.model).__module__]
        if hasattr(source, "flash_attn_qkvpacked_func"):
            source.flash_attn_qkvpacked_func = None
        self.model.to(self.device)
        self.model.eval()
        self.embedding_dim = int(self.model.config.hidden_size)
        self.revision = getattr(self.model.config, "_commit_hash", None) or revision

    @torch.inference_mode()
    def encode(self, sequences: Sequence[str], batch_size: int = 64) -> np.ndarray:
        if not sequences:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        vectors: list[np.ndarray] = []
        for offset in range(0, len(sequences), batch_size):
            batch = list(sequences[offset : offset + batch_size])
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_tokens,
                return_tensors="pt",
            )
            encoded = {name: value.to(self.device) for name, value in encoded.items()}
            autocast_dtype = (
                torch.bfloat16
                if self.device.type == "cuda" and torch.cuda.is_bf16_supported()
                else torch.float16
            )
            with torch.autocast(
                device_type=self.device.type,
                dtype=autocast_dtype,
                enabled=self.device.type == "cuda",
            ):
                hidden = self.model(**encoded)[0]
            mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            vectors.append(pooled.float().cpu().numpy())
        return np.concatenate(vectors).astype(np.float32, copy=False)

    def encode_one(self, sequence: str) -> np.ndarray:
        return self.encode([sequence], batch_size=1)[0]


DNABertWindowEncoder = DNABert2Encoder
