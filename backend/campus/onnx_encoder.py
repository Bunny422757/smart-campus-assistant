"""Offline, single-threaded MiniLM inference for the small demo image."""
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


class OnnxMiniLM:
    def __init__(self, directory: Path):
        ort.disable_telemetry_events()
        tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        tokenizer.enable_truncation(max_length=256)
        tokenizer.enable_padding(pad_id=tokenizer.token_to_id("[PAD]"), pad_token="[PAD]")
        self.tokenizer = tokenizer
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.enable_cpu_mem_arena = False
        self.session = ort.InferenceSession(str(directory / "model.onnx"), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.inputs = {argument.name for argument in self.session.get_inputs()}

    def encode(self, texts, *, batch_size=16, normalize_embeddings=True):
        single = isinstance(texts, str)
        entries = [texts] if single else list(texts)
        batches = []
        for start in range(0, len(entries), batch_size):
            encoded = self.tokenizer.encode_batch(entries[start:start + batch_size])
            inputs = {
                "input_ids": np.asarray([item.ids for item in encoded], dtype=np.int64),
                "attention_mask": np.asarray([item.attention_mask for item in encoded], dtype=np.int64),
                "token_type_ids": np.asarray([item.type_ids for item in encoded], dtype=np.int64),
            }
            hidden, = self.session.run(["last_hidden_state"], {name: inputs[name] for name in self.inputs})
            mask = inputs["attention_mask"].astype(np.float32)[..., None]
            pooled = (hidden * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1)
            if normalize_embeddings:
                pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
            batches.append(pooled)
        vectors = np.concatenate(batches) if batches else np.empty((0, 384), dtype=np.float32)
        return vectors[0] if single else vectors
