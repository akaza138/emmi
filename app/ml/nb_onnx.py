"""ONNX Runtime versions of the notebook networks: no PyTorch needed, fits a 512 MB free tier."""

from __future__ import annotations

import json
from pathlib import Path

import onnxruntime as ort

from app.ml.nb_common import CharRecognizer, FormulaReader, LineReader


def _session(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1  # free tiers give a fraction of one CPU
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def load_char(path: Path) -> CharRecognizer:
    s = _session(path)
    name = s.get_inputs()[0].name
    return CharRecognizer(lambda x: s.run(None, {name: x})[0])


def load_crnn(path: Path, by_words: bool) -> LineReader:
    s = _session(path)
    name = s.get_inputs()[0].name
    return LineReader(lambda x: s.run(None, {name: x})[0], by_words=by_words)


def load_formula(model_dir: Path, beam: int = 1) -> FormulaReader:
    enc = _session(model_dir / "formula_encoder.onnx")
    dec = _session(model_dir / "formula_decoder.onnx")
    itos = json.loads((model_dir / "formula_vocab.json").read_text(encoding="utf-8"))
    enc_in = enc.get_inputs()[0].name
    mem_name, tgt_name = (i.name for i in dec.get_inputs())
    return FormulaReader(
        lambda x: enc.run(None, {enc_in: x})[0],
        lambda mem, ids: dec.run(None, {mem_name: mem, tgt_name: ids})[0],
        itos,
        beam=beam,
    )
