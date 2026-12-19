"""PyTorch versions of the Colab notebook's networks (Phases 2-4), for local use and ONNX export.

The class definitions must stay identical to the notebook's, or the saved state_dicts won't load.

    python -m app.ml.notebook_nets            # models/*.pt  ->  models/*.onnx (for deployment)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from app.ml.nb_common import (
    CHARSET, EMNIST_LABELS, FH, FW, PAD, CharRecognizer, FormulaReader, LineReader,
)


def conv_block(i: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class CharCNN(nn.Module):
    def __init__(self, n_classes: int = 47) -> None:
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 32), conv_block(32, 32), nn.MaxPool2d(2), nn.Dropout2d(0.1),
            conv_block(32, 64), conv_block(64, 64), nn.MaxPool2d(2), nn.Dropout2d(0.1),
            conv_block(64, 128))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(128 * 7 * 7, 128), nn.ReLU(inplace=True),
                                  nn.Dropout(0.3), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


class CRNN(nn.Module):
    def __init__(self, n_chars: int = len(CHARSET), hidden: int = 128) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            conv_block(1, 32), nn.MaxPool2d(2, 2),
            conv_block(32, 64), nn.MaxPool2d(2, 2),
            conv_block(64, 128), conv_block(128, 128), nn.MaxPool2d((2, 1), (2, 1)),
            conv_block(128, 256), nn.MaxPool2d((2, 1), (2, 1)))
        self.rnn = nn.LSTM(256 * 2, hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden * 2, n_chars + 1)

    def forward(self, x):
        f = self.cnn(x)
        b, c, h, t = f.shape
        f = f.permute(0, 3, 1, 2).reshape(b, t, c * h)
        out, _ = self.rnn(f)
        return self.fc(out).log_softmax(2)


class Im2LaTeX(nn.Module):
    def __init__(self, vocab_size: int, d: int = 256, heads: int = 4, layers: int = 3, max_len: int = 256) -> None:
        super().__init__()
        self.d = d
        self.enc = nn.Sequential(conv_block(1, 32), nn.MaxPool2d(2),
                                 conv_block(32, 64), nn.MaxPool2d(2),
                                 conv_block(64, 128), nn.MaxPool2d(2),
                                 conv_block(128, d), nn.MaxPool2d(2))
        self.row_emb = nn.Embedding(64, d)
        self.col_emb = nn.Embedding(64, d)
        self.tok_emb = nn.Embedding(vocab_size, d, padding_idx=PAD)
        self.pos_emb = nn.Embedding(max_len, d)
        layer = nn.TransformerDecoderLayer(d, heads, 4 * d, 0.1, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(layer, layers)
        self.out = nn.Linear(d, vocab_size)
        self.max_len = max_len

    def encode(self, x):
        f = self.enc(x).permute(0, 2, 3, 1)
        b, h, w, d = f.shape
        r = self.row_emb(torch.arange(h, device=x.device))[:, None, :]
        c = self.col_emb(torch.arange(w, device=x.device))[None, :, :]
        return (f + r + c).reshape(b, h * w, d)

    def decode(self, memory, tgt):
        length = tgt.size(1)
        pos = torch.arange(length, device=tgt.device)
        h = self.tok_emb(tgt) * math.sqrt(self.d) + self.pos_emb(pos)
        causal = torch.triu(torch.ones(length, length, dtype=torch.bool, device=tgt.device), 1)
        h = self.dec(h, memory, tgt_mask=causal, tgt_key_padding_mask=(tgt == PAD))
        return self.out(h)

    def forward(self, x, tgt_in):
        return self.decode(self.encode(x), tgt_in)


# ------------------------------------------------------------------ loading
def _state(path) -> dict:
    state = torch.load(str(path), map_location="cpu", weights_only=True)
    return state["model"] if isinstance(state, dict) and isinstance(state.get("model"), dict) else state


def _np_fn(module_call):
    @torch.no_grad()
    def fn(*arrays):
        out = module_call(*[torch.from_numpy(np.ascontiguousarray(a)) for a in arrays])
        return out.numpy()
    return fn


def load_char(path) -> CharRecognizer:
    m = CharCNN(len(EMNIST_LABELS))
    m.load_state_dict(_state(path))
    return CharRecognizer(_np_fn(m.eval()))


def load_crnn(path, by_words: bool) -> LineReader:
    m = CRNN()
    m.load_state_dict(_state(path))
    return LineReader(_np_fn(m.eval()), by_words=by_words)


def load_formula(path, beam: int = 4) -> FormulaReader:
    ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
    m = Im2LaTeX(len(ckpt["itos"]))
    m.load_state_dict(ckpt["model"])
    m.eval()
    return FormulaReader(_np_fn(m.encode), _np_fn(m.decode), ckpt["itos"], beam=beam)


# ------------------------------------------------------------------ ONNX export
class _Decoder(nn.Module):
    def __init__(self, m: Im2LaTeX) -> None:
        super().__init__()
        self.m = m

    def forward(self, memory, tgt):
        # Same maths as Im2LaTeX.decode at inference time (a decoded prefix never contains PAD),
        # minus the padding mask, whose data-dependent check torch.export can't trace.
        m = self.m
        length = tgt.size(1)
        pos = torch.arange(length, device=tgt.device)
        h = m.tok_emb(tgt) * math.sqrt(m.d) + m.pos_emb(pos)
        causal = torch.full((length, length), float("-inf"), device=tgt.device).triu(1)
        for layer in m.dec.layers:
            h = layer(h, memory, tgt_mask=causal)
        if m.dec.norm is not None:
            h = m.dec.norm(h)
        return m.out(h)


class _Encoder(nn.Module):
    def __init__(self, m: Im2LaTeX) -> None:
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m.encode(x)


def _export(module, args, path, input_names, output_names, dynamic_shapes):
    torch.onnx.export(module.eval(), args, str(path), input_names=input_names, output_names=output_names,
                      dynamic_shapes=dynamic_shapes, opset_version=18, dynamo=True, external_data=False)


def export_onnx(src_dir: Path, out_dir: Path | None = None) -> list[Path]:
    """Convert whichever of char_cnn.pt / crnn.pt / formula_model.pt exist into ONNX files."""
    out_dir = out_dir or src_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    if (src_dir / "char_cnn.pt").exists():
        m = CharCNN(len(EMNIST_LABELS))
        m.load_state_dict(_state(src_dir / "char_cnn.pt"))
        _export(m, (torch.zeros(1, 1, 28, 28),), out_dir / "char_cnn.onnx", ["x"], ["logits"], None)
        written.append(out_dir / "char_cnn.onnx")
    if (src_dir / "crnn.pt").exists():
        m = CRNN()
        m.load_state_dict(_state(src_dir / "crnn.pt"))
        w = torch.export.Dim("w", min=16, max=1024)
        _export(m, (torch.zeros(1, 1, 32, 256),), out_dir / "crnn.onnx", ["x"], ["log_probs"], {"x": {3: w}})
        written.append(out_dir / "crnn.onnx")
    if (src_dir / "formula_model.pt").exists():
        ckpt = torch.load(str(src_dir / "formula_model.pt"), map_location="cpu", weights_only=True)
        m = Im2LaTeX(len(ckpt["itos"]))
        m.load_state_dict(ckpt["model"])
        m.eval()
        _export(_Encoder(m), (torch.zeros(1, 1, FH, FW),), out_dir / "formula_encoder.onnx", ["x"], ["memory"], None)
        mem = _Encoder(m)(torch.zeros(1, 1, FH, FW)).detach()
        length = torch.export.Dim("length", min=1, max=255)
        _export(_Decoder(m), (mem, torch.ones(1, 4, dtype=torch.long)), out_dir / "formula_decoder.onnx",
                ["memory", "tgt"], ["logits"], {"memory": None, "tgt": {1: length}})
        (out_dir / "formula_vocab.json").write_text(json.dumps(ckpt["itos"]), encoding="utf-8")
        written += [out_dir / "formula_encoder.onnx", out_dir / "formula_decoder.onnx", out_dir / "formula_vocab.json"]
    return written


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "models"
    for p in export_onnx(src):
        print("wrote", p)
