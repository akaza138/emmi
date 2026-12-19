# Notebook checkpoints

Put the files your Colab notebook saved to Google Drive (`MyDrive/handwriting_project/`) here:

| PyTorch (local) | ONNX (deployed) | Notebook phase | Used for |
|---|---|---|---|
| `char_cnn.pt` | `char_cnn.onnx` | Phase 2, CharCNN (EMNIST) | single digits and letters |
| `crnn.pt` | `crnn.onnx` | Phase 3, CRNN + CTC (IAM) | Notes uploads: page to text |
| `formula_model.pt` | `formula_encoder.onnx`, `formula_decoder.onnx`, `formula_vocab.json` | Phase 4, Im2LaTeX | formulas on the Draw pad and Math uploads |

The notebook's Phase 6 cell writes both kinds. You can also convert here with
`python -m app.ml.notebook_nets` (needs PyTorch). When both exist, Emmi uses the ONNX file.

Any of them can be missing; Emmi uses its built-in MLP for whatever isn't here.
Restart `python run.py` after adding or replacing a file. Check `/api/model/info`
(`notebook_models`) to see which ones loaded.

If your CRNN was trained on IAM *lines* (the Hugging Face fallback), start Emmi with
`EMMI_CRNN_MODE=lines`. The default is `words` (the Kaggle IAM word database).
