"""Run the suite against Emmi's built-in model, whatever trained files sit in models/.

The notebook networks get their own tests (test_notebook_models.py) with throwaway weights.
"""

import os
import tempfile

os.environ.setdefault("EMMI_CHECKPOINT_DIR", tempfile.mkdtemp(prefix="emmi-no-models-"))
