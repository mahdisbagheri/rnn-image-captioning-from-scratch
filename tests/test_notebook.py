import ast
import json
from pathlib import Path

from IPython.core.inputtransformer2 import TransformerManager

ROOT = Path(__file__).resolve().parents[1]


def test_notebook_syntax():
    for path in ROOT.glob("*.ipynb"):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for i, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                compile(TransformerManager().transform_cell(source), f"{path.name}:{i}", "exec")


def load_definitions(filename, names, namespace):
    notebook = json.loads((ROOT / filename).read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse(TransformerManager().transform_cell("".join(cell["source"])))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
                exec(compile(ast.Module(body=[node], type_ignores=[]), filename, "exec"), namespace)
    return namespace

def test_rnn_step_gradients():
    import torch
    from rnn_captioning import rnn_step_forward, rnn_step_backward
    torch.manual_seed(42)
    inputs = [torch.randn(*shape, dtype=torch.float64, requires_grad=True) for shape in [(2, 3), (2, 4), (3, 4), (4, 4), (4,)]]
    out, cache = rnn_step_forward(*inputs)
    dy = torch.randn_like(out)
    reference = torch.autograd.grad(out, inputs, dy)
    actual = rnn_step_backward(dy, cache)
    for a, b in zip(actual, reference):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-8)
