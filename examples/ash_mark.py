import traceback
from tinygrad import Tensor, nn

def show(label, t):
    print(label, " ".join(f"{float(v):.7f}" for v in t.reshape(-1).numpy()))

def attempt(label, fn):
    try:
        show(label, fn())
    except Exception as exc:
        print(label, type(exc).__name__, exc)

ink = Tensor([[0.2, 0.8, 0.4], [0.9, 0.1, 0.5]])
paper = Tensor([[0.0, 1.0, 1.0], [1.0, 0.0, 0.0]])
short_ink = Tensor([[0.2, 0.6], [0.4, 0.9]])
short_paper = Tensor([[0.0, 1.0], [1.0, 1.0]])

show("原和", ink.sum())
attempt("重合", lambda: ink.dice_loss(paper))
attempt("偏多", lambda: nn.TverskyLoss(0.7, 0.3)(ink, paper))
attempt("偏漏", lambda: nn.TverskyLoss(0.3, 0.7)(ink, paper))
attempt("均重", lambda: nn.TverskyLoss(0.5, 0.5)(ink, paper))
attempt("短重合", lambda: short_ink.dice_loss(short_paper))
attempt("短偏多", lambda: nn.TverskyLoss(0.7, 0.3)(short_ink, short_paper))

def graded(heavy):
    x = Tensor([[0.2, 0.8, 0.4], [0.9, 0.1, 0.5]])
    y = Tensor([[0.0, 1.0, 1.0], [1.0, 0.0, 0.0]])
    if heavy:
        nn.TverskyLoss(0.7, 0.3)(x, y).backward()
    else:
        x.dice_loss(y).backward()
    return x.grad

try:
    show("记号", graded(False))
except Exception as exc:
    traceback.print_exc()
    print("记号", type(exc).__name__, exc)
try:
    show("偏记", graded(True))
except Exception as exc:
    traceback.print_exc()
    print("偏记", type(exc).__name__, exc)
