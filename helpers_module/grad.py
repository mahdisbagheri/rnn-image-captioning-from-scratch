import random
import torch
import helpers_module
' Utilities for computing and checking gradients. '

def grad_check_sparse(f, x, analytic_grad, num_checks=10, h=1e-07):
    """Utility function to perform numeric gradient checking. We use the centered"""
    helpers_module.reset_seed(0)
    for i in range(num_checks):
        ix = tuple([random.randrange(m) for m in x.shape])
        oldval = x[ix].item()
        x[ix] = oldval + h
        fxph = f(x).item()
        x[ix] = oldval - h
        fxmh = f(x).item()
        x[ix] = oldval
        grad_numerical = (fxph - fxmh) / (2 * h)
        grad_analytic = analytic_grad[ix]
        rel_error_top = abs(grad_numerical - grad_analytic)
        rel_error_bot = abs(grad_numerical) + abs(grad_analytic) + 1e-12
        rel_error = rel_error_top / rel_error_bot
        msg = 'numerical: %f analytic: %f, relative error: %e'
        print(msg % (grad_numerical, grad_analytic, rel_error))

def compute_numeric_gradient(f, x, dLdf=None, h=1e-07):
    """Compute the numeric gradient of f at x using a finite differences"""
    flat_x = x.contiguous().flatten()
    grad = torch.zeros_like(x)
    flat_grad = grad.flatten()
    if dLdf is None:
        y = f(x)
        dLdf = torch.ones_like(y)
    dLdf = dLdf.flatten()
    for i in range(flat_x.shape[0]):
        oldval = flat_x[i].item()
        flat_x[i] = oldval + h
        fxph = f(x).flatten()
        flat_x[i] = oldval - h
        fxmh = f(x).flatten()
        flat_x[i] = oldval
        dfdxi = (fxph - fxmh) / (2 * h)
        flat_grad[i] = dLdf.dot(dfdxi).item()
    return grad

def rel_error(x, y, eps=1e-10):
    """Compute the relative error between a pair of tensors x and y,"""
    ' returns relative error between x and y '
    top = (x - y).abs().max().item()
    bot = (x.abs() + y.abs()).clamp(min=eps).max().item()
    return top / bot
