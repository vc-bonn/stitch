"""Sobolev parameterisation of the field (large steps).

The optimisation does not update the Cholesky factors ``x`` of the corners
directly but a parameter ``u = (I + σ L) x``, with the graph Laplacian ``L`` of
the corners' axis neighbours. The field is recovered by solving
``(I + σ L) x = u``; gradients pass through the same solve (the matrix is
symmetric). Gradient steps on ``u`` then change ``x`` smoothly, as in "Large
Steps in Inverse Rendering of Geometry" (Nicolet et al. 2021), whose optimiser
(``largesteps.optimize.AdamUniform``) is used.

The solve uses Jacobi sweeps from ``x = u``. With σ = 0.2 and at most six
neighbours each sweep shrinks the error by at least 1.2 / 2.2 in the max norm: in
float32 the solve reaches its precision after about 30 sweeps; the default is 40.
"""

from __future__ import annotations

import torch
from jaxtyping import Float, Int
from torch import Tensor

# torch.autograd.Function subclasses override forward/backward with explicit signatures
# pylint: disable=abstract-method,arguments-differ


@torch.no_grad()
def differential_parameter(
    x: Float[Tensor, "C 6"], rows: Int[Tensor, "E"], cols: Int[Tensor, "E"], sigma: float
) -> Float[Tensor, "C 6"]:
    """``u = (I + σ L) x`` for the neighbour pairs ``(rows, cols)``."""
    n = x.shape[0]
    neighbours = torch.zeros_like(x)
    neighbours.index_add_(0, rows, x[cols])
    degree = torch.zeros(n, 1, device=x.device)
    degree.index_add_(0, rows, torch.ones((len(rows), 1), device=x.device))
    return x + sigma * ((degree * x) - neighbours)


class JacobiSolver:
    """Solves ``(I + σ L) x = b`` with ``sweeps`` Jacobi sweeps from ``x = b``."""

    def __init__(
        self, rows: Int[Tensor, "E"], cols: Int[Tensor, "E"], n: int, sigma: float, sweeps: int
    ):
        values = torch.ones_like(rows, dtype=torch.float32)
        self.adjacency = torch.sparse_coo_tensor(
            torch.stack([rows, cols]), values, (n, n), device=rows.device
        ).coalesce()
        degree = torch.zeros(n, device=rows.device)
        degree.index_add_(0, rows, torch.ones_like(rows, dtype=torch.float32))
        self.sigma = sigma
        self.sweeps = sweeps
        self.inv_diag = (1.0 / (1.0 + sigma * degree)).unsqueeze(-1)

    def solve(self, b: Float[Tensor, "C K"]) -> Float[Tensor, "C K"]:
        """The solution for right-hand side ``b``."""
        x = b.clone()
        for _ in range(self.sweeps):
            neighbours = torch.sparse.mm(self.adjacency, x)  # pylint: disable=not-callable
            x = (b + self.sigma * neighbours) * self.inv_diag
        return x


class _Solve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, solver, mask):
        ctx.solver = solver
        ctx.mask = mask
        return solver.solve(u.contiguous())

    @staticmethod
    def backward(ctx, grad_output):
        grad = torch.nan_to_num(grad_output, nan=0.0, posinf=0.0, neginf=0.0)
        grad.mul_(ctx.mask)
        grad_input = ctx.solver.solve(grad.contiguous())
        grad_input.mul_(ctx.mask)
        return grad_input, None, None


def solve(
    u: Float[Tensor, "C 6"], solver: JacobiSolver, mask: Float[Tensor, "C 1"]
) -> Float[Tensor, "C 6"]:
    """The field ``x`` of the parameter ``u`` (differentiable).

    Gradients are cleared of NaN and infinite values and masked with ``mask``
    (1 for the corners that take part) before and after the solve.
    """
    return _Solve.apply(u, solver, mask)
