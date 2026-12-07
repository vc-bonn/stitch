"""Structure tensors, their Cholesky factors and main directions (CPU)."""

# pylint: disable=missing-function-docstring

import torch

from stitch import tensors


def to_matrix(s: torch.Tensor) -> torch.Tensor:
    xx, yy, zz, xy, xz, yz = s.unbind(-1)
    return torch.stack(
        [
            torch.stack([xx, xy, xz], -1),
            torch.stack([xy, yy, yz], -1),
            torch.stack([xz, yz, zz], -1),
        ],
        dim=-2,
    )


def random_spd(n: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(n, 3, 3, generator=g, dtype=torch.float64)
    m = a @ a.transpose(1, 2) + 0.1 * torch.eye(3, dtype=torch.float64)
    return torch.stack(
        [m[:, 0, 0], m[:, 1, 1], m[:, 2, 2], m[:, 0, 1], m[:, 0, 2], m[:, 1, 2]], dim=-1
    )


def test_from_direction_is_the_outer_product():
    d = torch.nn.functional.normalize(torch.randn(20, 3, dtype=torch.float64), dim=-1)
    m = to_matrix(tensors.from_direction(d))
    torch.testing.assert_close(m, d.unsqueeze(-1) * d.unsqueeze(-2))


def test_cholesky_round_trip():
    s = random_spd(100)
    l = tensors.to_cholesky(s)
    torch.testing.assert_close(tensors.from_cholesky(l), s)
    # |L|² is the trace of S
    torch.testing.assert_close((l**2).sum(-1), s[:, :3].sum(-1))


def test_cholesky_of_singular_tensors():
    d = torch.nn.functional.normalize(torch.randn(50, 3, dtype=torch.float64), dim=-1)
    s = tensors.from_direction(d)
    back = tensors.from_cholesky(tensors.to_cholesky(s))
    # the clamped diagonal (1e-4) changes the tensor by at most ~1e-4 relative
    assert torch.isfinite(back).all()
    torch.testing.assert_close(back, s, atol=3e-4, rtol=0)
    zero = tensors.to_cholesky(torch.zeros(1, 6, dtype=torch.float64))
    assert torch.isfinite(zero).all()


def test_main_direction_matches_eigh():
    g = torch.Generator().manual_seed(1)
    # well separated eigenvalues: power iteration converges in a few steps
    a = torch.randn(30, 3, 3, generator=g, dtype=torch.float64)
    q, _ = torch.linalg.qr(a)  # pylint: disable=not-callable
    m = q @ torch.diag(torch.tensor([1.0, 0.05, 0.01], dtype=torch.float64)) @ q.transpose(1, 2)
    s = torch.stack(
        [m[:, 0, 0], m[:, 1, 1], m[:, 2, 2], m[:, 0, 1], m[:, 0, 2], m[:, 1, 2]], dim=-1
    )
    d = tensors.main_direction(s.float(), iterations=10)  # the package works in float32
    expected = q[:, :, 0].float()
    cos = (d * expected).sum(-1).abs()
    assert torch.all(cos > 1 - 1e-5)


def test_main_direction_of_zero_is_zero():
    d = tensors.main_direction(torch.zeros(3, 6))
    assert torch.all(d == 0)


def test_main_direction_from_start_vector():
    s = tensors.from_direction(torch.tensor([[0.0, 1.0, 0.0]]))
    d = tensors.main_direction(s, start=torch.tensor([[0.0, -1.0, 0.0]]), iterations=1)
    torch.testing.assert_close(d, torch.tensor([[0.0, -1.0, 0.0]]))


def test_trace_normalize_only_on_mask():
    l = tensors.to_cholesky(random_spd(10)).float()
    before = l.clone()
    mask = torch.zeros(10, dtype=torch.bool)
    mask[::2] = True
    tensors.trace_normalize_(l, mask)
    torch.testing.assert_close(l[mask].norm(dim=-1), torch.ones(5), atol=1e-6, rtol=0)
    assert torch.equal(l[~mask], before[~mask])
