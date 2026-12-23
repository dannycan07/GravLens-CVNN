"""Checks on lens_qnn.py: python test_lens_qnn.py (a few seconds)."""
import functools
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lens_qnn as L  # noqa: E402

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
lo, hi = torch.tensor([.15, .3, -.53, -.53]), torch.tensor([1.6, 1., .53, .53])
psi = torch.randn(4, 32, 8, dtype=torch.complex128)
psi = psi / psi.flatten(1).norm(dim=1)[:, None, None]


def dbl(m):
    return m.double()


def test_unitary():
    U = dbl(L.QNNEquivariant(3, lo, hi)).unitary()
    assert (U @ U.mH - torch.eye(32)).abs().max() < 1e-12


def test_equivariance():
    al = 0.7
    R = torch.polar(torch.ones(8), al * torch.arange(8.))
    for m in (L.QNNEquivariant(3, lo, hi), L.QuadraticEquivariant(3, lo, hi)):
        a, b = [dbl(m)(x) * (hi - lo) + lo for x in (psi, psi * R)]
        ea, eb = torch.complex(a[:, 2], a[:, 3]), torch.complex(b[:, 2], b[:, 3])
        assert (a[:, :2] - b[:, :2]).abs().max() < 1e-12
        assert (eb - ea * torch.polar(torch.tensor(1.), torch.tensor(2 * al))).abs().max() < 1e-12


def test_generic_against_dense():
    g = dbl(L.QNNGeneric(2, lo, hi))
    phi, b = psi.reshape(-1, 256), L.bits(8)
    for w in g.w:
        G = L.zyz(w[0], w[1], w[2])
        phi = phi @ functools.reduce(torch.kron, [G[j] for j in range(8)]).T
        for i in range(8):
            phi = phi * (1 - 2. * (b[:, i] * b[:, (i + 1) % 8]))
    I, X, s = torch.eye(2) + 0j, torch.tensor([[0, 1], [1, 0]]) + 0j, L.z_signs(8).double()
    ex = torch.stack([(phi.conj() * (phi @ functools.reduce(
        torch.kron, [X if k == j else I for k in range(8)]).T)).sum(1).real for j in range(8)], 1)
    p = phi.abs() ** 2
    ref = g.head(torch.cat([p @ s, ex, p @ (s[:, :4] * s[:, 4:])], 1))
    assert (ref - g(psi)).abs().max() < 1e-12


def test_gradients():
    """Autograd against central differences, every circuit parameter."""
    for m in (L.QNNEquivariant(2, lo, hi), L.QNNGeneric(2, lo, hi)):
        m = dbl(m)
        f = lambda: (m(psi) ** 2).sum()
        ps = [p for n, p in m.named_parameters() if not n.startswith("head")]
        for p, g in zip(ps, torch.autograd.grad(f(), ps)):
            with torch.no_grad():
                for i in range(p.numel()):
                    v = p.view(-1)
                    v[i] += 1e-5; up = f()
                    v[i] -= 2e-5; dn = f()
                    v[i] += 1e-5
                    assert abs((up - dn) / 2e-5 - g.view(-1)[i]) < 1e-7


if __name__ == "__main__":
    for k, t in list(globals().items()):
        if k.startswith("test_"):
            t()
            print("ok", k)
