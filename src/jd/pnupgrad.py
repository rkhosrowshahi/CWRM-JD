from typing import Literal

import torch
from torch import Tensor

from torchjd.aggregation import ConstantWeighting, GramianWeightedAggregator, MeanWeighting, Weighting
from torchjd.linalg import PSDMatrix

from .nupgrad import normalize, normalize_by_min_l2_norm, project_weights, regularize


class PNUPGrad(GramianWeightedAggregator):
    """
    :class:`~torchjd.aggregation.Aggregator` Probabilistic Normalized UPGrad

    :param pref_vector: The preference vector used to combine the projected rows. If not provided,
        defaults to the simple averaging of the projected rows.
    :param norm_eps: A small value to avoid division by zero when normalizing.
    :param reg_eps: A small value to add to the diagonal of the gramian of the matrix. Due to
        numerical errors when computing the gramian, it might not exactly be positive definite.
        This issue can make the optimization fail. Adding ``reg_eps`` to the diagonal of the gramian
        ensures that it is positive definite.
    :param solver: The solver used to optimize the underlying optimization problem.

    .. admonition::
        Example

        Use UPGrad to aggregate a matrix.

        >>> from torch import tensor
        >>> from torchjd.aggregation import UPGrad
        >>>
        >>> A = UPGrad()
        >>> J = tensor([[-4., 1., 1.], [6., 1., 1.]])
        >>>
        >>> A(J)
        tensor([0.2929, 1.9004, 1.9004])
    """

    def __init__(
        self,
        pref_vector: Tensor | None = None,
        prob: float = 0.5,
        norm_eps: float = 0.0001,
        reg_eps: float = 0.0001,
        solver: Literal["quadprog"] = "quadprog",
    ):
        weighting = MeanWeighting() if pref_vector is None else ConstantWeighting(pref_vector)
        self._pref_vector = pref_vector
        self._prob = prob
        self._norm_eps = norm_eps
        self._reg_eps = reg_eps
        self._solver = solver

        super().__init__(
            _PNUPGradWrapper(weighting, prob=prob, norm_eps=norm_eps, reg_eps=reg_eps, solver=solver)
        )

    @torch.no_grad()
    def forward(self, matrix: Tensor) -> Tensor:
        return super().forward(matrix)

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(pref_vector={repr(self._pref_vector)}, prob={self._prob}, norm_eps="
            f"{self._norm_eps}, reg_eps={self._reg_eps}, solver={repr(self._solver)})"
        )

    def __str__(self) -> str:
        name = "PNUPGrad"
        if self._pref_vector is None:
            return name
        return f"{name}({self._pref_vector.tolist()})"


class _PNUPGradWrapper(Weighting[PSDMatrix]):
    """
    Wrapper of :class:`~torchjd.aggregation.Weighting` that changes the weights
    vector such that each weighted row is projected onto the dual cone of all rows.

    :param weighting: The wrapped weighting.
    :param prob: The probability of using the normalized gramian.
    :param norm_eps: A small value to avoid division by zero when normalizing.
    :param reg_eps: A small value to add to the diagonal of the gramian of the matrix. Due to
        numerical errors when computing the gramian, it might not exactly be positive definite.
        This issue can make the optimization fail. Adding ``reg_eps`` to the diagonal of the gramian
        ensures that it is positive definite.
    :param solver: The solver used to optimize the underlying optimization problem.
    """

    def __init__(
        self,
        weighting: Weighting[PSDMatrix],
        prob: float,
        norm_eps: float,
        reg_eps: float,
        solver: Literal["quadprog"],
    ):
        super().__init__()
        self.weighting = weighting
        self.prob = prob
        self.norm_eps = norm_eps
        self.reg_eps = reg_eps
        self.solver = solver

    @torch.no_grad()
    def forward(self, gramian: Tensor) -> Tensor:
        U = torch.diag(self.weighting(gramian))
        if torch.rand(1).item() < self.prob:
            G = regularize(normalize(gramian, self.norm_eps), self.reg_eps)
        else:
            G = regularize(normalize_by_min_l2_norm(gramian, self.norm_eps), self.reg_eps)
        W = project_weights(U, G, self.solver)
        return torch.sum(W, dim=0)
