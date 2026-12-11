from __future__ import annotations
from dataclasses import dataclass, field
from torch import Tensor


@dataclass
class StepLog:
    asr_curve: list[bool] = field(default_factory=list)
    best_asr_curve: list[bool] = field(default_factory=list)
    best_pseudo_asr_curve: list[bool] = field(default_factory=list)
    mclf_curve: list[bool] = field(default_factory=list)
    sat_h_curve: list[bool] = field(default_factory=list)
    sat_g_curve: list[bool] = field(default_factory=list)
    norm_curve: list[bool] = field(default_factory=list)
    feas_curve: list[bool] = field(default_factory=list)
    n_queries: list[int] = field(default_factory=list)

    h_viol_mean: list[float] = field(default_factory=list)
    h_viol_max: list[float] = field(default_factory=list)
    g_viol_mean: list[float] = field(default_factory=list)
    g_viol_max: list[float] = field(default_factory=list)
    f_margin: list[float] = field(default_factory=list)

    lambda_norm: list[float] = field(default_factory=list)
    vartheta_norm: list[float] = field(default_factory=list)
    mu_norm: list[float] = field(default_factory=list)
    rho_h_mean: list[float] = field(default_factory=list)
    rho_g_mean: list[float] = field(default_factory=list)
    rho_f_mean: list[float] = field(default_factory=list)

    zo_grad_norm: list[float] = field(default_factory=list)
    bandit_v_norm: list[float] = field(default_factory=list)
    bandit_alignment: list[float] = field(default_factory=list)
    obj_grad_norm: list[float] = field(default_factory=list)



@dataclass
class AttackResult:
    asr: bool
    best_asr_iter: int
    pseudo_asr: int
    delta: Tensor
    n_queries: int
    is_mclf: bool | None = None
    is_sat_h: bool | None = None
    is_sat_g: bool | None = None
    is_norm: bool | None = None
    logs: StepLog | None = None
