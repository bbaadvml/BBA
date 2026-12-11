import os
import torch
import sys
sys.path.append(os.path.dirname(os.getcwd()))
from Attacks.base import ConstrainedBBAttack
from Attacks.attack_result import StepLog


class CAP(ConstrainedBBAttack):
    def __init__(self, model, constraint, alpha=0.01, epsilon=0.4, max_iter=30,
            is_UAP=False, is_CNN=False, device="cpu", tau=0.1, up_freq=20,
            lr_primal=1e-2, lr_dual=1e-2, dual_init=0.0, rho_init=1.0, eta=0.5,
            rho_lo=1e-2, rho_hi=1e4, schedule="additive", dual_max=1e3, **kwargs):
        super().__init__(model, constraint, alpha, epsilon, max_iter,
                         is_UAP, is_CNN, device, **kwargs)
        self.slack_h = self.constraint.slack_h.to(self.device)
        self.slack_g = self.constraint.slack_g.to(self.device)
        self.tau = tau
        self.update_frequency_r = up_freq
        self.lr_primal = lr_primal
        self.lr_dual = lr_dual
        self.dual_init = dual_init
        self.rho_init = rho_init
        self.eta = eta
        self.rho_lo = rho_lo
        self.rho_hi = rho_hi
        self.schedule = schedule
        self.dual_max = dual_max
        if self.schedule == "multiplicative" and self.tau < 1.0:
            raise ValueError(f"tau={self.tau}: multiplicative schedule must be >= 1.0")
        if self.schedule == "additive" and self.tau >= 1.0:
            raise ValueError(f"tau={self.tau}: it should be a small increment e.g. 0.1")


    def set_vars(self, x, y, is_multi_cls=False, is_untargeted=True, target_y=None):
        super().set_vars(x, y, is_multi_cls, is_untargeted, target_y)
        self.x = x
        self.x_adv = None
        self.n = x.shape[0] if x.ndim > 1 else 1
        self.d = x[0].numel() if x.ndim > 1 else x.numel()
        self.delta = torch.nn.Parameter(torch.zeros(1, self.d, device=self.device))
        self.optimizer_delta = torch.optim.Adam([self.delta],
                                lr=self.lr_primal, amsgrad=True)
        self.lambdaa = torch.ones(self.n, self.constraint.lcons_count,
                                  device=self.device) * self.dual_init
        self.vartheta = torch.ones(self.n, self.constraint.nlcons_count,
                                   device=self.device) * self.dual_init
        self.mu = torch.ones(self.n, 1, device=self.device) * self.dual_init
        self.b_f = -1e-8 * torch.ones_like(self.mu)
        self._calibrate_b_f_mc()
        self.rho_h = torch.full_like(self.lambdaa, self.rho_init)
        self.rho_g = torch.full_like(self.vartheta, self.rho_init)
        self.rho_f = torch.full_like(self.mu, self.rho_init)
        self.h_prev = torch.zeros_like(self.rho_h)
        self.g_prev = torch.zeros_like(self.rho_g)
        self.f_prev = torch.zeros_like(self.rho_f)
        self.last_f_margin = None
        self.best_delta = self.delta.detach().clone()
        self.eps = 1e-8


    def _refreshXAdv(self, delta=None):
        d = delta if delta is not None else self.delta
        self.x_adv = self.x + d


    def CAPx_objective(self):
        self._refreshXAdv()
        h_plus_vals = self.h_plus()
        g_plus_vals = self.g_plus()
        f_plus_vals = self.f_plus()

        assert self.lambdaa.shape == h_plus_vals.shape
        assert self.vartheta.shape == g_plus_vals.shape
        assert self.mu.shape == f_plus_vals.shape

        return (
            0.5 * torch.square(torch.norm(self.delta, dim=1))
            + torch.sum(self.lambdaa * h_plus_vals, dim=1)
            + torch.sum(self.vartheta * g_plus_vals, dim=1)
            + torch.sum(self.mu * f_plus_vals, dim=1)
            + torch.sum(0.5 * self.rho_h * h_plus_vals ** 2, dim=1)
            + torch.sum(0.5 * self.rho_g * g_plus_vals ** 2, dim=1)
            + torch.sum(0.5 * self.rho_f * f_plus_vals ** 2, dim=1)
        )


    def h_plus(self):
        h_vals = self.constraint.evaluate_h(self.x_adv)
        assert h_vals.shape == self.lambdaa.shape
        return torch.max(h_vals, -self.lambdaa / self.rho_h)


    def g_plus(self):
        g_vals = self.constraint.evaluate_g(self.x_adv)
        assert g_vals.shape == self.vartheta.shape
        return torch.max(g_vals, -self.vartheta / self.rho_g)


    def _f_margin_raw(self):
        g = self.gamma_mc
        if self.is_multi_cls:
            logits = self.model(self.x_adv)
            masked = logits.clone()
            idx = torch.arange(self.x.size(0), device=self.device)
            cls = self.y.squeeze().long() if self.is_untargeted \
                    else self.target_y.squeeze().long()
            masked[idx, cls] = -float('inf')
            others_logit = g * torch.logsumexp(masked / g, dim=1, keepdim=True)
            logits_cls = logits[idx, cls].unsqueeze(1)
            return logits_cls - others_logit if self.is_untargeted \
                    else others_logit - logits_cls
        else:
            x_d = self.x_adv
            if self.is_CNN:
                x_d = x_d.reshape(x_d.shape[0], 1, self.constraint.feat_count)
            return self.y * self.model(x_d)


    def f_plus(self):
        self.last_f_margin = self._f_margin_raw()
        if self.is_multi_cls:
            b_f_mc = -abs(self.b_f_margin_mc) * torch.ones_like(self.mu)
            f_vals = torch.tanh(self.last_f_margin - b_f_mc)
        else:
            f_vals = self.last_f_margin - self.b_f
        assert f_vals.shape == self.mu.shape
        return torch.max(f_vals, -self.mu / self.rho_f)


    def _updatePrimal(self, objective):
        self.optimizer_delta.zero_grad()
        objective_grad = torch.autograd.grad(objective, self.delta)[0].detach().clone()
        self.obj_grad_norm = torch.norm(objective_grad, dim=1).mean().item()
        objective_grad = objective_grad / torch.norm(objective_grad,
                dim=1, keepdim=True).clamp(min=1e-6)
        self.delta.grad = objective_grad * self.constraint.feat_mask
        self.optimizer_delta.step()


    def _evalConstraints(self):
        with torch.no_grad():
            self._refreshXAdv(self.delta.data)
            h = self.h_plus().clone()
            g = self.g_plus().clone()
            f = self.f_plus().clone()
        return h, g, f


    def _updateDualsNPenalty(self, i, h_curr, g_curr, f_curr):
        lr_dual_t = self.lr_dual / (i + 1) ** 0.5
        with torch.no_grad():
            self.lambdaa += lr_dual_t * self.rho_h * h_curr
            self.vartheta += lr_dual_t * self.rho_g * g_curr
            self.mu += lr_dual_t * self.rho_f * f_curr
            self.lambdaa.clamp_(min=0.0, max=self.dual_max)
            self.vartheta.clamp_(min=0.0, max=self.dual_max)
            self.mu.clamp_(min=0.0, max=self.dual_max)

        if i % self.update_frequency_r == self.update_frequency_r - 1:

            threshold_h = self.eta * torch.abs(self.h_prev).clamp(min=self.eps)
            threshold_g = self.eta * torch.abs(self.g_prev).clamp(min=self.eps)
            threshold_f = self.eta * torch.abs(self.f_prev).clamp(min=self.eps)

            violated_h = torch.abs(h_curr) > threshold_h
            violated_g = torch.abs(g_curr) > threshold_g
            violated_f = torch.abs(f_curr) > threshold_f

            if self.schedule == "additive":
                self.rho_h[violated_h] += self.tau
                self.rho_g[violated_g] += self.tau
                self.rho_f[violated_f] += self.tau
            else:
                self.rho_h[violated_h] *= self.tau
                self.rho_g[violated_g] *= self.tau
                self.rho_f[violated_f] *= self.tau

            self.rho_h.clamp_(min=self.rho_lo, max=self.rho_hi)
            self.rho_g.clamp_(min=self.rho_lo, max=self.rho_hi)
            self.rho_f.clamp_(min=self.rho_lo, max=self.rho_hi)
            self.h_prev.copy_(h_curr)
            self.g_prev.copy_(g_curr)
            self.f_prev.copy_(f_curr)


    def CAPx(self, x, y, is_multi_cls=False, is_untargeted=True,
             target_y=None, log=False):
        x, y = x.to(self.device), y.to(self.device).reshape(-1, 1)
        self.set_vars(x, y, is_multi_cls, is_untargeted, target_y)
        logs = StepLog() if log else None
        if log:
            test_delta = self.projectDelta(self.delta.detach().clone())
            self._evalConstraints()
            self.logStep(self.x, test_delta, logs, i=-1)
            self.logConstraintDetails(self.x, self.delta.detach(), logs)
            logs.obj_grad_norm.append(0.0)
        for i in range(self.max_iter):
            objective = self.CAPx_objective()
            self._updatePrimal(objective)
            h_curr, g_curr, f_curr = self._evalConstraints()
            self._updateDualsNPenalty(i, h_curr, g_curr, f_curr)
            raw_delta = self.delta.detach().clone()
            test_delta = self.projectDelta(raw_delta.clone())

            self.logStep(x, test_delta, logs, i=i)

            if logs is not None:
                self.logConstraintDetails(self.x, raw_delta, logs)
                logs.obj_grad_norm.append(self.obj_grad_norm)

        return self.buildAttackResult(self.delta.detach(), logs)
