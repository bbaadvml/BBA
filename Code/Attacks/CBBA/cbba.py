import os
import torch
import sys
sys.path.append(os.path.dirname(os.getcwd()))
from Attacks.base import ConstrainedBBAttack
from Attacks.attack_result import StepLog


class CBBA(ConstrainedBBAttack):
    def __init__(self, model, constraint, alpha=0.01, epsilon=0.4, max_iter=30,
             device="cpu", is_CNN=False, dual_max=1e3, dual_init=0.0, tau=0.1,
             schedule="additive", eta=0.5, rho_lo=1e-2, rho_hi=1e4,
             up_freq=20, prior_lr=1.0, prior_decay=0.9, **kwargs):
        super().__init__(model, constraint, alpha, epsilon, max_iter,
                         is_CNN=is_CNN, device=device, **kwargs)
        self.dual_max = dual_max
        self.dual_init = dual_init
        self.tau = tau
        self.eta = eta
        self.rho_lo = rho_lo
        self.rho_hi = rho_hi
        self.prior_lr = prior_lr
        self.prior_decay = prior_decay
        self.schedule = schedule
        self.update_frequency_r = up_freq
        if self.schedule == "multiplicative" and self.tau < 1.0:
            raise ValueError(f"tau={self.tau}: multiplicative schedule must be >= 1.0")
        if self.schedule == "additive" and self.tau >= 1.0:
            raise ValueError(f"tau={self.tau}: should be a small increment e.g. 0.1")


    def set_vars(self, x, y, is_multi_cls=False, is_untargeted=True, target_y=None):
        super().set_vars(x, y, is_multi_cls, is_untargeted, target_y)
        self.delta = torch.zeros_like(x, device=self.device)
        self.lambdaa = torch.rand(x.shape[0], self.constraint.lcons_count,
                        device=self.device) * self.dual_init
        self.vartheta = torch.rand(x.shape[0], self.constraint.nlcons_count,
                        device=self.device) * self.dual_init
        self.mu = torch.rand(x.shape[0], 1, device=self.device) * self.dual_init
        self.b_f = -1e-8 * torch.ones_like(self.mu)
        self._calibrate_b_f_mc()
        self.rho_h = torch.ones_like(self.lambdaa)
        self.rho_g = torch.ones_like(self.vartheta)
        self.rho_f = torch.ones_like(self.mu)
        self.h_prev = torch.zeros_like(self.rho_h)
        self.g_prev = torch.zeros_like(self.rho_g)
        self.f_prev = torch.zeros_like(self.rho_f)
        self.last_f_margin = None
        self.eps = 1e-8


    def objective(self, x, delta):
        H_vals = self.H(x, delta)
        G_vals = self.G(x, delta)
        F_vals = self.F(x, delta)
        return (
            0.5 * torch.square(torch.norm(delta, dim=1))
            + torch.sum(self.lambdaa * H_vals, dim=1)
            + torch.sum(self.vartheta * G_vals, dim=1)
            + torch.sum(self.mu * F_vals, dim=1)
            + torch.sum(0.5 * self.rho_h * H_vals ** 2, dim=1)
            + torch.sum(0.5 * self.rho_g * G_vals ** 2, dim=1)
            + torch.sum(0.5 * self.rho_f * F_vals ** 2, dim=1)
        )


    def H(self, x, delta):
        return torch.max(
            self.constraint.evaluate_h(torch.add(x, delta)),
            -self.lambdaa / self.rho_h)


    def G(self, x, delta):
        return torch.max(
            self.constraint.evaluate_g(torch.add(x, delta)),
            -self.vartheta / self.rho_g)


    def _f_margin_raw(self, x, delta):
        g = self.gamma_mc
        x_adv = torch.add(x, delta)
        if self.is_multi_cls:
            logits = self.model(x_adv)
            masked = logits.clone()
            idx = torch.arange(x.size(0), device=self.device)
            cls = self.y.squeeze().long() if self.is_untargeted \
                    else self.target_y.squeeze().long()
            masked[idx, cls] = -float('inf')
            others_logit = g * torch.logsumexp(masked / g, dim=1, keepdim=True)
            logits_cls = logits[idx, cls].unsqueeze(1)
            return logits_cls - others_logit if self.is_untargeted \
                    else others_logit - logits_cls
        else:
            if self.is_CNN:
                x_adv = x_adv.reshape(x_adv.shape[0], 1, self.constraint.feat_count)
            return self.y * self.model(x_adv)


    def F(self, x, delta):
        self.last_f_margin = self._f_margin_raw(x, delta)
        if self.is_multi_cls:
            b_f_mc = -abs(self.b_f_margin_mc) * torch.ones_like(self.mu)
            return torch.max(torch.tanh(self.last_f_margin - b_f_mc),
                             -self.mu / self.rho_f)
        else:
            return torch.max(self.last_f_margin - self.b_f,
                             -self.mu / self.rho_f)


    def zeroth(self, x, y, is_multi_cls=False, is_untargeted=True,
           target_y=None, log=False):
        x = x.to(self.device)
        self.set_vars(x, y, is_multi_cls, is_untargeted, target_y)
        test_delta = self.projectDelta(self.delta.clone())
        logs = StepLog() if log else None
        zo_epsilon = 0.01
        if log:
            self.F(x, self.delta)
            self.logStep(x, test_delta, logs, i=-1)
            self.logConstraintDetails(x, self.delta, logs)
            logs.zo_grad_norm.append(0.0)

        for i in range(self.max_iter):
            m = 1
            bo_grad = torch.zeros_like(self.delta)

            for _ in range(m):
                u = torch.randn_like(self.delta)
                u = u / torch.norm(u, dim=1, keepdim=True).clamp(min=1e-6)
                bo1 = self.objective(x, self.delta + zo_epsilon * u)
                bo2 = self.objective(x, self.delta - zo_epsilon * u)
                self.n_queries += 4
                if not (torch.isnan(bo1).any() or torch.isnan(bo2).any()):
                    diff = bo1 - bo2
                    bo_grad += diff / (2 * zo_epsilon) * u
                else:
                    print("inf")
                    continue

            bo_grad /= m
            if log:
                logs.zo_grad_norm.append(torch.norm(bo_grad, dim=1).mean().item())
            bo_grad = bo_grad / torch.norm(bo_grad, dim=1, keepdim=True).clamp(min=1e-6)
            self.delta -= self.alpha * bo_grad * self.constraint.feat_mask

            h_curr = self.H(x, self.delta).detach()
            g_curr = self.G(x, self.delta).detach()
            f_curr = self.F(x, self.delta).detach()

            self.lambdaa += self.rho_h * h_curr
            self.vartheta += self.rho_g * g_curr
            self.mu += self.rho_f * f_curr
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

            test_delta = self.delta.detach().clone()
            test_delta = self.projectDelta(test_delta)

            if torch.isnan(test_delta).any():
                break

            self.logStep(x, test_delta, logs, i=i)
            if logs is not None:
                self.logConstraintDetails(x, test_delta, logs)

        return self.buildAttackResult(test_delta, logs)


    def bandit(self, x, y, is_multi_cls=False, is_untargeted=True, target_y=None, log=False):
        x = x.to(self.device)
        self.set_vars(x, y, is_multi_cls, is_untargeted, target_y)
        test_delta = self.projectDelta(self.delta.clone())
        v = torch.zeros_like(self.delta)
        zo_epsilon = 0.01
        logs = StepLog() if log else None
        if log:
            self.F(x, self.delta)
            self.logStep(x, test_delta, logs, i=-1)
            self.logConstraintDetails(x, self.delta, logs)
            logs.bandit_v_norm.append(0.0)
            logs.bandit_alignment.append(0.0)

        for i in range(self.max_iter):
            m = 1
            bo_grad = torch.zeros_like(self.delta)

            v = v / torch.norm(v, dim=1, keepdim=True).clamp(min=1e-6)
            for _ in range(m):
                u = torch.randn_like(self.delta)
                u = u / torch.norm(u, dim=1, keepdim=True).clamp(min=1e-6)
                q1 = v + u
                q2 = v - u
                bo1 = self.objective(x, self.delta + zo_epsilon * q1)
                bo2 = self.objective(x, self.delta + zo_epsilon * q2)
                self.n_queries += 4
                if not (torch.isnan(bo1).any() or torch.isnan(bo2).any()):
                    diff = bo2 - bo1
                    bo_grad += diff / (2 * zo_epsilon) * u
                else:
                    continue

            bo_grad /= m
            if log:
                logs.bandit_v_norm.append(torch.norm(v, dim=1).mean().item())
                logs.bandit_alignment.append(torch.nn.functional.cosine_similarity(
                    v.flatten(), bo_grad.flatten(), dim=0).item())
            v = v - bo_grad / torch.norm(bo_grad, dim=1, keepdim=True).clamp(min=1e-6)
            self.delta -= self.alpha * v * self.constraint.feat_mask

            h_curr = self.H(x, self.delta).detach()
            g_curr = self.G(x, self.delta).detach()
            f_curr = self.F(x, self.delta).detach()

            self.lambdaa += self.rho_h * h_curr
            self.vartheta += self.rho_g * g_curr
            self.mu += self.rho_f * f_curr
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


            test_delta = self.delta.detach().clone()
            test_delta = self.projectDelta(test_delta)

            if torch.isnan(test_delta).any():
                break

            self.logStep(x, test_delta, logs, i=i)
            if logs is not None:
                self.logConstraintDetails(x, test_delta, logs)

        return self.buildAttackResult(test_delta, logs)
