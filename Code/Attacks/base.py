import torch
from Attacks.attack_result import AttackResult
from Attacks.utils import atkSuccComponents, perConstraintViol


class ConstrainedBBAttack:
    def __init__(self, model, constraint, alpha=0.01, epsilon=0.4, max_iter=300,
                 is_UAP=False, is_CNN=False, device="cpu",
                 gamma_mc=0.05, b_f_margin_mc=0.1, **kwargs):
        self.device = device
        self.model = model.to(self.device)
        self.model.eval()
        self.constraint = constraint
        self.alpha = torch.tensor(alpha, device=self.device)
        self.epsilon = torch.tensor(epsilon, device=self.device)
        self.max_iter = max_iter
        self.is_UAP = is_UAP
        self.is_CNN = is_CNN
        self.gamma_mc = gamma_mc
        self.b_f_margin_mc = b_f_margin_mc
        self.constraint.to_device(self.device)


    def _calibrate_b_f_mc(self):
        if getattr(self, "is_multi_cls", False):
            lin = [m for m in self.model.modules()
                   if isinstance(m, torch.nn.Linear)]
            C = lin[-1].out_features if lin else 0
            if C > 2:
                import math
                band = self.gamma_mc * math.log(C - 1)
                self.b_f_margin_mc = max(self.b_f_margin_mc, 1.3 * band)


    def set_vars(self, x, y, is_multi_cls=False, is_untargeted=True, target_y=None):
        self.x = x.to(self.device)
        self.is_multi_cls  = is_multi_cls
        self.is_untargeted = is_untargeted
        self.target_y = (target_y.to(self.device).long()
                          if target_y is not None else None)
        if not is_multi_cls:
            y_temp = y.clone()
            y_temp[y_temp == 0] = -1
            self.y = y_temp.to(self.device)
        else:
            self.y = y.to(self.device).long()

        self.n_queries = 0
        self.best_asr = False
        self.best_pseudo_asr = False
        self.best_score = -1
        self.best_asr_iter = -1
        self.best_mclf = False
        self.best_sat_h = False
        self.best_sat_g = False
        self.best_norm = False
        self.best_delta = None


    def scaleToEpsilon(self, delta):
        norm = torch.norm(delta, dim=1, keepdim=True).clamp(min=1e-6)
        return delta * (self.epsilon * (1 - 1e-6) / norm)


    def projectDelta(self, delta):
        return delta * (self.epsilon / (torch.norm(delta, dim=1, keepdim=True)
                + 1e-6).clamp(min=self.epsilon))


    def finalizeBest(self):
        if self.best_delta is None:
            return
        cand = self.scaleToEpsilon(self.best_delta)
        is_mclf, is_sat_h, is_sat_g, is_norm = atkSuccComponents(
            self.x, cand, self.model, self.constraint, self.epsilon,
            self.is_CNN, is_multi_cls=self.is_multi_cls,
            is_untargeted=self.is_untargeted,
            true_y=self.y, target_y=self.target_y)
        is_feas = is_sat_h & is_sat_g
        asr = bool((is_mclf & is_feas & is_norm).item())
        if asr and not self.best_asr:
            self.best_asr = True
            self.best_mclf = bool(is_mclf.item())
            self.best_sat_h = bool(is_sat_h.item())
            self.best_sat_g = bool(is_sat_g.item())
            self.best_norm = bool(is_norm.item())
            self.best_delta = cand.detach().clone()


    def updateBest(self, asr, is_mclf, is_sat_h, is_sat_g, is_norm, is_feas, delta, i):
        score = (16 * asr + 8 * is_mclf.int() + 4 * is_feas.int()
             + is_sat_h.int() + is_sat_g.int() + is_norm.int())
        if score > self.best_score:
            self.best_score = score
            if asr > self.best_asr:
                self.best_asr = asr
                self.best_asr_iter = i
            self.best_mclf = bool(is_mclf.item())
            self.best_sat_h = bool(is_sat_h.item())
            self.best_sat_g = bool(is_sat_g.item())
            self.best_norm = bool(is_norm.item())
            self.best_delta = delta.detach().clone()


    def logStep(self, x, delta, logs, i=None):
        is_mclf, is_sat_h, is_sat_g, is_norm = atkSuccComponents(
            x, delta, self.model, self.constraint, self.epsilon,
            self.is_CNN, is_multi_cls=self.is_multi_cls,
            is_untargeted=self.is_untargeted,
            true_y=self.y, target_y=self.target_y
        )
        is_feas = is_sat_h & is_sat_g
        asr = bool((is_mclf & is_feas & is_norm).item())
        pseudo_asr = bool((is_mclf & is_norm).item())
        self.best_pseudo_asr = self.best_pseudo_asr or pseudo_asr

        self.updateBest(asr, is_mclf, is_sat_h, is_sat_g, is_norm, is_feas, delta, i)

        if logs is not None:
            logs.asr_curve.append(asr)
            logs.best_asr_curve.append(self.best_asr)
            logs.best_pseudo_asr_curve.append(self.best_pseudo_asr)
            logs.mclf_curve.append(bool(is_mclf.item()))
            logs.sat_h_curve.append(bool(is_sat_h.item()))
            logs.sat_g_curve.append(bool(is_sat_g.item()))
            logs.norm_curve.append(bool(is_norm.item()))
            logs.feas_curve.append(bool(is_feas.item()))
            logs.n_queries.append(self.n_queries)


    def logConstraintDetails(self, x, delta, logs):
        h_viol, g_viol = perConstraintViol(x, delta, self.constraint)
        logs.h_viol_mean.append(h_viol.mean().item())
        logs.h_viol_max.append(h_viol.max().item())
        logs.g_viol_mean.append(g_viol.mean().item())
        logs.g_viol_max.append(g_viol.max().item())
        logs.f_margin.append(self.last_f_margin.mean().item())
        logs.lambda_norm.append(self.lambdaa.norm().item())
        logs.vartheta_norm.append(self.vartheta.norm().item())
        logs.mu_norm.append(self.mu.norm().item())
        logs.rho_h_mean.append(self.rho_h.mean().item())
        logs.rho_g_mean.append(self.rho_g.mean().item())
        logs.rho_f_mean.append(self.rho_f.mean().item())


    def buildAttackResult(self, fallback_delta, logs):
        self.finalizeBest()
        return AttackResult(
            asr = self.best_asr,
            pseudo_asr = self.best_pseudo_asr,
            delta = self.best_delta if self.best_delta is not None
                           else fallback_delta,
            n_queries = self.n_queries,
            best_asr_iter = self.best_asr_iter,
            is_mclf = self.best_mclf,
            is_sat_h = self.best_sat_h,
            is_sat_g = self.best_sat_g,
            is_norm= self.best_norm,
            logs = logs,
        )


    def f_max_multi_cls(self, logits, true_y=None, target_y=None):
        g = self.gamma_mc
        masked = logits.clone()
        idx = torch.arange(logits.size(0), device=self.device)
        if self.is_untargeted:
            masked[idx, true_y.squeeze().long()] = -float('inf')
            logits_y = logits[idx, true_y.squeeze().long()].unsqueeze(1)
            return -torch.tanh(
                logits_y - g * torch.logsumexp(masked / g, dim=1).unsqueeze(1))
        else:
            masked[idx, target_y.squeeze().long()] = -float('inf')
            logits_ty = logits[idx, target_y.squeeze().long()].unsqueeze(1)
            return -torch.tanh(
                g * torch.logsumexp(masked / g, dim=1).unsqueeze(1) - logits_ty)
