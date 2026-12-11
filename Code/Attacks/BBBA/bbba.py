import os
import torch
import torch.nn as nn

import sys
sys.path.append(os.path.dirname(os.getcwd()))

from Attacks.base import ConstrainedBBAttack
from Attacks.attack_result import StepLog


class BBBA(ConstrainedBBAttack):
    def __init__(self, model, constraint, alpha=0.01, epsilon=0.4, max_iter=30,
             is_UAP=False, is_CNN=False, device="cpu", **kwargs):
        super().__init__(model, constraint, alpha, epsilon, max_iter,
                         is_UAP, is_CNN, device, **kwargs)


    def zeroth(self, x, y, is_multi_cls=False, is_untargeted=True,
               target_y=None, log=False):
        x = x.to(self.device)
        self.set_vars(x, y, is_multi_cls, is_untargeted, target_y)
        delta = torch.zeros_like(x, device=self.device)
        test_delta = self.projectDelta(delta.clone())
        logs = StepLog() if log else None
        zo_epsilon = 0.01
        if log:
            self.logStep(x, delta, logs, i=-1)
            logs.zo_grad_norm.append(0.0)

        for i in range(self.max_iter):
            m = 1
            bo_grad = torch.zeros_like(delta)

            for _ in range(m):
                u = torch.randn_like(delta)
                u = u / torch.norm(u, dim=1, keepdim=True).clamp(min=1e-6)
                q1 = delta + zo_epsilon * u
                q2 = delta - zo_epsilon * u
                x_adv1 = torch.add(x, q1)
                x_adv2 = torch.add(x, q2)
                if self.is_CNN:
                    x_adv1 = x_adv1.reshape(-1, 1, self.constraint.feat_count)
                    x_adv2 = x_adv2.reshape(-1, 1, self.constraint.feat_count)
                pred1 = self.model(x_adv1)
                pred2 = self.model(x_adv2)
                self.n_queries += 2

                if is_multi_cls:
                    L1 = self.f_max_multi_cls(pred1, true_y=y, target_y=target_y)
                    L2 = self.f_max_multi_cls(pred2, true_y=y, target_y=target_y)
                else:
                    L1 = nn.BCEWithLogitsLoss()(pred1, y.float())
                    L2 = nn.BCEWithLogitsLoss()(pred2, y.float())
                if not (torch.isnan(L1).any() or torch.isnan(L2).any()):
                    diff = L1 - L2
                    bo_grad += diff / (2 * zo_epsilon) * u
                else:
                    print("inf")
                    continue

            bo_grad /= m
            if log:
                logs.zo_grad_norm.append(torch.norm(bo_grad, dim=1).mean().item())
            bo_grad = bo_grad / torch.norm(bo_grad, dim=1, keepdim=True).clamp(min=1e-6)
            delta = delta + self.alpha * bo_grad * self.constraint.feat_mask

            test_delta = delta.detach().clone()
            test_delta = self.projectDelta(test_delta)

            self.logStep(x, test_delta, logs, i=i)

        return self.buildAttackResult(test_delta, logs)


    def bandit(self, x, y, is_multi_cls=False, is_untargeted=True,
            target_y=None, log=False):
        x = x.to(self.device)
        self.set_vars(x, y, is_multi_cls, is_untargeted, target_y)
        delta = torch.zeros_like(x, device=self.device)
        test_delta = self.projectDelta(delta.clone())
        logs = StepLog() if log else None
        zo_epsilon = 0.01
        v = torch.zeros_like(delta)
        if log:
            self.logStep(x, delta, logs, i=-1)
            logs.bandit_v_norm.append(0.0)
            logs.bandit_alignment.append(0.0)

        for i in range(self.max_iter):
            m = 1
            bo_grad = torch.zeros_like(delta)

            v = v / torch.norm(v, dim=1, keepdim=True).clamp(min=1e-6)
            for _ in range(m):
                u = torch.randn_like(delta)
                u = u / torch.norm(u, dim=1, keepdim=True).clamp(min=1e-6)
                q1 = v + u
                q2 = v - u
                x_adv1 = torch.add(x, delta + zo_epsilon * q1)
                x_adv2 = torch.add(x, delta + zo_epsilon * q2)
                if self.is_CNN:
                    x_adv1 = x_adv1.reshape(-1, 1, self.constraint.feat_count)
                    x_adv2 = x_adv2.reshape(-1, 1, self.constraint.feat_count)
                pred1 = self.model(x_adv1)
                pred2 = self.model(x_adv2)
                self.n_queries += 2

                if is_multi_cls:
                    L1 = self.f_max_multi_cls(pred1, true_y=y, target_y=target_y)
                    L2 = self.f_max_multi_cls(pred2, true_y=y, target_y=target_y)
                else:
                    L1 = nn.BCEWithLogitsLoss()(pred1, y.float())
                    L2 = nn.BCEWithLogitsLoss()(pred2, y.float())
                if not (torch.isnan(L1).any() or torch.isnan(L2).any()):
                    diff = (L2 - L1)
                    bo_grad += diff / (2 * zo_epsilon) * u
                else:
                    print("inf")
                    continue

            bo_grad /= m
            if log:
                logs.bandit_v_norm.append(torch.norm(v, dim=1).mean().item())
                logs.bandit_alignment.append(
                    torch.nn.functional.cosine_similarity(
                        v.flatten(),
                        bo_grad.flatten(),
                        dim=0
                    ).item()
                )
            v = v - bo_grad / torch.norm(bo_grad, dim=1, keepdim=True).clamp(min=1e-6)
            delta = delta + self.alpha * v * self.constraint.feat_mask

            test_delta = delta.detach().clone()
            test_delta = self.projectDelta(test_delta)

            self.logStep(x, test_delta, logs, i=i)

        return self.buildAttackResult(test_delta, logs)
