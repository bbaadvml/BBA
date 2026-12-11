import os
import torch
import time


def multi_cls_classify(model, x, delta, is_untargeted=True, true_y=None, target_y=None):
    pred = torch.argmax(model(x + delta), dim=1)
    if is_untargeted:
        temp = pred.eq(true_y.flatten())
        return temp.logical_not().int().reshape(-1, 1)
    else:
        temp = pred.eq(target_y.flatten())
        return temp.int().reshape(-1, 1)

def classify(model, x, is_CNN):
    if is_CNN: x = x.reshape(x.shape[0], 1, x.shape[1])
    pred = model(x)
    return torch.ge(pred, 0).int()


def isAtkSucc(x, delta, model, constraint, epsilon, is_CNN, is_multi_cls=False, is_untargeted=True, true_y=None, target_y=None):
    if is_multi_cls: is_misclasified = multi_cls_classify(model, x, delta, is_untargeted=is_untargeted, true_y=true_y, target_y=target_y)
    else: is_misclasified = (classify(model, x, is_CNN) != classify(model, torch.add(x, delta), is_CNN))
    is_satisfy_cons = constraint.is_satisfy_cons(torch.add(x, delta))
    is_norm_valid = torch.le(torch.norm(delta, dim=1), epsilon).reshape(-1, 1)
    return torch.logical_and(torch.logical_and( is_misclasified, is_satisfy_cons), is_norm_valid)


def atkSuccComponents(x, delta, model, constraint, epsilon, is_CNN, is_multi_cls=False, is_untargeted=True, true_y=None, target_y=None):
    if is_multi_cls: is_misclassified = multi_cls_classify(model, x, delta, is_untargeted=is_untargeted, true_y=true_y, target_y=target_y)
    else: is_misclassified = (classify(model, x, is_CNN) != classify(model, torch.add(x, delta), is_CNN))
    is_satisfy_h = constraint.is_satisfy_h(torch.add(x, delta))
    is_satisfy_g = constraint.is_satisfy_g(torch.add(x, delta))
    is_norm_valid = torch.le(torch.norm(delta, dim=1, keepdim=True), epsilon)
    return is_misclassified, is_satisfy_h, is_satisfy_g, is_norm_valid


def perConstraintViol(x, delta, constraint):
    with torch.no_grad():
        x_adv = torch.add(x, delta)
        h_viol = torch.relu(constraint.evaluate_h(x_adv) - constraint.slack_h)
        g_viol = torch.relu(constraint.evaluate_g(x_adv) - constraint.slack_g)
        return h_viol, g_viol
