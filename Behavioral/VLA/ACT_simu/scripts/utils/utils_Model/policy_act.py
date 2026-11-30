"""@LiuXin--2024.08.23
    --对图片的处理方式添加了数据增强模式
       --翻转，明亮对比度...
       --将图片设置为224*224
    """

import torch.nn as nn
from torch.nn import functional as F
import torch

from .detr.main import build_ACT_model_and_optimizer
import IPython
e = IPython.embed

class ACTPolicy(nn.Module):

    def __init__(self, args_override):

        super().__init__()
        model, optimizer = build_ACT_model_and_optimizer(args_override)
        self.model = model
        self.optimizer = optimizer
        self.kl_weight = args_override['kl_weight']
        self.qpos_noise_std = args_override['qpos_noise_std']

        print(f'KL_weight{self.kl_weight}')


    def __call__(self, qpos, image, actions=None, is_pad=None):

        env_state = None

        if actions is not None:

            qpos += (self.qpos_noise_std ** 0.5) * torch.randn_like(qpos)

        if actions is not None:

            actions = actions[:, :self.model.num_queries]
            is_pad = is_pad[:, :self.model.num_queries]

            a_hat, is_pad_hat, (mu, logvar) = self.model(qpos, image, env_state, actions, is_pad)

            total_kld, dim_wise_kld, mean_kld = kl_divergence(mu, logvar)

            loss_dict = dict()

            all_l1 = F.l1_loss(actions, a_hat, reduction='none')

            l1 = (all_l1 * ~is_pad.unsqueeze(-1)).mean()
            loss_dict['l1'] = l1
            loss_dict['kl'] = total_kld[0]
            loss_dict['loss'] = loss_dict['l1'] + loss_dict['kl'] * self.kl_weight

            return loss_dict

        else:
            a_hat, _, (_, _) = self.model(qpos, image, env_state)
            return a_hat

    def configure_optimizers(self):
        return self.optimizer


def kl_divergence(mu, logvar):
    batch_size = mu.size(0)
    assert batch_size != 0
    if mu.data.ndimension() == 4:
        mu = mu.view(mu.size(0), mu.size(1))
    if logvar.data.ndimension() == 4:
        logvar = logvar.view(logvar.size(0), logvar.size(1))

    klds = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    total_kld = klds.sum(1).mean(0, True)
    dimension_wise_kld = klds.mean(0)
    mean_kld = klds.mean(1).mean(0, True)

    return total_kld, dimension_wise_kld, mean_kld

class MACTPolicy(nn.Module):

    def __init__(self, args_override):
        super().__init__()
        model, optimizer = build_ACT_model_and_optimizer(args_override)
        self.model = model
        self.optimizer = optimizer
        self.kl_weight = args_override['kl_weight']
        self.qpos_noise_std = args_override['qpos_noise_std']

        self.cam_rgb_count = args_override['cam_rgb_count']

        print(f'KL_weight{self.kl_weight}')

    def __call__(self, qpos, image, task_emb, actions=None, is_pad=None):


        env_state = None

        patch_h = 16
        patch_w = 22

        if actions is not None:

            qpos += (self.qpos_noise_std ** 0.5) * torch.randn_like(qpos)

        if actions is not None:

            actions = actions[:, :self.model.num_queries]
            is_pad = is_pad[:, :self.model.num_queries]

            a_hat, is_pad_hat, (mu, logvar) = self.model(qpos, image, env_state, actions, is_pad, task_emb)

            total_kld, dim_wise_kld, mean_kld = kl_divergence(mu, logvar)

            loss_dict = dict()

            all_l1 = F.l1_loss(actions, a_hat, reduction='none')

            l1 = (all_l1 * ~is_pad.unsqueeze(-1)).mean()
            loss_dict['l1'] = l1
            loss_dict['kl'] = total_kld[0]
            loss_dict['loss'] = loss_dict['l1'] + loss_dict['kl'] * self.kl_weight

            return loss_dict

        else:
            a_hat, _, (_, _) = self.model(qpos, image, env_state, task_emb=task_emb)
            return a_hat

    def configure_optimizers(self):
        return self.optimizer

if __name__ == "__main__":
    pass



