import os
import numpy as np
import torch
import matplotlib.pyplot as plt

from pathlib import Path

from utils.utils_Model.policy_act import ACTPolicy
from utils.utils_Model.policy_hit import HITPolicy

def make_policy(policy_class, policy_config):

    if policy_class == 'ACT':

        policy = ACTPolicy(policy_config)
        optimizer = policy.configure_optimizers()

    elif policy_class == "HIT":
        policy = HITPolicy(policy_config)
        optimizer = policy.configure_optimizers()

    else:
        raise NotImplementedError

    return policy, optimizer


def plot_history(train_history, validation_history, num_epochs, ckpt_dir, seed):
    for key in train_history[0]:
        plot_path = os.path.join(ckpt_dir, f'train_val_{key}_seed_{seed}.png')
        plt.figure()
        train_values = [summary[key].item() for summary in train_history]
        val_values = [summary[key].item() for summary in validation_history]
        plt.plot(np.linspace(0, num_epochs - 1, len(train_history)), train_values, label='train')
        plt.plot(np.linspace(0, num_epochs - 1, len(validation_history)), val_values, label='validation')
        plt.tight_layout()
        plt.legend()
        plt.title(key)
        plt.savefig(plot_path)
