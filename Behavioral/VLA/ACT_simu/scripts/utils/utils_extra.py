import torch
import numpy as np
from pathlib import Path
import os
from itertools import repeat
from torch.nn import functional as F

def compute_mean(forward_actions, label_actions, norm_stats):

    """对重建后的数据进行相关的处理"""

    post_process = lambda a: a * np.asarray(norm_stats['action_std']) + np.asarray(norm_stats['action_mean'])

    all_loss = []

    forward_actions = forward_actions.squeeze(0).cpu().numpy()
    predict_actions = post_process(forward_actions)

    label_actions_true = label_actions

    predict_actions_true = predict_actions

    # TODO 用 MAE做评价指标

    for label_action, predict_actions in zip(label_actions_true, predict_actions_true):
        label_action = torch.tensor(label_action).float().cuda()[0:7]
        predict_actions = torch.tensor(predict_actions).float().cuda()[0:7]
        loss = F.l1_loss(label_action, predict_actions, reduction='none')
        loss = loss.mean()
        loss = loss.cpu().numpy()

        all_loss.append(loss)

    return all_loss, predict_actions_true, label_actions_true

def find_all_processed_episodes(path):
    episodes = [f for f in os.listdir(path)]

    return episodes

def sample_box_pose():
    x_range = [0.0, 0.2]
    y_range = [0.4, 0.6]
    z_range = [0.05, 0.05]

    ranges = np.vstack([x_range, y_range, z_range])
    cube_position = np.random.uniform(ranges[:, 0], ranges[:, 1])

    cube_quat = np.array([1, 0, 0, 0])
    return np.concatenate([cube_position, cube_quat])


def sample_insertion_pose():
    # Peg
    x_range = [0.1, 0.2]
    y_range = [0.4, 0.6]
    z_range = [0.05, 0.05]

    ranges = np.vstack([x_range, y_range, z_range])
    peg_position = np.random.uniform(ranges[:, 0], ranges[:, 1])

    peg_quat = np.array([1, 0, 0, 0])
    peg_pose = np.concatenate([peg_position, peg_quat])

    # Socket
    x_range = [-0.2, -0.1]
    y_range = [0.4, 0.6]
    z_range = [0.05, 0.05]

    ranges = np.vstack([x_range, y_range, z_range])
    socket_position = np.random.uniform(ranges[:, 0], ranges[:, 1])

    socket_quat = np.array([1, 0, 0, 0])
    socket_pose = np.concatenate([socket_position, socket_quat])

    return peg_pose, socket_pose


### helper functions

def compute_dict_mean(epoch_dicts):
    result = {k: None for k in epoch_dicts[0]}
    num_items = len(epoch_dicts)
    for k in result:
        value_sum = 0
        for epoch_dict in epoch_dicts:
            value_sum += epoch_dict[k]
        result[k] = value_sum / num_items
    return result


def detach_dict(d):
    new_d = dict()
    for k, v in d.items():
        new_d[k] = v.detach()
    return new_d


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


# 以下为新添加函数
def parse_id(base_dir, prefix):
    base_path = Path(base_dir)

    if not base_path.exists() or not base_path.is_dir():
        raise ValueError(f"The provided base path is not exist or is not a directory:\n{base_path}")

    for subfolder in base_path.iterdir():

        if subfolder.is_dir() and subfolder.name.startswith(prefix):
            return str(subfolder), subfolder.name

    return None, None


def find_all_ckpt(base_dir, prefix="policy_epoch_"):
    base_path = Path(base_dir)

    if not base_path.exists() or not base_path.is_dir():
        raise ValueError("The provided base directory does not exist or is not a directory.")

    ckpt_files = []
    for file in base_path.iterdir():
        if file.is_file() and file.name.startswith(prefix):
            ckpt_files.append(file.name)

    ckpt_files = sorted(ckpt_files, key=lambda x: int(x.split(prefix)[-1].split('_')[0]), reverse=True)
    epoch = int(ckpt_files[0].split(prefix)[-1].split('_')[0])
    return ckpt_files[0], epoch

def repeater(data_loader):
    epoch = 0

    for loader in repeat(data_loader):
        for data in loader:
            yield data
        print(f'Epoch {epoch} done')
        epoch += 1

def forward_pass_inference(image_data, qpos_data, action_data, policy, is_pad=None):

    if action_data is None:

        image_data, qpos_data = image_data.cuda().unsqueeze(0).float(), qpos_data.cuda().unsqueeze(0).float()

    return policy(qpos_data, image_data, is_pad)

def forward_pass(data, policy):

    image_data, qpos_data, action_data, is_pad = data

    image_data, qpos_data, action_data, is_pad = image_data.cuda(), qpos_data.cuda(), action_data.cuda(), is_pad.cuda()

    return policy(qpos=qpos_data, image=image_data, actions=action_data, is_pad=is_pad)  # TODO remove None
