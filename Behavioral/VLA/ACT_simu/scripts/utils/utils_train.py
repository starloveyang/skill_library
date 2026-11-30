"""@LiuXin--2024.08.23
    --将底层的图片提取backbone从resnet18改为Dino v2的encoder结构，其他未作改动
    """
import datetime, torch, os, wandb, IPython, warnings, logging

import numpy as np
from copy import deepcopy
from tqdm import tqdm
from datetime import datetime

from utils.utils_extra import compute_dict_mean, set_seed, detach_dict, parse_id,  repeater, forward_pass
from utils.utils_model import make_policy

warnings.filterwarnings("ignore")

e = IPython.embed

def train_bc(train_dataloader, val_dataloader, config, wandb = False):
    num_epochs = config['num_epochs']
    ckpt_dir = config['ckpt_dir']
    seed = config['seed']
    policy_class = config['policy_class']
    policy_config = config['policy_config']

    set_seed(seed)

    policy, optimizer = make_policy(policy_class, policy_config)

    # TODO 加了一个预训练模型,预训练模型的地址为resumeid
    if config['finetune']:

        state_dict = torch.load(config['pretrain_path'], map_location="cuda")

        policy.load_state_dict(state_dict)

        logging.warning("加载预训练权重成功!!!!")

    policy.cuda()

    if wandb:

        datatime = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=0, last_epoch=-1)
        wandb_config = {
            "lr" : 0.0001,
            "lr_Backbone" :0.00001,
            "backbone" : policy_config['backbone'],
            "action_chunk_size" :  policy_config['num_queries'],
            "qpos_noise_std" : 0.00,
            "batch_size" : 16,

            "dec_layer" : policy_config['dec_layers'],

            "enc_layer" : policy_config['enc_layers'],

            'nheads' : policy_config['nheads'],

            'camera_names' : policy_config['camera_names'],

            'hidden_dim':policy_config['hidden_dim'],

            'dim_feedforward': policy_config['dim_feedforward'],
            'gripper' : 100,
            "activation": "relu"

        }

        run = wandb.init(
            project= "galaxea-0825-grab_items_for_gongbohui",
            config= wandb_config,
            name = "ACT_right_left_4_1_50"
        )

    min_val_loss = np.inf
    best_ckpt_info = None
    train_history = []
    validation_history = []

    for epoch in tqdm(range(num_epochs)):
        logging.warning(f'\nEpoch {epoch}')

        if epoch % 1000 == 0:

            with torch.inference_mode():

                policy.eval()
                validation_dicts = []

                for batch_idx, data in enumerate(val_dataloader):

                    forward_dict = forward_pass(data, policy)

                    validation_dicts.append(forward_dict)

                    if batch_idx > 20:
                        break

                validation_summary = compute_dict_mean(validation_dicts)
                validation_history.append(validation_summary)

                epoch_val_loss = validation_summary['loss']

                if epoch_val_loss < min_val_loss:
                    min_val_loss = epoch_val_loss
                    best_ckpt_info = (epoch, min_val_loss, deepcopy(policy.state_dict()))

            logging.warning(f'Val loss:   {epoch_val_loss:.5f}')
            summary_string = ''
            for k, v in validation_summary.items():
                summary_string += f'{k}: {v.item():.3f} '
            logging.warning(summary_string)

        policy.train()
        optimizer.zero_grad()

        for batch_idx, data in enumerate(train_dataloader):

            forward_dict = forward_pass(data, policy)

            loss = forward_dict['loss']
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            train_history.append(detach_dict(forward_dict))

        epoch_summary = compute_dict_mean(train_history[(batch_idx + 1) * epoch:(batch_idx + 1) * (epoch + 1)])

        epoch_train_loss = epoch_summary['loss']

        logging.warning(f'Train loss: {epoch_train_loss:.5f}')
        summary_string = ''

        for k, v in epoch_summary.items():
            summary_string += f'{k}: {v.item():.3f} '
        logging.warning(summary_string)

        if epoch % 100 == 0:
            ckpt_path = os.path.join(ckpt_dir, f'policy_epoch_{epoch}_seed_{seed}.ckpt')
            torch.save(policy.state_dict(), ckpt_path)

    best_epoch, min_val_loss, best_state_dict = best_ckpt_info
    ckpt_path = os.path.join(ckpt_dir, f'policy_epoch_{best_epoch}_seed_{seed}.ckpt')
    torch.save(best_state_dict, ckpt_path)

    logging.warning(f'Training finished:\nSeed {seed}, val loss {min_val_loss:.6f} at epoch {best_epoch}')

    return best_ckpt_info


if __name__ == '__main__':
    pass

