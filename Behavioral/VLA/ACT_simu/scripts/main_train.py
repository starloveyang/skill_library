"""@LiuXin--2025.01.15
  --上传基于模仿学习ACT的训练和测试代码
    --包含两个模型，第一是经过调整的ACT代码，第二是经过调整的HIT代码
    --模型相关论文如下：
       ACT:Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware
       HIT: HumanPlus: Humanoid Shadowing and Imitation from Humans
    --详细模型输入输出请看代码文件main_train.py和main_inference.py
    """

import torch, time, os, argparse, IPython, warnings, json, yaml, logging

from utils.utils_dataset import load_data
from utils.utils_extra import set_seed
from utils.utils_train import train_bc

warnings.filterwarnings("ignore")
e = IPython.embed
logging.basicConfig(level=logging.DEBUG)

os.environ['CUDA_VISIBLE_DEVICES'] = "0"

class main:

    def __init__(self):

        pass

    def train(self, args):

        set_seed(1)
        policy_start_time = time.time()

        # Step1、读取基本文件
        with open(args.base_path, 'r', encoding='utf-8') as file:

            base_config = yaml.safe_load(file)

        # Step2、读取代码基本内
        policy_class = base_config['common']['policy_class']
        num_epochs = base_config['model']['num_epochs']
        lr_backbone = base_config['model']['lr_backbone']
        lr = base_config['model']['lr']
        backbone = base_config['model']['backbone']
        enc_layers = base_config['common']['enc_layers']
        dec_layers = base_config['common']['dec_layers']
        nheads = base_config['common']['nheads']
        data_names = base_config['common']['data_name']
        qpos_noise_std = base_config['common']['qpos_noise_std']
        batch_size_train = base_config['model']['batch_size_train']
        feature_loss = base_config['model']['feature_loss_weight'] > 0

        with open(base_config['dataset']['dataset_config'], "r") as file:
            all_dataset_config = json.load(file)

        camera_names = []
        state_names = []
        file_path = []
        state_dim = []
        action_dim = []

        for data_name in data_names:
            assert data_name in all_dataset_config, (f"data_name{data_name} is not in the all_camera_names")

            camera_name = [all_dataset_config[data_name]['camera_names'][i] for i in
                           all_dataset_config[data_name]['camera_position']]
            camera_names.append((data_name, camera_name))

            state_names.append(
                (data_name, all_dataset_config[data_name]['state_name'], all_dataset_config[data_name]['action_name']))

            file_path.append((data_name, all_dataset_config[data_name]['dataset_path']))

            state_dim.append(all_dataset_config[data_name]["dim"]['state_dim'])
            action_dim.append(all_dataset_config[data_name]["dim"]['action_dim'])

        if len(state_dim) > 1:
            assert state_dim[0] == state_dim[1], "Single task must have same dimensional!!!"

        onscreen_render = args.onscreen_render

        ckpt_dir = f"{args.ckpt_path}/{data_names[0]}/{policy_class}_{time.time()}"

        if not os.path.isdir(ckpt_dir):
            os.makedirs(ckpt_dir)

        # Step3、构建相关的config设置
        if policy_class == 'ACT':

            policy_config = {'lr': lr,
                             'num_queries': base_config['common']['action_chunk_size'],
                             'kl_weight': base_config['model']['kl_weight'],
                             'hidden_dim': base_config['model']['hidden_dim'],
                             'dim_feedforward': base_config['model']['dim_feedforward'],
                             'lr_backbone': lr_backbone,
                             'backbone': backbone,
                             'backbone_rgb': args.backbone_rgb,
                             'enc_layers': enc_layers,
                             'dec_layers': dec_layers,
                             'nheads': nheads,
                             'camera_names': camera_names,
                             'state_dim': state_dim[0],
                             'action_dim': action_dim[0],
                             'qpos_noise_std': qpos_noise_std
                             }

        elif policy_class == 'HIT':

            policy_config = {'lr': lr,
                             'hidden_dim': base_config['model']['hidden_dim'],
                             'dim_feedforward': base_config['model']['dim_feedforward'],
                             'dec_layers': dec_layers,
                             'enc_layers': enc_layers,
                             'nheads': nheads,
                             'num_queries': base_config['common']['action_chunk_size'],
                             'camera_names': camera_names,
                             'action_dim': action_dim[0],
                             'state_dim': state_dim[0],
                             'qpos_noise_std': qpos_noise_std,
                             'backbone': backbone,
                             'lr_backbone': lr_backbone,
                             'context_len': 183 + base_config['common']['action_chunk_size'],
                             'use_pos_embd_image': base_config['model']['use_pos_embd_image'],
                             'use_pos_embd_action': base_config['model']['use_pos_embd_action'],
                             'feature_loss': base_config['model']['feature_loss_weight'] > 0,
                             'feature_loss_weight': base_config['model']['feature_loss_weight'],
                             'self_attention': base_config['model']['self_attention'] == 1,
                             }

        else:
            raise NotImplementedError

        config = {
            'num_epochs': num_epochs,
            'ckpt_dir': ckpt_dir,
            'state_dim': state_dim[0],
            'action_dim': action_dim[0],
            'lr': lr,
            'policy_class': policy_class,
            'onscreen_render': onscreen_render,
            'policy_config': policy_config,
            'seed': base_config['model']['seed'],
            'temporal_agg': args.temporal_agg,
            'camera_names': camera_names,
            'finetune': args.finetune,
            'pretrain_path': args.pretrain_path
        }

        save_policy_config = policy_config
        save_policy_config["task_name"] = data_names[0]
        save_policy_config["checkpoint_path"] = ckpt_dir

        logging.warning("{} policy config{}:".format(config['policy_class'], save_policy_config))

        train_dataloader, val_dataloader, states = load_data(camera_names=camera_names, file_paths=file_path,
                                                             state_name=state_names, batch_size_train=batch_size_train,
                                                             feature_loss=feature_loss)

        save_policy_config["states"] = states
        save_policy_config["state_names"] = state_names

        with open(f"{ckpt_dir}/{config['policy_class']}_{data_names[0]}.json", 'w') as f:

            json.dump(save_policy_config, f, indent=4)

        best_ckpt_info = train_bc(train_dataloader, val_dataloader, config)

        best_epoch, min_val_loss, best_state_dict = best_ckpt_info

        # save best checkpoint
        ckpt_path = os.path.join(ckpt_dir, f'policy_best.ckpt')
        torch.save(best_state_dict, ckpt_path)
        logging.warning(f'Best ckpt, val loss {min_val_loss:.6f} @ epoch{best_epoch} with policy: {policy_class}')

        elapsed_time = time.time() - policy_start_time
        minutes = int(elapsed_time // 60)
        seconds = elapsed_time % 60

        logging.warning(f"执行时间：{minutes}分 {seconds:.2f}秒")

if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--onscreen_render', action='store_true')
    parser.add_argument('--temporal_agg', action='store_true')

    parser.add_argument('--finetune', type=bool, help='Enable finetuning', default=False)

    parser.add_argument('--pretrain_path', type=str, default="/media/js/KINGSTON/XinLiu/First_article/2025.10.15--第一次论文重投/Exp/CKpt/sim_transfer_cube_scripted/ACTX/policy_best.ckpt")

    parser.add_argument("--ckpt_path", type=str, default="/media/js/KINGSTON/XinLiu/First_article/2025.10.15--第一次论文重投/Exp/CKptx")
    parser.add_argument("--base_path", type=str, default='/home/js/Users/LiuXin/Skill_Library/BehavioralAbility/VLA/ACT_simu/scripts/utils/configs/base.yaml')

    parser.add_argument("--backbone_rgb", type=str, default='resnet18')

    args = parser.parse_args()

    main().train(args=args)
