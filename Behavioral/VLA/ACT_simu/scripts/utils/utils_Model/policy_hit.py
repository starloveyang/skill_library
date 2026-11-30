"""@LiuXin--2024.08.23
    --对图片的处理方式添加了数据增强模式
       --翻转，明亮对比度...
       --将图片设置为224*224
    """

import torch.nn as nn
from torch.nn import functional as F
import torch

from .detr_hit.main import build_hit
import IPython
e = IPython.embed


class HITPolicy(nn.Module):

    def __init__(self, args_override):

        super().__init__()

        args_override['model_type'] = "HIT"

        model, optimizer = build_hit(args_override)

        self.model = model
        self.optimizer = optimizer
        self.qpos_noise_std = args_override['qpos_noise_std']

        self.feature_loss_weight = args_override[

            'feature_loss_weight'] if 'feature_loss_weight' in args_override else 0.0

    def __call__(self, qpos, image, actions=None, is_pad=None):

        if actions is not None:

            qpos += (self.qpos_noise_std ** 0.5) * torch.randn_like(qpos)

        if actions is not None:

            actions = actions[:, :self.model.num_queries]
            is_pad = is_pad[:, :self.model.num_queries]

            loss_dict = dict()

            a_hat, _, hs_img_dict = self.model(qpos, image)

            all_l1 = F.l1_loss(actions, a_hat, reduction='none')

            l1 = (all_l1 * ~is_pad.unsqueeze(-1)).mean()

            loss_dict['l1'] = l1

            if self.model.feature_loss and self.model.training:

                loss_dict['feature_loss'] = F.mse_loss(hs_img_dict['hs_img'], hs_img_dict['src_future']).mean()
                loss_dict['loss'] = loss_dict['l1'] + self.feature_loss_weight * loss_dict['feature_loss']

            else:
                loss_dict['loss'] = loss_dict['l1']

            return loss_dict

        else:

            a_hat, _, _ = self.model(qpos, image)

            return a_hat

    def configure_optimizers(self):
        return self.optimizer

def export_onnx_and_test():
    import json
    config_path = '/home/smj/Gan/GuoChuang/801Train/ACT/configs/policy_config.json'
    checkpoint_path = '/media/smj/KINGSTON/Gan/data/r1_catch_from_table/policy_best.ckpt'
    onnx_save_path_dir = "/home/smj/Gan/GuoChuang/801Train/data/onnx_models"

    with open(config_path, 'r') as f:
        args_override = json.load(f)

    act_model = ACTPolicy(args_override)
    act_model.load_state_dict(torch.load(checkpoint_path))
    act_model.eval()    

    q = torch.ones((1, 8))
    img_1 = torch.ones((1, 3, 224, 308))
    img = torch.stack([img_1], axis=1)
    res = act_model(q, img, export_onnx=True)

    torch.onnx.export(
        act_model,
        (q, img),
        onnx_save_path_dir+"/r1_catch_from_table_t.onnx",
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["q_state", "image"],
        output_names=["action"],
        verbose=False,
        training=torch.onnx.TrainingMode.EVAL  # 确保模型处于评估模式
    )
    
    # test onnx output
    import onnxruntime as ort
    session = ort.InferenceSession(
        onnx_save_path_dir+"/r1_catch_from_table_t.onnx", 
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"] if ort.get_device() == "GPU" else ["CPUExecutionProvider"],
    )
    onnx_input = {"q_state":q.detach().numpy(), "image": img.detach().numpy()}
    onnx_output = session.run(None, onnx_input)[0]
    print("torch_output shape: ", torch.shape)
    print("onnx_output shape: ", onnx_output.shape)

    def plot_difference(data_a, data_b):
        import numpy as np
        import matplotlib.pyplot as plt


        # 将数据展平为一维数组
        flat_a = data_a.flatten()  # 形状: (240,)
        flat_b = data_b.flatten()  # 形状: (240,)

        print("mean_a:", np.mean(flat_a))
        print("mean_b:", np.mean(flat_b))

        # 创建x轴（展平后的索引位置）
        x = np.arange(len(flat_a))

        # 创建画布
        plt.figure(figsize=(14, 7))

        # 绘制数据集A的折线图
        plt.plot(x, flat_a, 'b-', linewidth=1, alpha=0.7, label='dataA')

        # 绘制数据集B的折线图
        plt.plot(x, flat_b, 'r-', linewidth=1, alpha=0.7, label='dataB')

        # 添加标题和标签
        plt.title('compare', fontsize=16)
        plt.xlabel('index flatten', fontsize=12)
        plt.ylabel('features', fontsize=12)
        plt.legend(fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.5)

        # 调整布局
        plt.tight_layout()

        # 保存图像
        plt.savefig('flattened_data_comparison.png', dpi=100, bbox_inches='tight')

    # plot_difference(res.detach().numpy(), onnx_output)

if __name__ == "__main__":
    export_onnx_and_test()


