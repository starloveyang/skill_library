# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
DETR model and criterion classes.
"""
import datetime
import torch
from torch import nn
from torch.autograd import Variable
from .backbone import build_backbone
from .transformer import build_transformer_decoder

import numpy as np

import IPython

e = IPython.embed


def reparametrize(mu, logvar):
    std = logvar.div(2).exp()
    eps = Variable(std.data.new(std.size()).normal_())
    return mu + std * eps


def get_sinusoid_encoding_table(n_position, d_hid):
    def get_position_angle_vec(position):
        return [position / np.power(10000, 2 * (hid_j // 2) / d_hid) for hid_j in range(d_hid)]

    sinusoid_table = np.array([get_position_angle_vec(pos_i) for pos_i in range(n_position)])
    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])  # dim 2i
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])  # dim 2i+1

    return torch.FloatTensor(sinusoid_table).unsqueeze(0)


class DETRVAE_Decoder(nn.Module):
    """ This is the decoder only transformer """

    def __init__(self, backbones, backbone_name, transformer_decoder, state_dim, action_dim, num_queries, camera_names,
                 feature_loss=False):
        super().__init__()
        self.num_queries = num_queries
        self.camera_names = camera_names
        self.backbone_name = backbone_name

        self.transformer_decoder = transformer_decoder

        self.state_dim, self.action_dim = state_dim, action_dim
        hidden_dim = transformer_decoder.d_model

        self.action_head = nn.Linear(hidden_dim, action_dim)
        self.proprio_head = nn.Linear(hidden_dim, state_dim)
        self.is_pad_head = nn.Linear(hidden_dim, 1)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)

        if backbones is not None:
            self.input_proj = nn.Conv2d(backbones[0].num_channels, hidden_dim, kernel_size=1)
            self.backbones = nn.ModuleList(backbones)
            self.input_proj_robot_state = nn.Linear(state_dim, hidden_dim)

        self.register_buffer('pos_table', get_sinusoid_encoding_table(1 + 1 + num_queries, hidden_dim))
        self.additional_pos_embed = nn.Embedding(1, hidden_dim)
        self.feature_loss = feature_loss

    def forward(self, qpos, image):

        if self.feature_loss:
            image_future = image[:, len(self.camera_names):].clone()
            image = image[:, :len(self.camera_names)].clone()

        all_cam_features = []
        all_cam_pos = []
        all_cam_features_future = []

        bs, camera_len, _, h, w = image.shape

        if self.feature_loss and self.training:

            image_total = torch.cat([image, image_future], axis=0)

            bs_t, _, _, h_t, w_t = image_total.shape
            image_total = image_total.reshape([-1, 3, image_total.shape[-2], image_total.shape[-1]])  # 64*3*224*308

            if "res" in self.backbone_name:

                feature, pos = self.backbones[0](image_total)

                features = self.input_proj(feature[0])

                project_feature = features.reshape(
                    [bs_t, camera_len, features.shape[1], features.shape[2], features.shape[3]])

                for i in range(camera_len):
                    all_cam_features.append(project_feature[:bs, i, :])
                    all_cam_pos.append(pos[0])
                    all_cam_features_future.append(project_feature[bs:, i, :])

        else:

            image_total = image

            bs_t, _, _, h_t, w_t = image_total.shape
            image_total = image_total.reshape([-1, 3, image_total.shape[-2], image_total.shape[-1]])

            if "res" in self.backbone_name:

                feature, pos = self.backbones[0](image_total)

                features = self.input_proj(feature[0])

                project_feature = features.reshape(
                    [bs_t, camera_len, features.shape[1], features.shape[2], features.shape[3]])

                for i in range(camera_len):
                    all_cam_features.append(project_feature[:bs, i, :])
                    all_cam_pos.append(pos[0])

        proprio_input = self.input_proj_robot_state(qpos.float())

        src = torch.cat(all_cam_features, axis=3)
        pos = torch.cat(all_cam_pos, axis=3)
        hs = self.transformer_decoder(src, self.query_embed.weight, proprio_input=proprio_input, pos_embed=pos,
                                      additional_pos_embed=self.additional_pos_embed.weight)  # B, chunk_size, 512

        hs_action = hs[:, -1 * self.num_queries:, :].clone()

        hs_img = hs[:, 1:-1 * self.num_queries, :].clone()

        hs_proprio = hs[:, [0], :].clone()

        a_hat = self.action_head(hs_action)

        a_proprio = self.proprio_head(hs_proprio)

        if self.feature_loss and self.training:
            src_future = torch.cat(all_cam_features_future, axis=3)
            src_future = src_future.flatten(2).permute(2, 0, 1).transpose(1, 0)
            hs_img = {'hs_img': hs_img, 'src_future': src_future}

        return a_hat, a_proprio, hs_img


def build(args):
    state_dim = args.state_dim
    action_dim = args.action_dim
    backbone_name = args.backbone

    backbones = []

    if backbone_name == "resnet18" or backbone_name == "resnet34" or backbone_name == "dino":

        backbone = build_backbone(args)
        backbones.append(backbone)

    else:

        args.backbone = args.backbone_rgb

        backbone = build_backbone(args)

        backbones.append(backbone)

        args.backbone = "depth"

        backbone = build_backbone(args)
        backbones.append(backbone)

    transformer = build_transformer_decoder(args)

    model = DETRVAE_Decoder(
        backbones,
        backbone_name,
        transformer,
        state_dim=state_dim,
        action_dim=action_dim,
        num_queries=args.num_queries,
        camera_names=args.camera_names,
        feature_loss=args.feature_loss if hasattr(args, 'feature_loss') else False,
    )

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print('当前模型的参数量为: %.2f M' % (n_parameters / 1000000.0))

    return model

def BackboneDinoBlock(backbones, input_proj, camera_names, image):
    all_cam_features = []

    all_cam_pos = []

    for cam_id, cam_name in enumerate(camera_names):

        if "depth" in cam_name and len(backbones) == 1:

            features, pos = backbones[0](image[:, cam_id][:, 0, :, :].unsqueeze(axis=1))
            features = features[0]
            pos = pos[0]
            all_cam_pos.append(pos)

        elif "cam_high" in cam_name or "cam_left_wrist" in cam_name or "cam_low" in cam_name or "cam_right_wrist" in cam_name:

            features, pos = backbones[0](image[:, cam_id, :, :, :].unsqueeze(axis=1).flatten(0, 1))

            features = features[0].view(image.shape[0], 384, 16, 22)
            pos = (pos[0] / 2 + cam_id - 0.5)

        elif "left" in cam_name or "right" in cam_name or "top" in cam_name or "fisheye" in cam_name:

            features, pos = backbones[0](image[:, cam_id, :, :, :].unsqueeze(axis=1).flatten(0, 1))
            features = features[0].view(image.shape[0], 384, 16, 22)
            pos = (pos[0] / 2 + cam_id - 0.5)

        else:

            features, pos = backbones[1](image[:, cam_id][:, 0, :, :].unsqueeze(axis=1))
            features = features[0]
            pos = pos[0]

        all_cam_features.append(input_proj(features))
        all_cam_pos.append(pos)

    return all_cam_features, all_cam_pos
