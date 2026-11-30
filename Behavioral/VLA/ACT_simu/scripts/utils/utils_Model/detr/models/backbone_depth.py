# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
Backbone modules.
"""
from collections import OrderedDict

import torch
from torch import nn

import IPython

e = IPython.embed


class DepthBlock(nn.Module):

    def __init__(self, in_channel, output_channel, padding =1, stride = 1, ):

        super(DepthBlock, self).__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channel, 32, kernel_size=7,stride=2,padding=3,bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        self.ResBlock1 = nn.Sequential(

            nn.Conv2d(in_channels=32, out_channels = 64, kernel_size=(3,3), padding=1, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.Conv2d(in_channels = 64, out_channels = 128, kernel_size = (3,3), padding=1, stride=2),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )

        self.ResBlock2 = nn.Sequential(

            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=(3, 3), padding=1, stride=2),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(in_channels=256, out_channels=512, kernel_size=(1, 1), padding=0, stride=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(256, output_channel,kernel_size=3,stride=2,padding=1,bias=False),
            nn.BatchNorm2d(output_channel),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1)
        ))



    def forward(self, x):

        output1 = self.conv1(x)

        output2 = self.ResBlock1(output1)

        output = self.ResBlock2(output2)

        # output = self.conv2(output)

        return output


class DepthDetr(nn.Module):
    """仿照浅层卷积以及医学图像特征提取的形式，搭建一个简单的深度图像特征提取网络,五层卷积，最后两层是一个MLP，搭建两个，另一个是完全的densenet"""

    def __init__(self, in_channel, output_channel, patch_size = (16, 22)):

        super(DepthDetr, self ).__init__()


        self.patch_size = patch_size

        self.conv1 = DepthBlock(in_channel = in_channel[0], output_channel = output_channel[0])

        self.conv2 = DepthBlock(in_channel = in_channel[1], output_channel = output_channel[1])
        self.conv3 = DepthBlock(in_channel = in_channel[2], output_channel = output_channel[2])

        self.num_channels = 512

    def forward(self, observation):

        height, width = observation.shape[2:4]

        assert height % self.patch_size[0] == 0 and width % self.patch_size[1] == 0, (

            f"Input image height and width must be multiples of {self.patch_size}"

        )

        output = OrderedDict()

        x = self.conv1(observation)
        output["0"] = x

        return output


if __name__ == "__main__":
    Depth = DepthDetr()
    Depth.forward()




