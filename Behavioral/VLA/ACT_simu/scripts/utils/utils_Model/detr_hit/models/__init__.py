# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
from .Newdetr import build as build_hit


def build_HIT_model(args):
    return build_hit(args)
