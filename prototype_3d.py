"""投稿后探索，未包含在已投稿论文中 / POST-SUBMISSION RESEARCH, NOT IN SUBMITTED PAPER."""

import torch
from torch import nn
from torch.nn import functional as F


class SharedPrototypeDecoder3D(nn.Module):
    """Keep the PlainConvUNet decoder stages and replace their classification readout."""

    def __init__(self, decoder, embedding_channels=128, prototype_count=40):
        super().__init__()
        if not decoder.seg_layers or any(not isinstance(layer, nn.Conv3d) for layer in decoder.seg_layers):
            raise ValueError('This decoder requires a 3D PlainConvUNet with convolutional segmentation layers.')
        self.transpconvs = decoder.transpconvs
        self.stages = decoder.stages
        self.deep_supervision = decoder.deep_supervision
        self.feature_projections = nn.ModuleList([
            nn.Conv3d(layer.in_channels, embedding_channels, 1)
            for layer in decoder.seg_layers
        ])
        self.prototypes = nn.Parameter(torch.empty(prototype_count, embedding_channels))
        nn.init.normal_(self.prototypes, std=embedding_channels ** -0.5)
        self.classifier = nn.Conv3d(prototype_count, decoder.seg_layers[-1].out_channels, 1)

    def forward(self, skips):
        bank = F.normalize(self.prototypes, dim=1)[:, :, None, None, None]
        feature = skips[-1]
        logits = []
        fused = None
        for index, (upsample, stage, projection) in enumerate(zip(
            self.transpconvs, self.stages, self.feature_projections
        )):
            feature = stage(torch.cat((upsample(feature), skips[-index - 2]), dim=1))
            embedding = F.normalize(projection(feature), dim=1)
            scores = self.classifier(F.conv3d(embedding, bank))
            fused = scores if fused is None else scores + F.interpolate(
                fused, size=scores.shape[2:], mode='trilinear', align_corners=False
            )
            logits.append(fused)
        return logits[::-1] if self.deep_supervision else fused
