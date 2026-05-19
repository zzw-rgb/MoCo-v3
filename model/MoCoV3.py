# MoCoV3.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.resnet import resnet50


def build_resnet50_encoder():
    """构建适合 32x32 小图像的 ResNet50 encoder。"""
    modules = []

    # 遍历 ResNet50 的各个子模块，保留卷积特征提取部分。
    for name, module in resnet50().named_children():
        # 原始 ResNet50 的第一层卷积是 kernel_size=7、stride=2，
        # 对 32x32 这类小尺寸图像来说下采样太快。
        # 这里使用 kernel_size=3、stride=1、padding=1，让前期保留更多空间信息。
        if name == "conv1":
            module = nn.Conv2d(
                3,
                64,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            )

        # 去掉最后的 Linear 分类层。
        # 同时去掉 MaxPool2d，避免小图像过早被压缩。
        if not isinstance(module, nn.Linear) and not isinstance(module, nn.MaxPool2d):
            modules.append(module)

    return nn.Sequential(*modules)


class MoCoV3Encoder(nn.Module):
    """MoCo v3 使用的基础编码器：ResNet50 encoder + 3 层 projection head。"""

    def __init__(self, feature_dim=128, projector_hidden_dim=512):
        super(MoCoV3Encoder, self).__init__()

        # f 是图像编码器，输出 2048 维语义特征。
        self.f = build_resnet50_encoder()

        # g 是 projection head。MoCo v3 在 encoder 后接多层 MLP，
        # 对比学习 loss 在 projection 空间中计算。
        self.g = nn.Sequential(
            nn.Linear(2048, projector_hidden_dim, bias=False),
            nn.BatchNorm1d(projector_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(projector_hidden_dim, projector_hidden_dim, bias=False),
            nn.BatchNorm1d(projector_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(projector_hidden_dim, feature_dim, bias=False),
            nn.BatchNorm1d(feature_dim, affine=False),
        )

    def extract_feature(self, x):
        # 输入图像经过 ResNet50 encoder，得到特征图。
        x = self.f(x)

        # ResNet50 最后会输出 [batch_size, 2048, 1, 1] 形状的特征图，
        # 这里展平成 [batch_size, 2048]，方便接 projection head 或分类器。
        feature = torch.flatten(x, start_dim=1)
        return feature

    def forward(self, x):
        # feature 是 encoder 的原始语义特征，常用于第二阶段分类。
        feature = self.extract_feature(x)

        # projection 是 projection head 输出的对比学习特征，归一化放在 loss 内统一处理。
        projection = self.g(feature)
        return feature, projection


class MoCoV3Stage1(nn.Module):
    """第一阶段：MoCo v3 自监督对比学习。"""

    def __init__(
        self,
        feature_dim=128,
        projector_hidden_dim=512,
        predictor_hidden_dim=512,
        temperature=0.2,
        base_momentum=0.99,
    ):
        super(MoCoV3Stage1, self).__init__()

        # encoder_q 是 online encoder，会被反向传播和优化器直接更新。
        self.encoder_q = MoCoV3Encoder(
            feature_dim=feature_dim,
            projector_hidden_dim=projector_hidden_dim,
        )

        # encoder_k 是 momentum encoder，不直接反向传播。
        self.encoder_k = MoCoV3Encoder(
            feature_dim=feature_dim,
            projector_hidden_dim=projector_hidden_dim,
        )

        # predictor 只放在 online 分支上，这是 MoCo v3 的核心设计之一。
        self.predictor = nn.Sequential(
            nn.Linear(feature_dim, predictor_hidden_dim, bias=False),
            nn.BatchNorm1d(predictor_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(predictor_hidden_dim, feature_dim, bias=True),
        )

        self.feature_dim = feature_dim
        self.projector_hidden_dim = projector_hidden_dim
        self.predictor_hidden_dim = predictor_hidden_dim
        self.temperature = temperature
        self.base_momentum = base_momentum

        # 初始化 momentum encoder：先完全复制 online encoder 的参数。
        # 后续训练中，momentum encoder 只通过 EMA 更新，不接收梯度。
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False

    def learnable_parameters(self):
        """返回第一阶段需要优化的参数。"""
        return list(self.encoder_q.parameters()) + list(self.predictor.parameters())

    @torch.no_grad()
    def _momentum_update_key_encoder(self, momentum):
        """用 online encoder 的参数动量更新 momentum encoder。"""
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data = param_k.data * momentum + param_q.data * (1.0 - momentum)

    def _contrastive_loss(self, query, key):
        """在当前 batch 内计算 MoCo v3 的 InfoNCE loss。"""
        query = F.normalize(query, dim=1)
        key = F.normalize(key, dim=1)

        logits = torch.matmul(query, key.detach().t()) / self.temperature
        labels = torch.arange(logits.shape[0], dtype=torch.long, device=logits.device)
        loss = F.cross_entropy(logits, labels) * (2.0 * self.temperature)
        return loss, logits, labels

    def forward(self, im_1, im_2, momentum=None):
        """
        im_1: 同一张图片的第一种随机增强视图。
        im_2: 同一张图片的第二种随机增强视图。

        MoCo v3 不维护负样本队列，当前 batch 中同 index 的两张增强视图是正样本，
        其他 index 的样本作为 batch 内负样本。
        """
        if momentum is None:
            momentum = self.base_momentum

        _, q1 = self.encoder_q(im_1)
        _, q2 = self.encoder_q(im_2)
        q1 = self.predictor(q1)
        q2 = self.predictor(q2)

        with torch.no_grad():
            self._momentum_update_key_encoder(momentum)
            _, k1 = self.encoder_k(im_1)
            _, k2 = self.encoder_k(im_2)

        loss_12, logits_12, labels = self._contrastive_loss(q1, k2)
        loss_21, logits_21, _ = self._contrastive_loss(q2, k1)
        loss = loss_12 + loss_21

        return loss, logits_12, logits_21, labels


class MoCoV3Stage2(nn.Module):
    """第二阶段：加载 MoCo v3 encoder 做线性分类评估。"""

    def __init__(self, num_class, feature_dim=128, projector_hidden_dim=512, freeze_encoder=True):
        super(MoCoV3Stage2, self).__init__()

        # 为了能够直接加载第一阶段权重，这里保留 encoder_q 这个名字。
        # 第一阶段保存的 state_dict 里有 encoder_q.f.* 和 encoder_q.g.*。
        self.encoder_q = MoCoV3Encoder(
            feature_dim=feature_dim,
            projector_hidden_dim=projector_hidden_dim,
        )

        # 分类器：把 encoder 输出的 2048 维语义特征映射到类别数 num_class。
        self.fc = nn.Linear(2048, num_class, bias=True)
        self.freeze_encoder = freeze_encoder

        if self.freeze_encoder:
            # 线性评估阶段只训练最后的分类器 fc。
            for param in self.encoder_q.parameters():
                param.requires_grad = False

    def train(self, mode=True):
        super(MoCoV3Stage2, self).train(mode)

        # 冻结 encoder 时，让 BatchNorm 保持 eval 状态，避免训练分类器时改动 encoder 统计量。
        if self.freeze_encoder:
            self.encoder_q.eval()
        return self

    def forward(self, x):
        # 第二阶段使用 encoder 的原始语义特征，不使用 projection head 的低维对比特征。
        feature = self.encoder_q.extract_feature(x)
        out = self.fc(feature)
        return out


if __name__ == "__main__":
    # 打印 ResNet50 的各个子模块名称和结构，便于学习 encoder 是如何被拆出来的。
    for name, module in resnet50().named_children():
        print(name, module)
