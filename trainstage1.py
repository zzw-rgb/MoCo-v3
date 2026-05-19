import argparse
import math
import os

import torch

import config
from model import MoCoV3
from utils import loaddataset
from utils import run_utils


def cosine_momentum(base_momentum, current_step, total_steps):
    """从 base_momentum 平滑增加到 1.0。"""
    if total_steps <= 1:
        return 1.0
    progress = current_step / (total_steps - 1)
    return 1.0 - (1.0 - base_momentum) * (math.cos(math.pi * progress) + 1.0) * 0.5


# 第一阶段：MoCo v3 自监督对比学习，训练 online encoder、projection head 和 predictor。
def train(args):
    if torch.cuda.is_available() and config.use_gpu:
        DEVICE = torch.device("cuda:" + str(config.gpu_name))
        # 输入尺寸固定为 32x32，开启 benchmark 可以让 cuDNN 选择更快的卷积算法。
        torch.backends.cudnn.benchmark = True
    else:
        DEVICE = torch.device("cpu")
    print("current device:", DEVICE)

    train_dataset = loaddataset.PreDataset(root=config.train_data_path, transform=config.train_transform)
    train_data = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(DEVICE.type == "cuda"),
        drop_last=True,
    )
    if len(train_data) == 0:
        raise ValueError("batch_size 大于训练集图片数，请调小 --batch_size。")

    model = MoCoV3.MoCoV3Stage1(
        feature_dim=args.feature_dim,
        projector_hidden_dim=args.projector_hidden_dim,
        predictor_hidden_dim=args.predictor_hidden_dim,
        temperature=args.temperature,
        base_momentum=args.base_momentum,
    ).to(DEVICE)

    # 只优化 online encoder 和 predictor。momentum encoder 由 EMA 更新得到，不直接反向传播。
    optimizer = torch.optim.Adam(model.learnable_parameters(), lr=args.lr, weight_decay=args.weight_decay)

    os.makedirs(config.save_path, exist_ok=True)
    run_dir = run_utils.reset_run_dir("stage1")
    run_utils.save_model_structure(
        run_dir,
        model,
        args=args,
        extra={
            "classes": train_dataset.classes,
            "best_metric": "min_loss",
            "method": "MoCo v3",
        },
    )

    losses = []
    best_loss = float("inf")
    total_steps = args.max_epoch * len(train_data)
    current_step = 0
    for epoch in range(1, args.max_epoch + 1):
        model.train()
        total_loss = 0
        for batch, (img_q, img_k, _) in enumerate(train_data):
            img_q, img_k = img_q.to(DEVICE), img_k.to(DEVICE)
            momentum = cosine_momentum(args.base_momentum, current_step, total_steps)

            loss, _, _, _ = model(img_q, img_k, momentum=momentum)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            print(
                "epoch",
                epoch,
                "batch",
                batch,
                "loss:",
                loss.detach().item(),
                "momentum:",
                "{:.6f}".format(momentum),
            )
            total_loss += loss.detach().item()
            current_step += 1

        epoch_loss = total_loss / len(train_data)
        print("epoch loss:", epoch_loss)

        losses.append(epoch_loss)
        run_utils.write_values(run_dir / "stage1_loss.txt", losses)
        run_utils.plot_curve(losses, "Stage1 MoCo v3 Loss", "loss", run_dir / "stage1_loss.png")

        # weights 保存当前训练的 latest 和 best，runs 保存本次训练的结构、曲线和 checkpoint。
        torch.save(model.state_dict(), config.stage1_latest_model)
        torch.save(model.state_dict(), run_dir / "checkpoints" / "model_stage1_latest.pth")

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(model.state_dict(), config.stage1_best_model)
            torch.save(model.state_dict(), run_dir / "checkpoints" / "model_stage1_best.pth")
            run_utils.write_best_summary(
                run_dir,
                [
                    f"best_epoch: {epoch}",
                    f"best_loss: {best_loss}",
                    f"weights_path: {config.stage1_best_model}",
                    f"run_checkpoint: {run_dir / 'checkpoints' / 'model_stage1_best.pth'}",
                ],
            )

        if args.save_interval > 0 and epoch % args.save_interval == 0:
            torch.save(model.state_dict(), run_dir / "checkpoints" / f"model_stage1_epoch{epoch}.pth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MoCo v3")
    parser.add_argument("--batch_size", default=200, type=int, help="每批图片数量")
    parser.add_argument("--max_epoch", default=1000, type=int, help="第一阶段训练轮数")
    parser.add_argument("--num_workers", default=0, type=int, help="Windows 下建议先用 0，确认稳定后再调大")
    parser.add_argument("--save_interval", default=5, type=int, help="每隔多少个 epoch 在 runs/stage1/checkpoints 保存一次模型；0 表示不保存编号 checkpoint")
    parser.add_argument("--feature_dim", default=128, type=int, help="projection head 输出的对比学习特征维度")
    parser.add_argument("--projector_hidden_dim", default=512, type=int, help="projection head 隐藏层维度")
    parser.add_argument("--predictor_hidden_dim", default=512, type=int, help="prediction head 隐藏层维度")
    parser.add_argument("--base_momentum", default=0.99, type=float, help="momentum encoder 的起始动量系数")
    parser.add_argument("--temperature", default=0.2, type=float, help="InfoNCE 温度系数")
    parser.add_argument("--lr", default=1e-3, type=float, help="学习率")
    parser.add_argument("--weight_decay", default=1e-6, type=float, help="权重衰减")

    args = parser.parse_args()
    train(args)
