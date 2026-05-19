# MoCo v3 学习代码

这是一个用于学习 MoCo v3 思路的图像分类项目。代码按两阶段组织：

1. `trainstage1.py`：自监督预训练，训练 online encoder、projection head 和 prediction head，并用动量更新 momentum encoder。
2. `trainstage2.py`：加载第一阶段的 online encoder，冻结 encoder，只训练一个线性分类层。
3. `test.py` 和 `main.py`：分别用于测试集评估、单张图片或文件夹图片推理。

MoCo v3 的核心是 `momentum encoder + predictor + batch 内对比学习`。当前学习版不维护历史负样本队列，正样本来自同一张图片的两种随机增强视图，负样本来自同一个 batch 中的其他图片。

## 文件结构

请保持 `dataset/train` 和 `dataset/test` 的类别文件夹名称一致。

```text
MoCo v3/
├── config.py                 # 全局配置：数据路径、权重路径、数据增强
├── trainstage1.py            # 第一阶段：MoCo v3 自监督预训练
├── trainstage2.py            # 第二阶段：线性分类评估
├── test.py                   # 测试集评估
├── main.py                   # 单张图片/文件夹批量推理
├── requirements.txt          # 项目依赖
├── README.md                 # 项目说明
├── dataset/
│   ├── train/
│   │   ├── butterfly/
│   │   ├── cow/
│   │   ├── elephant/
│   │   ├── sheep/
│   │   └── squirrel/
│   └── test/
│       ├── butterfly/
│       ├── cow/
│       ├── elephant/
│       ├── sheep/
│       └── squirrel/
├── model/
│   ├── __init__.py
│   └── MoCoV3.py             # MoCo v3 网络结构
├── utils/
│   ├── __init__.py
│   ├── loaddataset.py        # 返回同一图片的两种随机增强视图
│   ├── run_utils.py          # runs 输出、best 权重、曲线图保存工具
│   └── showbyvisdom.py
├── weights/                  # 保存当前训练的 best/latest 权重
└── runs/                     # 保存当前训练的结构、日志、曲线图和 checkpoint
```

## 代码学习路线

建议按下面顺序阅读：

1. `utils/loaddataset.py`

   `PreDataset` 会对同一张图片做两次随机增强，返回 `img_q` 和 `img_k`。它们是同一张原图的两个视图，因此构成正样本对。

2. `model/MoCoV3.py`

   `MoCoV3Encoder` 由 ResNet50 特征提取器 `f` 和 3 层 projection head `g` 组成。

   `MoCoV3Stage1` 是第一阶段核心，包含：

   - `encoder_q`：online encoder，参与反向传播。
   - `encoder_k`：momentum encoder，不参与反向传播，由 `encoder_q` 指数滑动平均更新。
   - `predictor`：只接在 online 分支上，用于生成和 momentum 分支对齐的表示。

   `MoCoV3Stage2` 是线性分类模型，保留 `encoder_q` 名字，便于直接加载第一阶段权重中的 `encoder_q.*` 参数。

3. `trainstage1.py`

   第一阶段每个 batch 的流程是：

   - `img_q` 和 `img_k` 分别输入 online encoder，得到两组 projection。
   - online projection 经过 `predictor` 得到 query 表示。
   - momentum encoder 先按当前动量系数更新，再分别编码 `img_q` 和 `img_k`。
   - 计算双向 InfoNCE：`q1` 对比 `k2`，`q2` 对比 `k1`。
   - 标签是 batch 内相同 index 的样本，其他 index 作为负样本。
   - momentum 系数从 `--base_momentum` 余弦增加到 `1.0`。

4. `trainstage2.py`

   第二阶段默认加载 `weights/model_stage1_best.pth`，冻结 encoder，只训练 `fc` 分类层。BatchNorm 会保持 eval 状态，适合作为线性评估流程。

## 环境安装

建议先创建虚拟环境，再安装依赖：

```powershell
pip install -r requirements.txt
```

如果需要使用 GPU，请确保安装的是 CUDA 版本的 `torch` 和 `torchvision`；否则程序会自动使用 CPU。

## 数据集要求

当前代码按 `ImageFolder` 格式读取数据：

- `dataset/train/类别名/图片文件`
- `dataset/test/类别名/图片文件`
- `train` 和 `test` 下的类别文件夹名称必须一致
- 支持常见图片格式，例如 `.jpg`、`.png`、`.jpeg`

类别顺序会自动从 `dataset/train` 的文件夹名读取。

## 训练流程

第一阶段训练 MoCo v3：

```powershell
python trainstage1.py --batch_size 64 --max_epoch 5
```

训练后会保存：

```text
weights/model_stage1_best.pth
weights/model_stage1_latest.pth
runs/stage1/model_structure.txt
runs/stage1/stage1_loss.png
runs/stage1/checkpoints/model_stage1_best.pth
```

第一阶段常用参数：

```powershell
python trainstage1.py --batch_size 64 --base_momentum 0.99 --temperature 0.2
```

- `--base_momentum`：momentum encoder 的起始动量系数，训练中会逐步增加到 `1.0`。
- `--temperature`：InfoNCE 温度系数，默认 `0.2`。
- `--feature_dim`：projection head 输出维度，默认 `128`。
- `--projector_hidden_dim`：projection head 隐藏层维度，默认 `512`。
- `--predictor_hidden_dim`：prediction head 隐藏层维度，默认 `512`。

第二阶段训练分类器：

```powershell
python trainstage2.py --batch_size 64 --max_epoch 5
```

默认会加载 `weights/model_stage1_best.pth`，训练后保存：

```text
weights/model_stage2_best.pth
weights/model_stage2_latest.pth
runs/stage2/model_structure.txt
runs/stage2/stage2_loss.png
runs/stage2/checkpoints/model_stage2_best.pth
```

如果第一阶段使用了非默认的 `--feature_dim` 或 `--projector_hidden_dim`，第二阶段、测试和推理也要传入相同值。

## 测试

```powershell
python test.py --batch_size 128
```

默认加载：

```text
weights/model_stage2_best.pth
```

也可以手动指定权重：

```powershell
python test.py --pre_model runs/stage2
python test.py --pre_model runs/stage2/checkpoints/model_stage2_epoch5.pth
```

## 图片推理

识别单张图片：

```powershell
python main.py --input_path your_image.jpg --mode image
```

批量识别文件夹中的图片：

```powershell
python main.py --input_path img_path --mode folder --no_show
```

递归识别子文件夹：

```powershell
python main.py --input_path img_path --mode folder --recursive --no_show
```

保存带预测文字的结果图：

```powershell
python main.py --input_path img_path --mode folder --save_dir result --no_show
```

`--mode auto` 会自动判断 `--input_path` 是图片还是文件夹，也是默认模式。

## 常用参数

- `--batch_size`：每批图片数量。MoCo v3 使用 batch 内负样本，batch 越大负样本越多。
- `--max_epoch`：训练轮数。
- `--num_workers`：数据加载进程数。Windows 下默认是 `0`，确认稳定后可以适当调大。
- `--pre_model`：指定加载的模型权重路径。
- `--save_interval`：训练时每隔多少个 epoch 在 `runs/stage*/checkpoints` 额外保存一个编号 checkpoint，设为 `0` 可关闭。
- `--eval_interval`：第二阶段每隔多少个 epoch 评估一次并挑选 best。
- `--feature_dim`：projection head 输出维度，第一阶段、第二阶段、测试、推理需要一致。
- `--projector_hidden_dim`：projection head 隐藏层维度，加载第一阶段权重时需要一致。
- `--predictor_hidden_dim`：prediction head 隐藏层维度，只用于第一阶段。
- `--base_momentum`：momentum encoder 起始动量系数，只用于第一阶段。
- `--temperature`：InfoNCE 温度系数，只用于第一阶段。
- `--lr`：学习率。
- `--weight_decay`：权重衰减。
- `--input_path`：推理时指定待识别的图片或文件夹路径。
- `--img_path`：兼容参数，效果和 `--input_path` 一样。
- `--mode`：推理模式，可选 `auto`、`image`、`folder`。
- `--recursive`：文件夹推理时递归查找子文件夹中的图片。
- `--save_dir`：保存推理后带文字标注的结果图片。
- `--no_show`：推理时不弹出 OpenCV 图片窗口，只打印预测结果。

## 注意事项

- 第一次跑第二阶段前，需要先跑第一阶段，否则找不到 `model_stage1_best.pth`。
- 第一次跑测试或图片推理前，需要先跑第二阶段，否则找不到 `model_stage2_best.pth`。
- 如果调整了类别文件夹，建议重新训练，避免分类层维度不一致。
- 如果显存不足，优先调小 `--batch_size`。
- MoCo v3 的 batch 内负样本数量和 `batch_size` 相关，过小的 batch 会影响对比学习效果。
- 每次重新运行 `trainstage1.py` 会覆盖 `runs/stage1`，重新运行 `trainstage2.py` 会覆盖 `runs/stage2`。
