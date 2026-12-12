# MA-MoE 论文实现

默认训练入口按 ICASSP 稿件第 2、3 节实现，覆盖鸽子、AV-FFIA 和 Kinetics-Sound。模型、数据和优化器的超参数集中在 [defaults.yaml](ma_moe/defaults.yaml)，数据集配置和消融配置位于 [configs](configs)。

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python train.py --config configs/pigeon.yaml --dry-run
python train.py --config configs/pigeon.yaml --set data.root=/path/to/avmoe_4s
python evaluate.py --checkpoint runs/pigeon/last.pt --data-root /path/to/avmoe_4s
```

鱼类和 Kinetics-Sound 分别使用 `configs/avffia.yaml` 和 `configs/kinetics_sound.yaml`。两者均按验证集的音视频准确率选权重，输出 `best_av.pt`。鸽子采用论文的训练／测试两份划分，默认训练满配置轮数后用 `last.pt` 评估一次。轮数和选模规则属于发布版补充的实现细节。

三套主配置均使用 16 kHz、512 点 FFT、128 维 Mel 谱，视觉输入为 10 帧 224 × 224 图像。每批按 AV／仅音频／仅视频 = 50%／25%／25% 采样。配对输入从 49 个音频 token 中选取前 4 个，经过两层自注意力与双专家模块后对全部融合 token 做平均池化。式 (4) 的层归一化位于注意力残差相加之后，式 (6) 的路由器使用当前 token，式 (8) 将模态专家与加权通用专家的输出相加。[模型与公式](docs/ARCHITECTURE.md)

论文给出了专家的三层 MLP 和总参数量，未给出中间宽度。这里采用 512 → 632 → 632 → 512，以接近论文的模型规模。四类分类头实测 **21.906M 参数、5.839G FLOPs**。音频帧移及选模细节也在文档中逐项注明。[数据处理](docs/DATA.md) · [训练协议](docs/PROTOCOLS.md)

这套实现已在三个数据集的小规模真实样本上跑通训练、保存与重载评估。整套论文版重新训练的准确率及 mAP 尚待实测。旧权重使用 `configs/archive/` 下的对应配置。[完整消融表（CSV）](results/table3_reference.csv) · [分数来源](docs/TABLE3_RECIPES.md) · [验证范围](docs/VALIDATION.md)
