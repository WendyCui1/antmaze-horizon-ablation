# AntMaze Giant 四步价值学习消融

三组实验共用 OGBench `antmaze-giant-navigate-v0` 训练数据和标准多目标评估。训练种子固定为 **0**，每个作业从头训练 **1,000,000 次梯度更新**。每个模型覆盖五个目标。新入口是 `run.py`，无需另外下载源码。内网已有数据时全程离线。

| 实验 | 作业 | 价值目标 | 原子数 | 保留的对照设置 |
|---|---|---|---:|---|
| 1 | `pac201` | 常规 4-step TD | 201 | 原 PAC-FQL 的 Perceiver 与 Flow Actor |
| 2 | `pac51` | 同实验 1 | 51 | 相对实验 1 只改原子数 |
| 3 | `lac4`、`lac64` | 四个环境步视为一个抽象步，只折扣一次 | 51 | 原 Scale CRL + LAC 双塔，Actor/Critic 残差深度 4/4 和 64/64 |

所有作业的 γ 为 0.995，回报支撑区间为 [-200, 0]，全局 batch 为 256。三组共四个训练作业，未加跑 TRL 或其他任务。实验 3 的两档与 [46a92e7](https://github.com/WendyCui1/crl-offline-depth-ood/tree/46a92e7) 对齐。

## 运行

PAC 的学习率调度按 1M 总步数配置。旧版 400k 结果留在原目录，新版默认从头训练，旧检查点不会自动续训。

建议 Linux、Python 3.11、CUDA 12。已安装旧 PAC-FQL 依赖的环境可直接复用。CPU 测试时省略 CUDA 依赖。下载训练数据时可使用 [OGBench 官方文件](https://rail.eecs.berkeley.edu/datasets/ogbench/antmaze-giant-navigate-v0.npz)。仅需要训练 NPZ，保留其中的 qpos 字段。

```bash
git clone https://github.com/WendyCui1/antmaze-horizon-ablation.git
cd antmaze-horizon-ablation
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-antmaze.txt 'jax[cuda12]==0.6.0'
export DATA=/path/to/ogbench-data
python run.py --dry-run
python run.py --smoke --dataset-dir "$DATA"
```

单卡默认依次运行四个作业并汇总。

```bash
python run.py --dataset-dir "$DATA"
```

也可分卡并行。以下命令与上面的正式运行二选一。四个训练进程使用独立子目录。

```bash
set -e
CUDA_VISIBLE_DEVICES=0 python run.py --experiment 1 --dataset-dir "$DATA" & p1=$!
CUDA_VISIBLE_DEVICES=1 python run.py --experiment 2 --dataset-dir "$DATA" & p2=$!
CUDA_VISIBLE_DEVICES=2 python run.py --experiment lac4 --dataset-dir "$DATA" & p3=$!
CUDA_VISIBLE_DEVICES=3 python run.py --experiment lac64 --dataset-dir "$DATA" & p4=$!
wait "$p1" "$p2" "$p3" "$p4"
python run.py --summary-only
```

`--experiment 3` 顺序运行两档 LAC。也可以用 `CUDA_VISIBLE_DEVICES=0,1,2,3 python run.py --experiment lac64 --devices 4 --dataset-dir "$DATA"` 在单机多卡上分摊同一全局 batch。指定的设备数须整除 256。数据默认目录为 ~/.ogbench/data。正式结果保存至 `runs/horizon-1m/seed-0`，冒烟结果在旁边的 `smoke`。重跑时指定新的 `--output`，汇总时保持相同的输出根目录。检查点包含模型、优化器和目标网络，64/64 档每个文件约 1.2 GiB。四个作业建议预留至少 24 GiB 磁盘空间。

## 目标与评估

- **实验 1、2** 沿用 [PAC-FQL 基线](https://github.com/WendyCui1/tql-trl-ogbench/tree/2fab9bb) 的目标采样、状态拼接、策略和优化设置。价值目标按 0.2/0.5/0.3 采当前、轨迹未来、随机状态，Actor 独立采轨迹未来目标。保留按当前索引命中计 0、未命中计 −1 的约定。在同一轨迹里固定目标，累加最多四个动作前的折扣奖励。窗口内命中则停止，未命中则加 γ^h Z(s[t+h],a',g)，h 为实际有效步数。目标恰好是 s[t+4] 时由后继价值处理。日志末尾缩短窗口，不跨轨迹。两组共用 320 宽、32 个 latent 的 critic 和蒸馏权重 300。
- **实验 3** 保留原五个固定任务均匀重标记、XY 半径 0.5、双塔残差骨干、单 critic、确定性 Actor、MSE 行为克隆权重 10、学习率 3e-4 和目标网络。取同一条轨迹的四个动作前状态。窗口中任一命中时，分布目标为 0 上的点质量。否则目标为 **−1 + 0.995 Z(s[t+4],a',g)**，经 C51 投影。每四步收一次代价，每个环境步仍输出一个动作。该定义同时改变了奖励的计量单位和折扣频率。它保留 [-200,0] 的有效范围，避免直接累加四个 −1 却沿用原支撑时的截断。原版累计多个折扣奖励和 γ⁴ 的公式只用于历史对照。
- **标准评估 standard** 使用同一个 antmaze-giant-v0 模拟器配置（对应 navigate 数据集）、同一组初始种子、带扰动的完整目标观测和环境成功判据。各方法从 100k 到 1M 每 100k 保存并评估一次，每个目标 15 局，五个目标均权平均。用 `--episodes 50` 可统一增加标准评估局数。实验 3 额外保留 250k、350k 两个评估点，便于与历史结果对照。
- **补充评估 fixed** 只为实验 3 复用旧实验的五个固定目标、单任务环境和种子，每目标 50 局，分别统计。标准环境中的目标扰动对只用五个固定目标训练的 LAC 属于额外的泛化测试。对照旧双塔成绩应读 fixed，对比三组统一环境应读 standard。不同算法的训练目标分布和策略仍有区别，跨算法成绩不能单独归因于 TD 步长。

## 结果检查

每个作业有 `config.json`、`metrics.jsonl`、逐局 `episodes.csv`、检查点 `<step>.msgpack` 和完成标记 `DONE`。每个独立命令生成自己的汇总。全部完成后用 `python run.py --summary-only` 核对检查点和逐局数量，得到 `runs/horizon-1m/seed-0/summary.csv`。其中 `task=overall` 记录五目标总体成绩，`success_pct` 为百分数。单种子没有跨种子误差估计。

`python -m unittest discover -s tests -v` 运行测试。冒烟模式每作业 2 次更新、batch 8、每目标 1 局且每局最多 3 步，缩小 PAC 网络，LAC 保留对应深度。仅验证训练与保存流程，不用于报告成功率。

## 来源

本仓库保留 [TQL](UPSTREAM.md) 和 [原 PAC 对照](ANTMAZE.md) 的提交历史与旧入口。新实验只使用 run.py。PAC 的分布投影增加逐样本折扣输入，TRL 采样器可返回同一次采样的目标索引，默认行为不变。LAC 相关代码与许可证见 [lac/NOTICE.md](lac/NOTICE.md)。
