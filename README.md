# SigmaDockPhysics

SigmaDock 的独立刚体物理校正实验项目：保存真实 FR3D 分片信息，对比原始采样、
事后校正和采样内校正。无需修改上游 SigmaDock，不使用 OpenMM 松弛。
目前为研究原型，尚无完整数据集上的提分结论。

## 源码和环境

依赖 [SigmaDock 官方仓库](https://github.com/alvaroprat97/sigmadock)，本地核对版本
为 `64c7e84`（完整提交号及改编来源见 `UPSTREAM.json`）。支持使用自己的 Fork。
先按 SigmaDock 的安装说明准备环境，再在该环境安装本项目附加依赖：

```bash
conda activate SigmaDock
python -m pip install -r requirements.txt
```

建议目录布局：

```text
workspace/
├── sigmadock/          # 原版源码，权重位于 checkpoints/
└── SigmaDockPhysics/   # 本仓库
```

若 SigmaDock 不在同级目录，启动前指定：

```bash
export SIGMADOCK_ROOT=/absolute/path/to/sigmadock
```

源码、权重和数据是独立依赖，本仓库不包含训练集或模型权重。不启动训练，
也不改动运行中的历史实验目录。数据布局、PB308 名单与评测口径由调用方固定。

## 三组实验

在本项目根目录运行。将权重和数据路径改为自己的实际路径：

```bash
# A: 原始 sampler。完整采样参数在 conf/sampling_physics.yaml 中显式锁定。
python run_sample.py \
  ckpt=/path/to/sample_checkpoint_0.ckpt data_dir=/path/to/data \
  experiment=posebusters output_dir=outputs/ablation seed=0 \
  physics_guidance.mode=none

# B: 采样结束后做刚体物理校正。
python run_sample.py \
  ckpt=/path/to/sample_checkpoint_0.ckpt data_dir=/path/to/data \
  experiment=posebusters output_dir=outputs/ablation seed=0 \
  physics_guidance.mode=posthoc

# C: 采样循环内分阶段做刚体物理校正。
python run_sample.py \
  ckpt=/path/to/sample_checkpoint_0.ckpt data_dir=/path/to/data \
  experiment=posebusters output_dir=outputs/ablation seed=0 \
  physics_guidance.mode=in_sampling
```

默认 25 时间点、24 次更新，EDM，`t_min=0.002`，`noise_scale=0.5`。
默认 B/C 各 23 次梯度校正；B 使用固定末段权重，C 使用随时间变化的权重。
改变采样时间表后需重新核对预算。上述命令默认仍运行 Vinardo/PB 后续评分；
如仅测采样可加 `postprocessing.scoring=null postprocessing.bust_config=null`。

真实分片元数据保存在逐分子的 `frag_metadata`。预算及能量记录保存在
`physics_telemetry.json`：能量首尾使用同一套末段权重，最终能量在最后更新后计算。
C 的两端之间还发生网络采样更新，不能把总变化全部归因于校正器。

四项能量为跨片段 1-2/1-3 距离、手性/可选平面性、分子内排斥与蛋白排斥。
半径来自当前 RDKit `GetRvdw()`。蛋白排斥仅覆盖输入模型图中的环境，不等于
完整辅因子/金属配位模型。校正是有限步长刚体梯度更新，不保证每步能量下降，
也不等同于精确 SHAKE 或完整分子力场最小化。

## 验证

```bash
python -m pytest tests/test_rigid_body_corrector.py -q

# 真实图 + 官方 EMA 权重回放；CSV 为 PDB,SDF 列，取第一例。
python check_baseline_replay.py \
  --input-csv /path/to/inputs.csv \
  --checkpoint /path/to/sample_checkpoint_0.ckpt \
  --device cpu
```

合成测试 8 项通过。已在 CPU 上验证 PB308 的 `5SAK_ZRY`：相同预构建图、初态和
随机种子下，原 sampler 与 `mode=none` 的完整轨迹、最终坐标、诊断 loss 和
随机状态逐值一致；原始记录见 `checks/baseline_replay.json`。这不是 GPU 性能
基准，也不声称不同 DataLoader/硬件设置下整个预测流程逐位一致。

手性边界校验：

```bash
python verify_fr3d_chiral_boundaries.py \
  --predictions_pt /path/to/predictions.pt --out_csv outputs/chiral_centers.csv
```

优先读取保存的真实 `frag_metadata`。旧文件缺少该字段时，重新分片结果明确标记
`new_fragmentation_trials_not_historical`，不能用它声称恢复了历史切分标签。

## 文件

- `physics_guidance.py`：物理能量、刚体校正及遥测。
- `guided_sampling.py`：A/B/C 采样包装器。
- `frag_metadata.py`：运行时真实片段、切分键与手性边界信息。
- `run_sample.py`：独立 Hydra/Lightning 预测入口。
- `runtime_paths.py`：定位外部 SigmaDock；本项目保存自己的缓存与输出。
- `verify_fr3d_chiral_boundaries.py`：真实标签核验或明确标注的新分片统计。
- `check_baseline_replay.py`、`tests/`：真实回放与合成测试。

本仓库含基于 SigmaDock BSD-3-Clause 源码改编的实现。保留上游许可证，
来源和范围见 `THIRD_PARTY_NOTICES.md`。实验输出、日志、数据及权重不纳入 Git。
