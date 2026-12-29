# ELF3 半身控制（质心随机化版本）· `walk_elf3_modelhand`

本分支归档了来自 `5630` 训练主机的 **ELF3 半身控制 · 质心随机化版本（任务 `walk_elf3_modelhand`）** 完整训练代码、31 自由度 `elf3_modelhand` 资产、AMP 专家动作库，以及对齐 MuJoCo 关节电枢惯量（armature）后训练完成的第 **49,999** 轮检查点与部署策略。

策略仅控制 **腰部 3 + 双腿 12 = 15 个关节**（50 Hz 控制周期 / 200 Hz 物理仿真），双臂 14 个关节与头部 2 个关节保持固定且不进入策略观测（Actor 每帧 54 维观测，堆叠 10 帧共 **540 维输入**）。训练中通过 **躯干五段姿态耦合质心随机化 + 双臂 14 连杆独立局部质心随机化**，使下肢半身控制器无需读取上肢编码器即可抵抗上肢伸展、高举、后摆及挂载灵巧手带来的重心偏移。

| 内容 | 文件 |
| --- | --- |
| 任务与质心随机化配置 | [ELF3 ModelHand 任务配置](legged_lab/envs/elf3/modelhand_walk_cfg.py) · [半身动作掩码与耦合质心随机化实现](legged_lab/envs/xmz/walk_env.py) · [基础质心与双臂连杆随机化](legged_lab/envs/xmz/walk_cfg.py) · [专项奖励项](legged_lab/mdp/rewards_elf3.py) |
| 训练与导出入口 | [训练脚本](legged_lab/scripts/train.py) · [回放与 ONNX 部署导出脚本](legged_lab/scripts/play.py) · [AMP 训练器](rsl_rl/rsl_rl/runners/amp_on_policy_runner.py) · [AMP-PPO](rsl_rl/rsl_rl/algorithms/amp_ppo.py) |
| 机器人资产与动作数据 | [31 自由度 ELF3 ModelHand 资产与电枢参数](legged_lab/assets/elf3_modelhand/__init__.py) · [URDF 与网格](legged_lab/assets/elf3_modelhand/urdf/) · [AMP 行走专家动作库](data/elf3_amp_v4/tienkung/WalkandRun/) |
| 第 49,999 轮模型与配置 | [完整检查点 `model_49999.pt`](logs/walk_elf3_modelhand/2026-12-10_15-34-55_armature_mujoco/model_49999.pt) · [部署 `policy.onnx`（内嵌关节元数据）](logs/walk_elf3_modelhand/2026-12-10_15-34-55_armature_mujoco/exported/policy.onnx) · [TorchScript `policy.pt`](logs/walk_elf3_modelhand/2026-12-10_15-34-55_armature_mujoco/exported/policy.pt) · [开训参数快照 `params/`](logs/walk_elf3_modelhand/2026-12-10_15-34-55_armature_mujoco/params/) |

---

## 核心配置摘要

1. **质心、连杆质量、末端负载与 PD 增益域随机化（`startup`）**：
   - **其余连杆质量比例随机化**（`link_mass`）：除 `torso_link` 与双腕末端外其余 29 个刚体按 `(0.85, 1.15)` 独立比例缩放，并重算惯量张量。
   - **双腕 `0–2 kg` 末端负载随机化**（`wrist_payload`）：`20%` 环境保持空载 `(0, 0)` kg，`80%` 环境在 `l_wrist_z_link`、`r_wrist_z_link` 上各自独立均匀附加 `0.0–2.0` kg 并重算惯量张量。
   - **全关节 PD 增益随机化**（`actuator_gains`）：所有关节 `Kp`（stiffness）与 `Kd`（damping）独立按 `(0.85, 1.15)` 比例随机缩放。
   - **躯干 `torso_link` 耦合 X/Z 质心偏移**（`randomize_torso_com_for_arm_reach`，排在质量与负载随机化之后执行）：将实测 ELF3 不同上肢姿态引起的整机 X/Z 质心偏移按 `(整机总质量 / torso_link 质量)` 折算并分段线性插值写入 `torso_link`，覆盖后摆 `(-0.05570, 0.04908)`、`(-0.04086, 0.01108)` m → 垂臂 `(-0.00349, -0.00531)` m → 默认 `(0, 0)` → 前平举 `(0.05090, 0.04690)` m → 高举 `(0.04430, 0.07369)`、`(0.02519, 0.09360)` m；同时在横向 Y 轴均匀采样 `(-0.02, +0.02)` m。
   - **双臂 14 连杆局部质心随机化**：左右臂共 14 个连杆各自在 `x, y, z` 三轴独立均匀采样 `(-0.01, +0.01)` m。
   - **躯干质量与外推扰动**：`torso_link` 质量附加 `(-5.0, +5.0)` kg；训练期间每 `6–12` s 施加水平速度推扰 `vx, vy ∈ (-1.5, +1.5)` m/s。
2. **速度指令与步态奖励**：
   - 常规速度范围 `vx ∈ (-0.55, 1.0)` m/s、`vy ∈ (-0.4, 0.4)` m/s、`wz ∈ (-1.05, 1.05)` rad/s；在移动指令中额外混入 `12.5%` 纯低速前向（`0.15–0.35` m/s）与 `12.5%` 纯侧移（`0.15–0.30` m/s）。
   - 增加足底滚转支撑约束 `FeetSupportRoll` 与零速站立膝踝静默惩罚 `StandKneeAnkleVelocity`。

---

## 环境与使用

激活已安装 Isaac Sim（4.5 / 5.0）、Isaac Lab（2.1 / 2.2）与 PyTorch 的 Python 环境，进入仓库根目录并将本仓库及内置 `rsl_rl` 加入 `PYTHONPATH`（或以 `pip install -e ./rsl_rl && pip install -e .` 安装）：

```bash
export PYTHONPATH="$PWD:$PWD/rsl_rl${PYTHONPATH:+:$PYTHONPATH}"
```

### 1. 从零开始训练

```bash
python legged_lab/scripts/train.py \
  --task walk_elf3_modelhand \
  --headless --num_envs 4096 --seed 42 \
  --max_iterations 50000 --run_name armature_mujoco
```

### 2. 从已归档的第 49,999 轮继续训练

```bash
python legged_lab/scripts/train.py \
  --task walk_elf3_modelhand \
  --headless --num_envs 4096 --seed 42 \
  --resume True \
  --load_run 2026-12-10_15-34-55_armature_mujoco \
  --checkpoint model_49999.pt \
  --max_iterations 20000
```

### 3. 回放策略或重新导出部署 ONNX

```bash
# 可视化回放
python legged_lab/scripts/play.py \
  --task walk_elf3_modelhand \
  --num_envs 16 \
  --load_run 2026-12-10_15-34-55_armature_mujoco \
  --checkpoint model_49999.pt

# 仅无头导出 exported/policy.onnx 与 exported/policy.pt
python legged_lab/scripts/play.py \
  --task walk_elf3_modelhand \
  --headless --num_envs 1 \
  --load_run 2026-12-10_15-34-55_armature_mujoco \
  --checkpoint model_49999.pt \
  --export-only
```
