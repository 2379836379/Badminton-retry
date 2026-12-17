# 第一阶段：站稳

`BadmintonLab-Stand` 是独立的训练任务，使用与 `BadmintonLab-Game` 相同的观测顺序、网络结构、关节动作顺序和动作缩放。它不修改比赛任务或提交用的 `player_cfg.py`。

每个场地仍有两个机器人，共享策略。球停在中央、关闭碰撞且不施加重力；没有发球、击球、接球或比赛胜负奖励。训练回合为 10 秒，任一机器人跌倒时整场提前重置。跌倒仅是本训练任务的重置条件，不是比赛判负规则。

## 从零训练

```bash
source ./env.sh
python -m pip install --no-deps --no-build-isolation -e source/badmintonlab_game

# 冒烟检查：缩短回合以覆盖自动重置和 PPO/AMP 更新。
python scripts/rsl_rl/train.py --task BadmintonLab-Stand --headless \
  --num_envs 4 --max_iterations 2 --experiment_name badminton_stand_smoke \
  env.episode_length_s=0.2

# 第一轮训练；512 是场地数，相当于每步 1024 个机器人样本。
python scripts/rsl_rl/train.py --task BadmintonLab-Stand --headless \
  --num_envs 512 --max_iterations 5000 --seed 42 --run_name stage1
```

不传 `--resume` 或 `--checkpoint` 即从随机权重开始，输出位于 `logs/rsl_rl/badminton_stand/<时间戳>_stage1/`。保留旧训练记录即可。显存不足可降低 `--num_envs`。

当前 RSL-RL 迭代编号从 0 开始，训练 5000 次的最后一个文件是 `model_4999.pt`。如启动时出现同一 GPU 被 Vulkan 重复识别的 ICD 错误，此机器可在启动命令前设置 `VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json`，不需要修改系统驱动。

同阶段中断后续训：

```bash
python scripts/rsl_rl/train.py --task BadmintonLab-Stand --headless \
  --num_envs 512 --resume --checkpoint /绝对路径/model_1000.pt \
  --max_iterations 2000
```

## 奖励与参考动作

- 正向奖励：根部接近 0.68 米且躯干直立。
- 代价：根部运动、偏离初始站位、动作变化、关节超限、近地脚部滑动、持续球拍撑地。
- 根部低于 0.45 米或躯干倾斜超过 45° 算跌倒；每个机器人首次跌倒产生一次事件惩罚。
- AMP 只使用较稳定的 `Idle_1_*_FINAL.npz`；`Idle_2` 含更大的关节运动，暂不混入。判别器在线训练，不冻结。
- AMP 权重为 0.2，仍按 0.02 秒积分；最大贡献为每秒 0.2。站立姿态奖励最大为每秒 2.0。这些是初始超参数，应结合评测调整。

默认围绕比赛初始姿态加入小扰动：roll/pitch ±0.03 rad，yaw ±0.12 rad，关节角 ±0.02 rad，以及小幅根部与关节速度。`env.standing_perturbation_scale` 同时缩放这些扰动；场上出生位置仍使用比赛范围。0 表示不施加姿态/速度扰动，1 是默认强度，2 表示加倍。暂不自动升难度，避免训练指标受双方提前重置影响。

训练日志 `Metrics/Standing/` 包含 `success`、`fallen`、`racket_support`、`max_drift`、`mean_foot_slip` 和 `full_horizon_rate`。其中 success 要求完整站过整个回合、未跌倒、未持续球拍撑地且最大水平位移不超过 0.3 米；因另一侧跌倒而提前重置的机器人不计成功。日志是重置批次均值，阶段验收使用下面的独立评测。

## 固定评测与增大扰动

```bash
python scripts/rsl_rl/evaluate_standing.py --headless \
  --checkpoint /绝对路径/model_4999.pt \
  --num_envs 64 --batches 4 --seed 2026
```

评测采用确定性动作，关闭跌倒提前重置。每个机器人都完整运行 10 秒，跌倒后恢复也仍计失败。默认统计 512 个机器人回合，按两侧及总体输出不倒率、站立成功率、球拍撑地率、最大位移均值、近地脚滑速度均值，保存 JSON 到 checkpoint 目录。脚滑速度是两只脚的平均近地水平速度，属于诊断指标，不是严格接触测量。相同 seed、场地数和参数便于对比，但 GPU 仿真不保证逐位确定性。

建议在独立种子上站立成功率稳定达到 95% 后，再检查双倍扰动：

```bash
python scripts/rsl_rl/evaluate_standing.py --headless \
  --checkpoint /绝对路径/model_4999.pt \
  --num_envs 64 --batches 4 --seed 2027 --perturbation_scale 2

# 如有需要，在相同动作库上继续提高扰动训练。
python scripts/rsl_rl/train.py --task BadmintonLab-Stand --headless \
  --num_envs 512 --resume --checkpoint /绝对路径/model_4999.pt \
  --max_iterations 2000 env.standing_perturbation_scale=2
```

可视化可使用现有 `play.py --task BadmintonLab-Stand --checkpoint ...`。评测成功只说明站立能力，不代表已经会移动或击球。下一阶段应继承策略并重新配置任务奖励与 AMP 数据；当前普通 `--resume` 会校验动作库签名，不能直接换动作库续训。

## 实现检查

```bash
python -m unittest discover -s tests -p 'test_standing*.py' -v
python -u tests/check_standing_sim.py --headless
```

前者检查跌倒与成功判据，后者在真实仿真中检查观测/动作配置兼容、球静止、单侧跌倒导致的整场重置、AMP 历史有效性以及关闭提前重置后的完整时长计分。仿真检查完成会输出 `STANDING_INTEGRATION_OK`。
