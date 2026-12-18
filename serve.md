# 第二阶段：合法发球

任务 `BadmintonLab-Serve` 继承第一阶段的 120 维观测和 23 维动作接口。目标是从静止落球中完成一次合法发球，球过网后首次落在对方场内。它是单次发球训练课程，不是双人完整比赛。

## 从第一阶段初始化

当前第一阶段可用模型为 `logs/rsl_rl/badminton_stand/2026-12-18_02-55-22/model_500.pt`。其已有评测记录：默认扰动成功率 100%，双倍扰动成功率 99.414%（seed 2026，各 512 个机器人回合）。这只证明站立能力。

```bash
source ./env.sh
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json

python scripts/rsl_rl/train.py --task BadmintonLab-Serve --headless \
  --num_envs 512 --max_iterations 5000 --seed 42 --run_name stage2 \
  --init_checkpoint logs/rsl_rl/badminton_stand/2026-12-18_02-55-22/model_500.pt
```

`--init_checkpoint` 只迁移 Actor 参数和 Actor 观测归一化。Critic、Critic 归一化、探索噪声、优化器、迭代计数、AMP 判别器及动作库归一化均从本阶段重新初始化。默认探索标准差 0.2，学习率 1e-4。初始化来源保存在新 checkpoint 的 `initialization_checkpoint` 字段中。它不能与 `--resume` 或 `--checkpoint` 同时使用。

日志位于 `logs/rsl_rl/badminton_serve/<时间戳>_stage2/`。不传任何加载参数会从随机权重开始；对当前任务建议加载已训练的站立策略。

同阶段续训使用完整状态恢复：

```bash
python scripts/rsl_rl/train.py --task BadmintonLab-Serve --headless \
  --num_envs 512 --resume --checkpoint /绝对路径/第二阶段/model_1000.pt \
  --max_iterations 2000
```

## 课程与判罚

- 每个回合随机选择发球方，球从其半场固定点、2.2 米高度静止下落，保留比赛的质量、重力、阻力和球拍碰撞参数。
- 起步时发球方靠近落球位置，水平位置扰动为 ±0.03 米；`env.serve_position_difficulty=1` 恢复发球方的比赛位置范围，0 到 1 之间线性过渡。姿态/速度扰动继续由 `env.standing_perturbation_scale` 控制。
- 非发球方在边线外练习站立，以便观察球的首次落点；没有主动接球对手。如果它仍碰球，该次按 `interference` 失败统计，不计发球成功。这种简化不代表正式对抗评测。
- 默认每次重置有 10% 概率进入纯站立练习，两侧回到第一阶段的出生范围，球停在网的上方。`env.serve_standing_fraction` 控制的是回合比例，不是采样步数比例。
- 在每个 0.005 秒物理步读取球拍接触和球高。首次触球球心高度大于 1.15 米为发球超高；连续接触只算一次，接触中断后再次触球为二次击球。
- 下网、出界、未触球落地、本方落地均失败；合法触球、合法过网且首次落在对方场内才成功。已经结算的结果不会被后续反弹覆盖。
- 发球期间跌倒记录为稳定性问题并受罚，但不直接判发球失败或重置；纯站立练习可因跌倒提前重置。
- 10 秒是训练/评测资源上限，未完成的尝试记为 `timeout` 失败，不能计成功；不是正式比赛判负规则。本次没有改写 `BadmintonLab-Game` 的原有规则实现，进入正式对抗阶段前仍需对齐该任务的比赛规则。

## 奖励与 AMP

继承姿态、动作平滑、关节限位、滑脚和球拍撑地奖励。发球方的根部运动惩罚减弱、取消站位漂移惩罚，避免阻止挥拍和小步调整；等待方及纯站立练习保留这些约束。

- 击球前：奖励球拍接近球下方 1.0 米高度的可行接触点，最大每秒 +1。
- 首次合法触球：一次性 +2。
- 首次合法过网：一次性 +3。
- 对方场内落地成功：一次性 +10。
- 发球失败：一次性 -3。与违例在同一个控制步发生的触球/过网奖励取消。
- AMP 使用 `Idle_1_*_FINAL.npz` 和 `Serve_*_FINAL.npz`，不混入 Idle_2、入场和滑步救球。按连续窗口采样，约 30% Idle、70% Serve，权重为 0.15，在线更新判别器。

调 AMP 权重可加 `agent.algorithm.amp_style_reward_weight=0.1`。仅更改权重/位置难度可以普通续训；更换动作库不能直接恢复旧判别器。

## 独立评测与升级难度

```bash
python scripts/rsl_rl/evaluate_serve.py --headless \
  --checkpoint /绝对路径/第二阶段/model_4999.pt \
  --num_envs 64 --batches 4 --seed 2026 --difficulty 0
```

采用确定性动作，每侧各 256 次，共 512 次尝试。每次尝试固定保留 10 秒预算，失败后不会提前重试，因此不会偏向短回合。统计合法发球成功率、合法触球率、过网率、违规类型、发球方跌倒/撑地率；前两者只描述过程，最终指标为 `success_rate`。JSON 写入 checkpoint 所在目录。使用不同种子复核。

建议简单发球成功率达到约 90% 后，逐步提高位置难度：

```bash
python scripts/rsl_rl/train.py --task BadmintonLab-Serve --headless \
  --num_envs 512 --resume --checkpoint /绝对路径/第二阶段/model_4999.pt \
  --max_iterations 2000 env.serve_position_difficulty=0.5

python scripts/rsl_rl/evaluate_serve.py --headless \
  --checkpoint /绝对路径/第二阶段/新模型.pt --difficulty 1 --seed 2027
```

同时用第一阶段的 `evaluate_standing.py --checkpoint /绝对路径/第二阶段/新模型.pt` 复核站立能力；该脚本只加载策略权重，不要求第二阶段 AMP 动作库与第一阶段一致。

可视化：`python scripts/rsl_rl/play.py --task BadmintonLab-Serve --checkpoint ...`。当前评测证明的是无回球对手的单次发球能力，之后再训练接球与回位。

## 实现验证

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
python -u tests/check_serve_sim.py --headless \
  --checkpoint logs/rsl_rl/badminton_stand/2026-12-18_02-55-22/model_500.pt

# 短回合仅用于覆盖更新、超时和保存，不用于衡量发球能力。
python scripts/rsl_rl/train.py --task BadmintonLab-Serve --headless \
  --num_envs 4 --max_iterations 2 --experiment_name badminton_serve_smoke \
  --init_checkpoint logs/rsl_rl/badminton_stand/2026-12-18_02-55-22/model_500.pt \
  env.episode_length_s=0.2
```

规则测试覆盖两侧成功、超高、二次击球、下网、出界、未击球、本方落地及重置。仿真检查覆盖 Actor 迁移隔离、真实落球、落地失败、站立混合、完整时长评测和 AMP 历史；完成后输出 `SERVE_INTEGRATION_OK`。
