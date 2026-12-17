# 第一阶段从零训练

```bash
source ./env.sh
python scripts/rsl_rl/train.py \
  --task BadmintonLab-Stand \
  --headless \
  --num_envs 512 \
  --max_iterations 5000 \
  --seed 42 \
  --run_name stage1
```

无需加载旧 checkpoint。完整的安装、冒烟检查、续训、扰动配置和独立评测说明见 [standing.md](standing.md)。
