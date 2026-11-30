# dualGraspPlanner — 双臂抓取站位规划原子能力

---

## 目录结构

```
dualGraspPlanner/
├── packages/
│   └── dualGraspPlanner.yaml   # 能力描述与配置文件（必选）
├── scripts/
│   ├── main.py                 # 入口类 DualGraspPlanner（entry_point）
│   └── utils_dualGraspPlanner.py  # 核心求解器 DualGraspSolver + URDFParser
├── urdf/
│   └── urdf_arm.urdf           # 机器人 URDF（需手动放置）
└── README.md
```

---

## 快速开始

```python
from scripts.main import DualGraspPlanner, OBJECTS_LIST

# 初始化（自动解析 URDF）
planner = DualGraspPlanner(urdf_path="./urdf/urdf_arm.urdf")

# 单物体抓取
robot_pos, left, right = planner.plan_grasp([2.35, 0.18, -0.1])
# robot_pos → [x, y, lift_z, yaw]
# left  → 'left'  或 None
# right → 'right' 或 None

# 任务序列规划（自动双手配对）
plan = planner.plan_tasks([16, 18], objects_map=OBJECTS_LIST)
for step in plan:
    if step['type'] == 'dual':
        robot.navigate_to(step['robot_position'])
        robot.dual_grasp(step['left_object'], step['right_object'])
    elif step['type'] == 'single':
        robot.navigate_to(step['robot_position'])
        robot.single_grasp(step['object'], step['hand'])
```

---

## 关键参数说明

| 参数 | 推荐值 | 含义 |
|------|--------|------|
| `hand_length` | 0.15 m | 手指/夹爪有效长度，从腕关节到指尖。**最关键参数**，调大可抓更远物体。 |
| `safe_min_dist` | 0.20 m | 底盘中心到物体最近允许距离，防止穿模。 |
| `lift_min` | 0.20 m | 升降柱最低高度，决定能蹲多低。 |
| `lift_max` | 0.50 m | 升降柱最高高度，决定能摸多高。 |
| `optimal_reach_ratio` | 0.65 | 最佳屈臂比例（0~1），0.65 表示手臂微弯、姿态最自然。 |
| `x_bias` | -0.2084 m | 底盘中心到腕零点的硬件偏置，出厂标定后固定。 |
| `x_extra_offset` | -0.63 m | 货架深度场景补偿量，根据实际货架位置标定。 |

运行时动态调整：

```python
planner.update_config(hand_length=0.18, optimal_reach_ratio=0.70)
planner.set_shelf_offset(x=0.05, y=0.0, z=0.0)  # 货架偏移补偿
```

---

## 返回值格式

### `plan_grasp` / `plan_dual_grasp`

```python
# plan_grasp
(robot_position: list[4], left_hand: str|None, right_hand: str|None)
# robot_position = [x, y, lift_z, yaw]

# plan_dual_grasp
{
  'robot_position': [x, y, lift_z, yaw],
  'left_object':    [x, y, z],
  'right_object':   [x, y, z],
  'left_hand':      'left',
  'right_hand':     'right',
  'left_score':     float,   # 姿态质量 [0, 1]
  'right_score':    float,
}
```

### `plan_tasks` / `plan_batch_grasp`

每个步骤 Dict 中 `type` 字段取值：

| type | 说明 |
|------|------|
| `'dual'` | 双手同时抓取，含 `left_object` / `right_object` |
| `'single'` | 单手抓取，含 `object` / `hand` |
| `'unreachable'` | 物体超出手臂可达范围 |
| `'unknown'` | 任务 ID 不在物体地图中 |

---

## 依赖

- Python 3.8+
- numpy
