# skill_library

面向机器人应用开发的 Python 能力库，按 **Atom 原子能力、Behavioral 组合行为、Solver 求解工具**组织机器人接口、感知处理与任务动作。代码覆盖乐聚、Galaxea R1 Pro、Agibot G2 等平台的部分能力实现，可用于阅读调用链、适配硬件接口和组合场景任务。

本仓库保留各项目的代码与配置结构。运行入口位于具体能力目录，根目录 `main.py` 仅为编辑器示例。各机器人软件版本、依赖和标定参数需要分别配置，当前没有覆盖全部能力的一键安装或统一启动入口。

## 从哪里开始

- **先了解组织方式**：阅读下方目录与抓取调用链。
- **先运行一个离线例子**：使用“最小例子”生成双臂抓取位姿序列，无需连接机器人。
- **适配一个机器人接口**：从对应平台的 `packages/*.yaml`、`scripts/main.py` 和同能力下的 `Utils/` 开始。
- **新增能力骨架**：使用 [YAML 代码生成器](skill_generation_tool/skill_generation_tool)。
- **查阅开发约定**：[能力开发手册](docs/Readme_JSSDK.md)、[生成器说明](skill_generation_tool/README_tool_generate.md)。

## 目录与能力组成

```text
skill_library/
├── Atom/                     # 通信、感知和机器人基础接口
│   ├── Communication/        # ROS bridge、HTTP、Agibot GDK 连接封装
│   ├── Gripper_Control/      # 夹爪控制
│   ├── Joint_EEFPose_Control/# 手臂末端位姿控制
│   ├── Object_Detect_Yolo/   # 分割、深度与点云处理
│   └── ...
├── Behavioral/               # 抓取、接触式放置、语义导航、策略训练与推理
├── Solver/                   # 抓取模式、位姿序列、导航相关求解
├── skill_generation_tool/    # YAML 描述到 Python 代码骨架
├── docs/                     # 能力开发规范
├── images/                   # 原设计图
└── MODEL_FILES.md            # 单独配置的权重及校验信息
```

| 层次 | 主要内容 | 代表入口 |
| --- | --- | --- |
| Atom | 夹爪、关节、末端位姿、躯干、头部、模式切换、力反馈、坐标转换、底盘移动与导航、IK、YOLO 与 AprilTag 感知 | [GripperControl](Atom/Gripper_Control/Galaxea_R1Pro/scripts/main.py)、[ConnectRos](Atom/Communication/Connect_Ros.py) |
| Behavioral | 组合原子能力实现抓取、接触式放置、语义导航；另包含 ACT/HIT 训练与离线推理代码 | [GrabUp](Behavioral/Grab_Up/Galaxea_R1Pro/scripts/main.py)、[BoxPlaceAlign](Behavioral/Put_down/Galaxea_R1Pro/scripts/main_x.py)、[ACT 训练](Behavioral/VLA/ACT_simu/scripts/main_train.py) |
| Solver | 根据场景信息计算抓取模式、抓取位姿序列或底盘候选位置 | [GraspMode](Solver/GraspMode/Galaxy/scripts/main.py)、[GraspSequenceSolver](Solver/GraspSeq/Galaxy/scripts/main.py)、[NavSolver](Solver/Nav/Galaxea/scripts/main.py) |

典型能力目录由 `packages/` 存放描述、模型或资源，`scripts/` 存放实现，同能力目录下的 `Utils/` 存放工具代码。ROS 配套包还包含 `src/`、`launch/`、消息定义和机器人模型。平台目录代表特定适配实现，不能据此推断同名能力在所有机器人上均可用。

## 实际执行路径

以 Galaxea 抓箱行为为例，应用调用 `GrabUp.grab_up(...)`，传入箱体中心、尺寸和 `left`、`right` 或 `both` 抓取模式。该类在初始化时创建以下原子能力：

```text
应用提供目标、抓取模式与箱体参数
    → GrabUp.grab_up()
    → 单臂 / 双臂 / 特殊垛位动作分支
    → EEFController、ForceFeedback、TorsoControl、WooshMove
    → ConnectRos / roslibpy
    → rosbridge 对接的机器人话题或服务
```

[抓取实现](Behavioral/Grab_Up/Galaxea_R1Pro/scripts/main.py)组合接近、力反馈微调、抬升及躯干调整等操作；[接触式放置实现](Behavioral/Put_down/Galaxea_R1Pro/scripts/main_x.py)组合末端控制、力反馈、坐标转换和夹爪控制。它们通过函数调用组织动作，具体接口、阈值和位置偏移仍取决于当前机器人与场景。

求解层与执行层分别提供入口。例如 `GraspSequenceSolver.get_graspsequence(...)` 返回位姿序列和抓取模式；`GrabUp.grab_up(...)` 使用自己的动作流程。应用需明确选择使用哪条路径，并完成目标信息和执行结果的传递。本仓库没有把所有 Solver 和 Behavioral 自动串联成一条统一流水线。

基础接口也包含反馈判断。[Galaxea 夹爪控制](Atom/Gripper_Control/Galaxea_R1Pro/scripts/main.py)发布目标位置、订阅左右夹爪反馈，按位置容差和超时时间返回控制结果。部分状态获取函数在反馈缺失时会退出进程，接入上层任务前应审阅其错误处理约定。

## 最小例子：离线生成双臂抓取位姿

以下例子调用现有 `GraspSequence.solve_dual()`，只计算和打印位姿，不创建 ROS 连接，也不发送运动指令。以 Python 3.10 或以上的独立环境为例，在仓库根目录执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy

python - <<'PY'
from Solver.GraspSeq.Utils.Utils import BoxConfig, GraspSequence

box = BoxConfig(width=0.600, depth=0.400, height=0.340)
sequence = GraspSequence().solve_dual(box, target_pose=[0.65, 0.0, 0.36])

for step, arm_poses in sequence.items():
    print(step, {arm: pose.to_tuple() for arm, pose in arm_poses.items()})
PY
```

按当前实现，结果包含 `step1` 至 `step5`，每步包含 `left_pose` 与 `right_pose`。`Pose.to_tuple()` 依次输出位置、姿态、坐标系以及容差、超时和循环频率等参数。示例显式使用米级箱体尺寸，姿态沿用源码中 `90.0`、`-125.0` 等数值约定；对接控制器时需要核对角度单位与坐标系。

这里得到的是预设几何规则产生的目标位姿序列。输出尚未经过机器人可达性、碰撞与轨迹约束核验，不能直接视作可执行轨迹。相应代码见 [Solver/GraspSeq/Utils/Utils.py](Solver/GraspSeq/Utils/Utils.py)。

## 依赖与机器人适配

仓库根目录当前没有统一的 `requirements.txt` 或 `pyproject.toml`。请按选用的能力建立环境，以下为源码中的主要依赖入口：

| 使用范围 | 需要准备的组件 |
| --- | --- |
| 上述离线位姿例子 | Python、NumPy |
| YAML 代码生成 | PyYAML |
| ROS bridge 接口 | `roslibpy`；机器人端可访问的 rosbridge、对应话题与服务、消息类型及驱动 |
| 视觉与点云相关能力 | 按实际导入准备 NumPy、OpenCV、SciPy、scikit-learn；YOLO 入口另依赖 Ultralytics 与 PyTorch |
| ACT/HIT 训练和推理 | PyTorch 及模型代码依赖、数据集配置与数据、归一化信息和权重；当前推理代码显式调用 CUDA |
| Agibot G2 接口 | 平台提供的 `agibot_gdk` 及配套运行环境 |
| AprilTag 配套 ROS 包 | 对应 ROS 工作空间、包依赖、相机数据和标定配置，参见各包的 `package.xml` 与 launch 文件 |

以上按功能列出依赖，未提供全库统一版本锁定。完整依赖需沿选中入口的导入链核对。源码中的 ROS 消息类型同时存在不同平台写法，应以机器人端实际接口为准。

上机前先核对目标能力的构造参数、话题或服务名称、消息字段、坐标系、单位、标定数据、关节及工作空间约束。已有脚本含场景默认地址、绝对资源路径、固定偏移与演示动作，应按部署环境替换。部分 `__main__` 示例会直接连接并移动机器人，阅读源码后再在受控环境中执行。

### 与 AbilityFramework-cpp 配合

[AbilityFramework-cpp](https://github.com/starloveyang/AbilityFramework-cpp)侧重能力资源、流程与进程生命周期管理，本仓库提供具体 Python 能力实现。当前未提供直接加载本库全部 Python 类和描述文件的配套适配层。

接入时需要为选定能力包装独立进程入口，将本库的类名、方法、参数与结果映射到框架资源，并补齐该框架要求的包目录、CRD/CR、HTTP 生命周期与心跳接口。本库 YAML 的 `metadata.Ab_name`、`paramaters` 和 `config` 描述不能直接作为该框架的 CRD 使用。

## 用 YAML 生成新能力骨架

能力描述通常包含：

- `kind`、`spec.version`：能力类别与版本。
- `metadata.Ab_name`、`metadata.Ro_name`：类名与平台标识。
- `paramaters`：方法的输入、输出与说明。该字段沿用源码中的拼写。
- `config`：连接参数与 `publish*`、`subscribe*`、`service*`、`action*` 配置。

YAML 用于描述和生成代码。现有控制类常在 Python 中直接定义连接与话题，修改 YAML 后需要同步实现或重新生成骨架，运行时行为应以实际入口源码为准。

在仓库根目录生成一个夹爪控制草稿：

```bash
python -m pip install PyYAML
mkdir -p generated
python skill_generation_tool/skill_generation_tool \
  Atom/Gripper_Control/Galaxea_R1Pro/packages/GripperControl.yaml \
  -o generated/gripper_controller.py
```

实际命令入口为 [skill_generation_tool/skill_generation_tool](skill_generation_tool/skill_generation_tool)，生成逻辑位于 [code_generator.py](skill_generation_tool/code_generator.py)。生成结果包含类、通信初始化、回调、方法签名与文档字符串，业务方法仍需填充。草稿还要调整 `Communication` 和 `Utils` 导入路径、检查参数及补齐消息构造，再放入目标能力目录；生成成功不代表机器人功能已实现。

## 模型权重与学习策略

模型文件单独配置，当前源码快照未包含 `.pt`、`.ckpt` 权重。原文件路径、大小与 SHA256 见 [MODEL_FILES.md](MODEL_FILES.md)。取得对应权重后，还需按具体入口配置加载路径。

`Behavioral/VLA/ACT_simu` 目录包含 ACT/HIT 的训练、数据处理和离线推理实现。目录名 `VLA` 不表示这些代码已经提供统一的语言条件机器人接口。训练依赖数据集描述与相机、状态、动作维度；推理还读取训练配置 JSON、归一化信息及检查点。相关入口为 [main_train.py](Behavioral/VLA/ACT_simu/scripts/main_train.py)、[main_Inference.py](Behavioral/VLA/ACT_simu/scripts/main_Inference.py) 和 [base.yaml](Behavioral/VLA/ACT_simu/scripts/utils/configs/base.yaml)。默认数据及模型路径需按实际环境调整。

## 当前验证范围

文档中的离线双臂位姿生成调用已执行，返回五步左右臂位姿。该检查覆盖纯几何输出，不代表真实机器人抓放、感知或模型训练已通过验证。各平台适配和场景效果需在对应软硬件环境中分别验证。

## 原始署名与第三方代码

保留原项目文档中的署名：

- 创建人：刘鑫。
- 参与人：丁小杰、李钒民、李涛、马欣华、孟佳琪、王伟、魏轩。
- 原团队：项目部，能力开发组。
- 原文档版本：`v2.x.x`；原更新记录为 `2.0.0`，日期 `2026-05-07`，修订人刘鑫。

仓库包含第三方代码及其已有声明，例如 [apriltag_ros 的 BSD 声明](Atom/Object_Detect_apritag/Leju_4Pro_1/packages/apriltag_ros/package.xml)、[DETR 的 Apache-2.0 许可证](Behavioral/VLA/ACT_simu/scripts/utils/utils_Model/detr/LICENSE)和 [DETR HIT 目录的 Apache-2.0 许可证](Behavioral/VLA/ACT_simu/scripts/utils/utils_Model/detr_hit/LICENSE)。相应源码中的作者和版权声明予以保留。根目录当前未设置统一许可证，各组件的许可证与归属应分别查看。
