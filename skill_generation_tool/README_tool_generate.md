# Skill Generation Tool - YAML代码生成器

一个基于YAML配置文件自动生成通用技能库代码框架的命令行工具。

## 功能特性

- 根据YAML配置自动生成完整的Python类文件
- 自动处理ROS连接、话题订阅/发布
- 支持Service和Action配置（自动识别并生成）
- 支持生成通用工具函数库 Utils.py
- 生成完整的方法签名和Google风格文档字符串
- 智能提取参数默认值（从description中识别"默认xxx"格式）
- 自动生成状态变量和线程锁
- 生成可执行的示例代码框架

## 使用方法

### 基本用法

```bash
# 生成通用技能库代码框架
python3 skill_generation_tool <yaml_file> -o <output_file>
# 生成通用工具函数
python3 skill_generation_tool --utils -o Utils.py --project-name "力反馈" --description "力反馈通用工具函数库"
```

### 常用示例

```bash
# 生成TorsoControl代码
python3 skill_generation_tool TorsoControl.yaml -o main.py

# 生成ArmControl代码
python3 skill_generation_tool ArmControl.yaml -o arm_controller.py

# 显示详细日志（调试模式）
python3 skill_generation_tool TorsoControl.yaml -o main.py -v

# 指定输出路径
python3 skill_generation_tool config.yaml -o ./output/controller.py

# 生成Utils.py工具函数文件
python3 skill_generation_tool --utils -o Utils.py --project-name "力反馈" --description "力反馈通用工具函数库"

# 生成默认配置的Utils.py
python3 skill_generation_tool --utils -o Utils.py

# 只指定项目名称（使用默认描述）
python3 skill_generation_tool --utils -o Utils.py --project-name "底盘控制"
```

### 命令行参数

| 参数 | 说明 | 必需 |
|------|------|------|
| `yaml_file` | 输入的YAML配置文件路径（生成Utils时可选） | 条件必需 |
| `-o, --output` | 输出的Python文件路径 | 是 |
| `-v, --verbose` | 显示详细日志信息 | 否 |
| `--utils` | 生成Utils.py工具函数文件 | 否 |
| `--project-name` | 项目名称（用于Utils.py生成） | 否 |
| `--description` | 项目描述（用于Utils.py生成） | 否 |

## YAML配置格式详解

### 完整配置示例

```yaml
kind: Atom

spec:
  version: 2.0.0

metadata:
  Ab_name: YourControllerName  # 生成的类名
  Ro_name: RobotName           # 机器人名称
  freedom: 4                   # 自由度数量
  EEF_name: null               # 末端执行器名称

paramaters:                    # 注意：这里是 paramaters（不是parameters）
  method_name:
    inputs:
      param1:
        type: "float"
        description: "参数描述，默认1.5"  # 使用“默认xxx”指定默认值
      param2:
        type: "List[float]"
        description: "列表参数描述，默认[1.0, 2.0]"  # 列表默认值用[]包裹
    outputs:
      type: "bool"
      description: "返回值描述"

description: "类的整体描述"

config:
  ros_host: 192.168.1.235
  ros_port: 9091
  
  # 发布者配置（以publish开头）
  publish1:
    topic: "/your/publish/topic"
    message: "sensor_msgs/msg/JointState"
  
  # 订阅者配置（以subscribe开头）
  subscribe1:
    topic: "/your/subscribe/topic"
    message: "sensor_msgs/msg/JointState"
    callback: "_your_callback_method"
  
  # 服务配置（以service开头）
  service1:
    topic: "/your/service/topic"
    message: "std_srvs/srv/Trigger"
  
  # Action配置（以action开头）
  action1:
    name: "/your/action/name"
    type: "control_msgs/action/FollowJointTrajectory"
```

## Utils.py 工具函数库生成

### 功能说明

`skill_generation_tool` 支持生成通用的工具函数库文件 `Utils.py`，该文件包含：

- **Func 类**：提供日志配置和安全关闭连接的功能
- **setup_logging()**：配置日志格式，支持项目名称显示
- **safe_close()**：安全关闭连接对象，带有完善的错误处理

### 使用方法

```bash
# 基本用法
python3 skill_generation_tool --utils -o Utils.py [选项]

# 带自定义项目名称和描述
python3 skill_generation_tool --utils -o Utils.py \
    --project-name "力反馈" \
    --description "力反馈通用工具函数库"

# 只指定项目名称（使用默认描述）
python3 skill_generation_tool --utils -o Utils.py --project-name "底盘控制"

# 使用默认配置
python3 skill_generation_tool --utils -o Utils.py
```

### 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--project-name` | 项目名称（用于日志显示和类docstring） | `"通用"` |
| `--description` | 项目描述（用于文件顶部docstring） | `{project_name}控制通用工具函数库` |

### 生成的代码示例

```python
"""
力反馈通用工具函数库
提供日志配置、单位转换、消息构造等通用功能
"""

import logging

class Func:
    """力反馈控制工具函数库"""

    def __init__(self, log_level=logging.INFO, project_name=None):
        self.setup_logging(log_level, project_name=project_name)

    def setup_logging(self, log_level=logging.INFO, project_name=None, log_format=None):
        """
        配置日志格式
        
        Args:
            log_level: 日志级别
            project_name: 项目名称，如果提供则显示在日志中
            log_format: 日志格式字符串
        """
        if log_format is None:
            if project_name:
                log_format = '%(asctime)s - [%(project_name)s] - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s'
            else:
                log_format = '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s'
        
        # 创建自定义日志记录器以支持项目名称
        logger = logging.getLogger()
        logger.setLevel(log_level)
        
        # 清除已有的处理器
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
        
        # 创建控制台处理器
        console_handler = logging.StreamHandler()
        console_handler.setLevel(log_level)
        
        # 如果提供了项目名称，创建自定义格式化器
        if project_name:
            class ProjectNameFilter(logging.Filter):
                def filter(self, record):
                    record.project_name = project_name
                    return True
            
            console_handler.addFilter(ProjectNameFilter())
        
        formatter = logging.Formatter(log_format)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    def safe_close(self, connection_obj, close_method='close', connection_name: str = "连接"):
        """
        安全关闭连接对象
        
        Args:
            connection_obj: 连接对象
            close_method: 关闭方法名
            connection_name: 连接名称（用于日志）
        """
        try:
            if connection_obj is None:
                logging.warning(f"{connection_name}对象为None，无需关闭")
                return
            if hasattr(connection_obj, close_method):
                close_func = getattr(connection_obj, close_method)
                if callable(close_func):
                    close_func()
                    logging.info(f"{connection_name}已关闭")
            else:
                logging.warning(f"{connection_name}没有{close_method}方法")
        except Exception as e:
            logging.error(f"关闭{connection_name}时出错: {e}")
```

### 使用场景

生成的 `Utils.py` 文件可以被其他控制器代码引用，提供统一的日志配置和资源管理功能：

```python
# 在控制器代码中使用
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'Utils'))
from Utils import Func

class MyController:
    def __init__(self):
        # 初始化工具函数
        self.Func_tool = Func(log_level=logging.INFO, project_name="我的控制器")
        
    def close(self):
        # 安全关闭ROS连接
        self.Func_tool.safe_close(self.ros_connection, 'close', "ROS连接")
```

### 注意事项

1. **项目名称**：建议在生成时为每个项目指定独特的 `--project-name`，以便在日志中区分不同模块
2. **文件位置**：通常将 `Utils.py` 放在项目的 `Utils/` 目录下，便于多个控制器共享
3. **自定义扩展**：可以根据需要在生成的 `Func` 类中添加更多通用工具方法

### 配置字段详细说明

#### 1. metadata（元数据）

| 字段 | 类型 | 说明 | 示例 |
|------|------|------|------|
| `Ab_name` | string | **必需**，生成的类名 | `TorsoControl` |
| `Ro_name` | string | 机器人名称 | `R1Pro` |
| `freedom` | int | 自由度数量 | `4` |
| `EEF_name` | string/null | 末端执行器名称 | `gripper` |

#### 2. paramaters（方法参数定义）

定义类中的业务方法，每个方法包含：

**有参数的方法：**
```yaml
method_name:
  inputs:
    param1:
      type: "float"
      description: "关节角度，默认0.5"
    param2:
      type: "List[float]"
      description: "位置列表，默认[1.0, 2.0, 3.0]"
  outputs:
    type: "bool"
    description: "是否成功"
```

**无参数的方法：**
```yaml
get_status:
  inputs:
    type: "None"
    description: "获取当前状态"
  outputs:
    type: "dict"
    description: "状态字典"
```

**重要提示：**
- 在参数的 `description` 中使用 **"默认xxx"** 或 **"默认[xxx]"** 来指定默认值
- 只有明确包含"默认"关键字时才会生成默认值
- 单个值：`默认1.5` → 生成 `param: float = 1.5`
- 列表值：`默认[1.0, 2.0]` → 生成 `param: List[float] = [1.0, 2.0]`

#### 3. config（ROS通信配置）

##### 基础配置
| 字段 | 类型 | 说明 | 默认值 |
|------|------|------|--------|
| `ros_host` | string | ROS服务器地址 | `192.168.1.235` |
| `ros_port` | int | ROS服务器端口 | `9091` |

##### 发布者配置（publish*）
以 `publish` 开头的键会被识别为发布者：
```yaml
publish1:
  topic: "/cmd_joint_states"
  message: "sensor_msgs/msg/JointState"
```

##### 订阅者配置（subscribe*）
以 `subscribe` 开头的键会被识别为订阅者：
```yaml
subscribe1:
  topic: "/feedback_torso"
  message: "sensor_msgs/msg/JointState"
  callback: "_torso_callback"  # 回调方法名
```

**状态变量命名规则：**
- `/hdas/feedback_torso` → `self.torso_state`
- `/hdas/feedback_status_torso` → `self.torso_status`
- 自动去除 `feedback_` 前缀
- 自动转换为 snake_case 格式
- 根据话题类型添加 `_state` 或 `_status` 后缀

##### 服务配置（service*）
以 `service` 开头的键会被识别为服务客户端：
```yaml
service1:
  topic: "/trigger_service"
  message: "std_srvs/srv/Trigger"
```

##### Action配置（action*）
以 `action` 开头的键会被识别为Action客户端：
```yaml
action1:
  name: "/follow_joint_trajectory"
  type: "control_msgs/action/FollowJointTrajectory"
```

## 生成的代码结构

生成的Python文件包含以下部分：

### 1. 导入语句
自动导入所需的库和模块：
- `logging`, `time`, `roslibpy`, `threading`, `sys`, `os`, `copy`
- `ConnectRos`（ROS连接类）
- `Func`（通用工具函数）

### 2. 类定义
根据 `metadata.Ab_name` 生成类，包含类的docstring。

### 3. `__init__` 方法
初始化以下内容：
- 工具函数实例（`self.Func_tool`）
- ROS连接（`self.ros_connection`）
- 状态变量（根据订阅者自动生成，如 `self.torso_state`）
- 订阅者字典（`self.subscribers`）
- 发布者字典（`self.{name}_pub`，条件生成）
- 服务字典（`self.services`，条件生成）
- Action字典（`self.actions`，条件生成）
- 线程锁（`self.state_lock`）
- 调用 `_init_topics_and_services()` 方法

### 4. `_init_topics_and_services` 方法
初始化所有ROS通信对象：
- 创建所有发布者
- 创建所有服务客户端
- 创建所有Action客户端
- 创建所有订阅者（带回调函数）
- 复制连接对象的 publishers/services/actions 到实例变量

### 5. 回调方法
为每个订阅者生成对应的回调函数：
```python
def _torso_callback(self, msg: dict):
    """torso回调"""
    with self.state_lock:
        self.torso_state = msg
```

### 6. 业务方法
根据 `paramaters` 配置生成方法：
- 完整的方法签名（包含类型注解）
- Google风格的docstring（包含Args和Returns）
- 自动提取的默认值
- 方法体为空（`pass`），需要手动实现具体逻辑

### 7. `close` 方法
安全关闭ROS连接和资源清理。

### 8. `if __name__ == '__main__'` 块
包含使用示例代码框架：
- 创建控制器实例
- try-except-finally 异常处理
- 自动调用 `close()` 方法

## 代码生成规则

### Publisher字典命名
- `TorsoControl` → `self.torso_pub`
- `ArmControl` → `self.arm_pub`
- 规则：类名转小写，去掉 `control` 后缀，添加 `_pub`

### 状态变量命名
从订阅话题路径自动推导：
- `/hdas/feedback_torso` → `self.torso_state`
- `/hdas/feedback_status_arm` → `self.arm_status`
- `/feedback/joint_states` → `self.joint_states_state`

### 默认值提取规则
只在description中明确包含"默认"关键字时提取：
- `"关节角度，默认1.5"` → 生成 `= 1.5`
- `"位置列表，默认[1.0, 2.0]"` → 生成 `= [1.0, 2.0]`
- `"关节角度为1.5"` → 不生成默认值

### 条件生成机制
- 如果没有发布者，不生成 `{name}_pub` 字典
- 如果没有服务，不生成 `services` 字典
- 如果没有Action，不生成 `actions` 字典
- 确保生成的代码简洁，不包含无用变量

## 注意事项与最佳实践

### 重要提醒

1. **方法实现**：生成的代码中，业务方法的具体实现需要手动填充（目前只有 `pass`）
2. **YAML格式**：确保YAML文件格式正确，使用 `yaml.safe_load()` 验证
3. **默认值标注**：参数默认值必须在description中明确标注（使用"默认xxx"格式）
4. **文件权限**：生成的文件会自动设置为可执行权限（755）
5. **拼写注意**：配置中使用的是 `paramaters` 而不是 `parameters`

### 最佳实践

1. **方法命名**：使用清晰的动词+名词格式，如 `set_joint_angles`、`get_torso_status`
2. **参数描述**：详细描述参数含义、单位、取值范围，并在需要时指定默认值
3. **话题命名**：遵循ROS命名规范，使用 `/namespace/topic_name` 格式
4. **回调命名**：使用下划线前缀表示内部方法，如 `_torso_callback`
5. **类型注解**：使用准确的Python类型，如 `float`、`List[float]`、`Optional[dict]`

### 常见问题

**Q: 为什么没有生成默认值？**  
A: 检查description中是否包含"默认"关键字，例如：`"角度值，默认1.5"`

**Q: 如何添加Service支持？**  
A: 在config中添加以 `service` 开头的配置项即可，代码生成器会自动识别

**Q: 状态变量命名不符合预期？**  
A: 检查订阅话题的命名，确保包含 `feedback_` 前缀，或使用标准格式

**Q: 生成的代码有语法错误？**  
A: 检查YAML格式是否正确，特别是缩进和引号的使用

## 依赖

- Python 3.x

## 文件说明

- `skill_generation_tool` - 主程序（命令行入口）
- `code_generator.py` - 代码生成器核心模块（包含 CodeGenerator 和 UtilsGenerator 类）
- `test.yaml` - YAML配置文件示例
- `test.py` - 通过YAML配置文件生成的python技能库框架示例程序
- `Utils.py` - 生成的python通用函数示例程序
- `README.md` - 详细说明文档