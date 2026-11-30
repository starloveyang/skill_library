# 提交规范

```markdown
- 分支建立规范：
V1.x.x - 主分支
develop-name  - 开发分支  --示例 develop-刘鑫（开发结束后都需要合到主分支）
feature/功能名 - 功能开发分支 --示例 feature-刘鑫
bugfix/问题名 - 问题修复分支 同上
test/测试 - 测试分支 同上

- commit上传规范
feat（type）: 新功能  示例：feat(Add)：获取RGB和深度图像，返回UV的值     以下提交过程都同上 
fix: 修补 bug
docs: 文档变更
refactor: 重构（即不是新增功能，也不是修改bug的代码变动）
test: 增加测试
revert: 回滚之前的提交
```

# 创建人: 刘鑫

### 参与人： 丁小杰、李钒民、李涛、马欣华、孟佳琪、王伟、魏轩
### 部门: 项目部--能力开发组
### 文档ID:
### 版本号 : v2.x.x 

### 更新历史

| 版本号   | 更新日期       | 修订人 | 描述                                 |
|-------|------------|--------|--------------------------------------|
| 2.0.0 | 2026-05-07 | 刘鑫   | 第二版技能库设计文档，按照当前的结构将整个技能库设计为三层结构，分为通信层、工具层和控制层 |

#### 架构设计目标

#### 技能库

```html
- 技能的定义、上传、下载、版本管理
- 技能的检索
- 技能的代码管理
- 技能的组合
- 技能的开发、测试环境管理（后续开发）
```

#### 整体架构设计

##### 模型架构图
![模型结构图](images/模型结构图.png)

##### 模型详细设计
![模型详细设计图](images/模块详细设计图.png)

#### 能力源码
- 参考现有的能力文档但是进行简化，以下为一个典型技能相关代码文件

```yaml
- AtomAbility_xxx_x.x.x （文件夹表明当前是什么能力，xxx是当前能力的名称  x.x.x代表版本号，示例1.0.2,1代表当前技能库的版本 0代表机器人版本  2代表原子技能版本随着机器人软硬件版本更新而更新 ）
  - packages(当前能力的依赖文件夹)
    - xxx.pth(模型依赖文件)
    - xxx.onnx（模型依赖文件）
    - xxx.yaml（当前模型库描述文件，具体在如下代码块中进行详细书写）
  - src(c++源码文件夹)
    -----(如果代码依赖较多，请在当前文件夹下自建文件夹）
    - xxx_main.cpp(源码主文件)
    - xxx_utils_xxx.cpp(源码依赖文件，第一个xxx是当前能力的名称，utils代表当前是主函数调用函数，xxx代表当前调用函数的具体作用)
  - scripts（python源码文件夹）
    -----(如果代码依赖较多，请在当前文件夹下自建文件夹）
    - xxx_main.py(源码主文件)
    - xxx_utils_xxx.py(源码依赖文件，第一个xxx是当前能力的名称，utils代表当前是主函数调用函数，xxx代表当前调用函数的具体作用)
  - install（待定）
  - build（待定）
  - Readme.md
  - requirments.txt, pyproject.toml（可选）
```

#### 具体代码示例：xxx.yaml

```yaml

kind: Atom  #代表当前是原子能力
spec:
  version: 2.0.0  # 当前能力的版本
  
metadata:
  Ab_name: IK  # 当前的能力--与main函数类名相同--与当前xxx.yaml的文件名字相同
  Ro_name: Leju_woosh  # 轮臂机器人
  freedom: 7  # 手臂自由度
  EEF_name: claw  # 夹爪
  
paramaters:
  control_xxx_xxx:   # 当前控制函数,需要与主函数中的控制函数命名对齐
      inuts: XXX # 输入的介绍
      outputs: XXX # 输出的相关介绍
  control_xxx_xxx:  # 当前控制函数2,需要与主函数中的控制函数命名对齐
      inputs: XXX # 输入的介绍
      outputs: XXX # 输出的相关介绍
  close:  # 通用函数（必须要带）
    inputs:
      type: "None"
      description: "无"
    outputs:
      type: "None"
      description: "关闭ROS连接"

description:
  TODO: 需要添加的描述文件
  
config:
  ros_host: 192.168.1.235  # 当前rosbrige的地址
  ros_port: 9091  # 当前rosbrige的地址
  publish1:   # 当前发布者函数
    topic: xxx  # 话题
    message: xxx  # 消息类型
  publish2:  # 当前发布者函数
    topic: xxx  # 话题
    message: xxx  # 消息类型
  service1:   # 当前发布者函数
    topic: xxx  # 话题
    message: xxx  # 消息类型
  subcribe1:  # 当前订阅者函数
    topic: xxx  # 话题
    message: xxx  # 消息类型
    callback: xxx  # callbcak函数名称
  subcribe2: # 当前订阅者函数
    topic: xxx  # 话题
    message: xxx  # 消息类型
    callback: xxx  # callbcak函数名称

```
### 以下是main.py的具体函数
```python
"""
函数的具体作用等
"""    
class xxx:
      
    def __init__(self,):
        pass

    def _init_topics_and_services(self):
        """初始化ROS话题"""
        pass
      
    def control_X(self):  

        """控制函数"""
        pass
    
    def get_x(self):
        """获取当前的状态值"""
        pass
```

### 以下是连接层的具体函数
```python
"""
函数的具体作用等
"""    
def utils_xxx():
      """功能函数一："""
      pass

class ConnectRos:
    def __init__(self,):
        pass
      
    def xxx(self,):
        """程序内部涉及到的功能函数全部采用xxx形式进行定义，或者采用装饰器@staticmethod和@classmethod"""
        pass
```

## 详细技能代码开发文档请翻阅 [Readme_JSSDK.md](docs/Readme_JSSDK.md)

## TODO 详细内容请参阅飞书文档：
https://insightos.feishu.cn/wiki/NJiIwnP23iH4V4kO6f7c1hRvnuf?from=from_copylink
