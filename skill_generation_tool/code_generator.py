#! /usr/bin/env python3
# -*- coding: utf-8 -*-

"""
代码生成器模块
根据YAML配置文件生成Python类文件
"""

import logging
import re
from typing import Dict, List, Optional


class CodeGenerator:
    """基于YAML配置的代码生成器"""

    def __init__(self, yaml_config: dict):
        """
        初始化代码生成器
        
        Args:
            yaml_config: 解析后的YAML配置字典
        """
        self.config = yaml_config
        self.metadata = yaml_config.get('metadata', {})
        self.parameters = yaml_config.get('paramaters', {})
        self.config_section = yaml_config.get('config', {})
        
        # 提取关键信息
        self.class_name = self.metadata.get('Ab_name', 'DefaultClass')
        self.ros_host = self.config_section.get('ros_host', '192.168.1.235')
        self.ros_port = self.config_section.get('ros_port', 9091)
        
        # 解析发布者、订阅者、服务和action配置
        self.publishers = self._parse_publishers()
        self.subscribers = self._parse_subscribers()
        self.services = self._parse_services()
        self.actions = self._parse_actions()
        
        # 生成publisher字典变量名
        self.pub_dict_name = self._generate_pub_dict_name()
        
        # 生成状态变量名
        self.state_vars = self._generate_state_vars()

    def _parse_publishers(self) -> List[dict]:
        """解析发布者配置"""
        publishers = []
        for key, value in self.config_section.items():
            if key.startswith('publish') and isinstance(value, dict):
                publishers.append({
                    'topic': value.get('topic', ''),
                    'message_type': value.get('message', '')
                })
        return publishers

    def _parse_subscribers(self) -> List[dict]:
        """解析订阅者配置"""
        subscribers = []
        for key, value in self.config_section.items():
            if key.startswith('subscribe') and isinstance(value, dict):
                subscribers.append({
                    'topic': value.get('topic', ''),
                    'message_type': value.get('message', ''),
                    'callback': value.get('callback', '')
                })
        return subscribers

    def _parse_services(self) -> List[dict]:
        """解析服务配置"""
        services = []
        for key, value in self.config_section.items():
            if key.startswith('service') and isinstance(value, dict):
                services.append({
                    'topic': value.get('topic', ''),
                    'message_type': value.get('message', '')
                })
        return services

    def _parse_actions(self) -> List[dict]:
        """解析action配置"""
        actions = []
        for key, value in self.config_section.items():
            if key.startswith('action') and isinstance(value, dict):
                actions.append({
                    'name': value.get('name', ''),
                    'message_type': value.get('type', '')
                })
        return actions

    def _generate_pub_dict_name(self) -> str:
        """生成publisher字典变量名"""
        # TorsoControl -> torso_pub
        name = self.class_name.lower()
        # 移除control等后缀，简化命名
        if name.endswith('control'):
            name = name[:-7]
        return f"{name}_pub"

    def _generate_state_vars(self) -> List[dict]:
        """生成状态变量列表"""
        state_vars = []
        for sub in self.subscribers:
            topic = sub['topic']
            # 从话题路径提取名称
            # /hdas/feedback_torso -> torso_joint_state
            # /hdas/feedback_status_torso -> torso_status
            topic_parts = topic.strip('/').split('/')
            last_part = topic_parts[-1] if topic_parts else ''
            
            # 去掉 feedback_ 前缀
            if last_part.startswith('feedback_'):
                var_name = last_part[9:]  # 去掉 'feedback_'
            else:
                var_name = last_part
            
            # 转换为 snake_case
            var_name = re.sub(r'(?<!^)(?=[A-Z])', '_', var_name).lower()
            
            # 根据话题类型添加合适的后缀
            if 'status' in last_part:
                var_name = f"{var_name}"
            elif 'joint' in last_part or 'state' in last_part:
                # 如果已经包含 joint 或 state，不再添加
                if not var_name.endswith('_state'):
                    var_name = f"{var_name}_state"
            else:
                var_name = f"{var_name}_state"
            
            state_vars.append({
                'var_name': var_name,
                'topic': topic,
                'callback': sub['callback']
            })
        
        return state_vars

    def generate(self) -> str:
        """生成完整的Python代码"""
        code_parts = [
            self._generate_imports(),
            self._generate_class_definition(),
            self._generate_init_method(),
            self._generate_init_topics_method(),
            self._generate_callback_methods(),
            self._generate_creat_msg_method(),
            self._generate_business_methods(),
            self._generate_close_method(),
            self._generate_main_block()
        ]
        
        return '\n\n'.join(code_parts) + '\n'

    def _generate_imports(self) -> str:
        """生成导入语句"""
        return '''#! /usr/bin/env python3
# -*- coding: utf-8 -*-

import logging, time, roslibpy, threading, sys, os, copy
from typing import Optional, List

# 导入通信类
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'Communication'))
from Connect_Ros import ConnectRos

# 导入通用工具函数
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'Utils'))
from Utils import Func'''

    def _generate_class_definition(self) -> str:
        """生成类定义"""
        description = self.config.get('description', f'{self.class_name}控制器')
        
        return f'''class {self.class_name}:
    
    """{description}"""'''

    def _generate_init_method(self) -> str:
        """生成__init__方法"""
        # 生成状态变量初始化
        state_var_inits = []
        for var in self.state_vars:
            state_var_inits.append(f"        self.{var['var_name']}: Optional[dict] = None  # 状态变量")
        
        state_vars_code = '\n'.join(state_var_inits) if state_var_inits else "        pass"
        
        # 条件生成publisher、services和actions字典初始化
        pub_dict_init = f"        self.{self.pub_dict_name} = {{}}" if self.publishers else ""
        services_init = "        self.services = {}" if self.services else ""
        actions_init = "        self.actions = {}" if self.actions else ""
        
        # 如果都没有，至少保留一个空行
        if not pub_dict_init and not services_init and not actions_init:
            init_dicts = "        pass"
        else:
            init_dicts = '\n'.join(filter(None, [pub_dict_init, services_init, actions_init]))
        
        return f'''    def __init__(self, ros_host: str = '{self.ros_host}', ros_port: int = {self.ros_port}, ros_connect: bool = True, ros=None):
        
        # 初始化工具函数
        self.Func_tool = Func(log_level=logging.INFO)

        # 创建ROS连接
        self.ros_connection = ConnectRos(ros_host=ros_host, ros_port=ros_port, ros_connect=ros_connect, ros=ros)
        if not self.ros_connection.connect_flag:
            logging.error("ROS连接失败")
            raise RuntimeError("ROS连接失败，无法初始化控制器")

        # 状态变量
{state_vars_code}

        self.subscribers = {{}}
{init_dicts}

        self.state_lock = threading.Lock()

        # 初始化话题和服务
        self._init_topics_and_services()'''

    def _generate_init_topics_method(self) -> str:
        """生成_init_topics_and_services方法"""
        lines = ['    def _init_topics_and_services(self):', '        """初始化ROS话题和服务"""', '']
        
        # 生成发布者
        for pub in self.publishers:
            lines.append(f"        self.ros_connection.create_publisher(")
            lines.append(f"            topic='{pub['topic']}',")
            lines.append(f"            message_type='{pub['message_type']}'")
            lines.append(f"        )")
            lines.append('')
        
        # 生成服务
        for svc in self.services:
            lines.append(f"        self.ros_connection.create_service(")
            lines.append(f"            topic='{svc['topic']}',")
            lines.append(f"            message_type='{svc['message_type']}'")
            lines.append(f"        )")
            lines.append('')
        
        # 生成action
        for act in self.actions:
            lines.append(f"        self.ros_connection.create_action(")
            lines.append(f"            topic='{act['name']}',")
            lines.append(f"            message_type='{act['message_type']}'")
            lines.append(f"        )")
            lines.append('')
        
        # 生成订阅者（仅当有订阅者时才生成）
        for sub in self.subscribers:
            lines.append(f"        # 订阅{sub['topic'].split('/')[-1]}")
            lines.append(f"        self.ros_connection.create_subscriber(")
            lines.append(f"            topic='{sub['topic']}',")
            lines.append(f"            message_type='{sub['message_type']}',")
            lines.append(f"            callback=self.{sub['callback']}")
            lines.append(f"        )")
            lines.append('')
        
        # 复制publishers、services和actions
        if self.publishers:
            lines.append(f"        self.{self.pub_dict_name} = self.ros_connection.publishers.copy()")
        if self.services:
            lines.append(f"        self.services = self.ros_connection.services.copy()")
        if self.actions:
            lines.append(f"        self.actions = self.ros_connection.actions.copy()")
        
        return '\n'.join(lines)

    def _generate_callback_methods(self) -> str:
        """生成回调方法"""
        methods = []
        
        for sub in self.subscribers:
            callback_name = sub['callback']
            var_name = None
            # 找到对应的状态变量
            for state_var in self.state_vars:
                if state_var['callback'] == callback_name:
                    var_name = state_var['var_name']
                    break
            
            if var_name:
                method = f'''    def {callback_name}(self, msg: dict):
        """{sub['topic'].split('/')[-1]}回调"""
        with self.state_lock:
            self.{var_name} = msg'''
                methods.append(method)
        
        return '\n\n'.join(methods) if methods else '    pass'

    def _generate_business_methods(self) -> str:
        """生成业务方法"""
        methods = []
        
        for method_name, method_config in self.parameters.items():
            # 跳过close方法，单独处理
            if method_name == 'close':
                continue
            
            inputs = method_config.get('inputs', {})
            outputs = method_config.get('outputs', {})
            
            # 生成方法签名
            sig_lines = [f"    def {method_name}(self"]
            
            # 处理输入参数
            if isinstance(inputs, dict):
                # 检查是否是简单类型（无参数的情况）
                if 'type' in inputs and 'description' in inputs and len(inputs) == 2:
                    # 这是无参数的情况，如 get_torso_positions
                    pass
                else:
                    # 正常的参数字典
                    for param_name, param_info in inputs.items():
                        # 跳过type和description字段（它们属于方法级别）
                        if param_name in ['type', 'description']:
                            continue
                        
                        if isinstance(param_info, dict):
                            param_type = param_info.get('type', 'Any')
                            # 检查是否有默认值（从description中提取）
                            default_value = self._extract_default_value(
                                param_info.get('description', ''), 
                                param_type
                            )
                            
                            if default_value is not None:
                                sig_lines.append(f"            {param_name}: {param_type} = {default_value}")
                            else:
                                sig_lines.append(f"            {param_name}: {param_type}")
            
            # 生成返回类型
            output_type = outputs.get('type', 'None') if isinstance(outputs, dict) else 'None'
            sig_lines.append(f"    ) -> {output_type}:")
            
            method_sig = ',\n'.join(sig_lines)
            
            # 生成docstring
            docstring = self._generate_docstring(method_name, method_config)
            
            # 组合方法
            method_code = f'''{method_sig}
{docstring}
        pass'''
            
            methods.append(method_code)
        
        return '\n\n'.join(methods) if methods else '    pass'

    def _extract_default_value(self, description: str, param_type: str = '') -> Optional[str]:
        """从描述中提取默认值，只有在描述中明确提到'默认'时才返回"""
        # 匹配 "默认[xxx]" 模式（列表形式）
        match = re.search(r'默认\[([^\]]+)\]', description)
        if match:
            return f"[{match.group(1)}]"
        
        # 匹配 "默认xxx" 模式（单个值）
        match = re.search(r'默认(\d+\.?\d*)', description)
        if match:
            value = match.group(1)
            # 根据类型决定是否需要引号
            if 'str' in param_type.lower() or 'string' in param_type.lower():
                return f"'{value}'"
            return value
        
        # 如果没有明确提到默认值，返回None（不添加默认值）
        return None

    def _generate_docstring(self, method_name: str, method_config: dict) -> str:
        """生成方法docstring"""
        inputs = method_config.get('inputs', {})
        outputs = method_config.get('outputs', {})
        
        lines = ['        """']
        
        # 方法描述（从第一个参数的description或使用方法名）
        if isinstance(inputs, dict):
            # 检查是否是简单类型（无参数的情况）
            if 'type' in inputs and 'description' in inputs and len(inputs) == 2:
                # 无参数方法，使用inputs的description
                desc = inputs.get('description', f'{method_name}方法')
                lines.append(f"        {desc}")
            elif inputs:
                # 有参数的情况，从第一个参数获取描述
                # 过滤掉type和description字段
                real_params = {k: v for k, v in inputs.items() if k not in ['type', 'description'] and isinstance(v, dict)}
                if real_params:
                    first_param = list(real_params.values())[0]
                    desc = first_param.get('description', f'{method_name}方法')
                    # 取第一句作为方法描述
                    lines.append(f"        {desc.split('，')[0].split(',')[0]}")
                else:
                    lines.append(f"        {method_name}方法")
            else:
                lines.append(f"        {method_name}方法")
        else:
            lines.append(f"        {method_name}方法")
        
        lines.append('        ')
        
        # Args部分
        if isinstance(inputs, dict) and inputs:
            # 过滤出真正的参数
            real_params = {k: v for k, v in inputs.items() if k not in ['type', 'description'] and isinstance(v, dict)}
            if real_params:
                lines.append('        Args:')
                for param_name, param_info in real_params.items():
                    param_desc = param_info.get('description', '')
                    lines.append(f"            {param_name}: {param_desc}")
        
        # Returns部分
        if isinstance(outputs, dict):
            output_desc = outputs.get('description', '')
            output_type = outputs.get('type', 'None')
            if output_desc:
                lines.append('        ')
                lines.append('        Returns:')
                lines.append(f"            {output_type}: {output_desc}")
        
        lines.append('        """')
        
        return '\n'.join(lines)

    def _generate_close_method(self) -> str:
        """生成close方法"""
        return '''    def close(self):
        """关闭连接"""
        self.Func_tool.safe_close(self.ros_connection, 'close', "ROS连接")
        logging.info("控制器已关闭，ROS连接终止")'''
    
    def _generate_creat_msg_method(self) -> str:
        """生成消息类型创建方法"""
        return '''    def _creat_msg(self):
        """创建相关的消息"""
        logging.info("创建控制消息")'''

    def _generate_main_block(self) -> str:
        """生成if __name__ == '__main__'代码块"""
        class_var_name = self.class_name[0].lower() + self.class_name[1:]
        
        return f'''# 使用示例
if __name__ == '__main__':
    # 创建控制器
    {class_var_name} = {self.class_name}(ros_host='{self.ros_host}', ros_port={self.ros_port})

    try:
        # TODO: 添加使用示例代码
        logging.info("控制器创建成功")

    except KeyboardInterrupt:
        logging.info("\\n用户中断程序")
    except Exception as e:
        logging.error(f"程序运行出错: {{e}}")
    finally:
        {class_var_name}.close()
        logging.info("连接已关闭")'''


class UtilsGenerator:
    """Utils.py 文件生成器"""

    def __init__(self, project_name: str = None, description: str = None):
        """
        初始化工具函数生成器
        
        Args:
            project_name: 项目名称（用于日志）
            description: 项目描述
        """
        self.project_name = project_name or "通用"
        self.description = description or f"{self.project_name}控制通用工具函数库"

    def generate(self) -> str:
        """生成完整的Utils.py代码"""
        return self._generate_utils_code()

    def _generate_utils_code(self) -> str:
        """生成Utils.py文件内容"""
        code_template = '''"""
{description}
提供日志配置、单位转换、消息构造等通用功能
"""

import logging

class Func:
    """{project_name}控制工具函数库"""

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
                logging.warning(f"{{connection_name}}对象为None，无需关闭")
                return
            if hasattr(connection_obj, close_method):
                close_func = getattr(connection_obj, close_method)
                if callable(close_func):
                    close_func()
                    logging.info(f"{{connection_name}}已关闭")
            else:
                logging.warning(f"{{connection_name}}没有{{close_method}}方法")
        except Exception as e:
            logging.error(f"关闭{{connection_name}}时出错: {{e}}")
'''
        return code_template.format(
            description=self.description,
            project_name=self.project_name
        )
