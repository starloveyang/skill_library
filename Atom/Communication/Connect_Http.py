import json
import logging
import subprocess
from typing import Dict, Any

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s')

class ConnectHttp:
    def __init__(self, http_host: str = '172.130.0.100', http_port: int = 8080):

        if not http_host or not isinstance(http_host, str):
            raise ValueError("http_host 必须是非空字符串")
        
        if not isinstance(http_port, int) or http_port < 1 or http_port > 65535:
            raise ValueError("http_port 必须是 1-65535 范围内的整数")

        self.http_host = http_host
        self.http_port = http_port
        self.simulation_url = f"http://{http_host}:{http_port}/api/v1/mujoco/control/robot_control"

        logging.info("HTTP 连接已建立，URL: %s", self.simulation_url)

    def send_command(self, payload: Dict[str, Any], timeout: float = 10.0) -> bool:
        url = self.simulation_url

        curl_cmd = [
            "curl",
            "-sS",  # 静默模式+显示错误
            "-X", "POST",
            url,
            "-H", "Content-Type: application/json",
            "-d", json.dumps(payload),
            "--max-time", str(int(timeout))  # 超时保护
        ]

        logging.info("发送机器人控制命令到: %s", url)
        # result = subprocess.run(curl_cmd, capture_output=True, text=True)

        # if result.returncode != 0:
        #     error_msg = result.stderr.strip() or "curl执行失败"
        #     self.control_error = error_msg  # 保存错误信息
        #     logging.error("控制命令发送失败：%s", error_msg)
        #     return False

        
        # response_text = result.stdout.strip()
        # self.control_result = {"raw_response": response_text}  # 保存响应
        # logging.info("控制命令发送成功，返回：%s", response_text)
        # return True

        try:
            result = subprocess.run(curl_cmd, capture_output=True, text=True)

            response_info = {
                'success': result.returncode == 0,
                'status_code': None,
                'response': None,
                'error': None
            }

            if result.returncode != 0:
                error_msg = result.stderr.strip() or "curl执行失败"
                response_info['error'] = error_msg
                self.last_error = error_msg
                self.last_response = response_info
                logging.error("请求失败[%s]：%s", url, error_msg)
            else:
                response_text = result.stdout.strip()
                response_info['response'] = response_text
                
                # 尝试解析JSON响应
                try:
                    if response_text:
                        response_info['response'] = json.loads(response_text)
                except json.JSONDecodeError:
                    # 如果不是JSON,保持原始字符串
                    pass
                    
                self.last_response = response_info
                logging.info("请求成功[%s]，响应: %s", url, response_text)
            
            return response_info

        except subprocess.TimeoutExpired:
            error_msg = f"请求超时({timeout}秒)"
            response_info = {
                'success': False,
                'status_code': None,
                'response': None,
                'error': error_msg
            }
            self.last_error = error_msg
            self.last_response = response_info
            logging.error("请求超时[%s]", url)
            return response_info
        except Exception as e:
            error_msg = f"请求异常: {str(e)}"
            response_info = {
                'success': False,
                'status_code': None,
                'response': None,
                'error': error_msg
            }
            self.last_error = error_msg
            self.last_response = response_info
            logging.error("请求异常[%s]: %s", url, error_msg)
            return response_info