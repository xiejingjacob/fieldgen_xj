"""
OpenPI推理客户端 - 适配BoxTask转换后的LeRobot数据集
支持14关节A2D机器人和三相机系统
集成智元精灵G01实时相机数据
"""
# 可视化
import matplotlib.pyplot as plt
from datetime import datetime
import os
from PIL import Image


import numpy as np
import logging
from typing import Dict, Optional, Tuple, List
from pathlib import Path
import time
import json
import cv2
import ruckig
from openpi_client import websocket_client_policy
from openpi_client import image_tools

import threading
import time
import cv2
import numpy as np
import subprocess
import os
import asyncio
import websockets
from openpi_client import msgpack_numpy
import traceback

# 导入重构后的模块
from camera_interface import ZhiyuanCameraInterface
from robot_controller import RobotController

# 配置日志
# logging.basicConfig(level=logging.INFO)
# logger = logging.getLogger(__name__)




class TaskOpenPIClient:
    """Task专用的OpenPI推理客户端"""
    
    def __init__(
        self, 
        host: str = "localhost", 
        port: int = 8000, 
        api_key: Optional[str] = None,
        resize_size: int = 224,  # OpenPI预训练模型通常使用224x224
        action_horizon: int = 1,   # 动作预测的步数
        kinematics_server_host: Optional[str] = None,  # 本地运动学服务器地址
        kinematics_server_port: Optional[int] = None   # 本地运动学服务器端口
    ):
        """初始化客户端
        
        Args:
            host: 策略服务器IP地址
            port: 策略服务器端口
            api_key: 可选的API密钥
            resize_size: 图像调整大小
            action_horizon: 动作预测的步数
            kinematics_server_host: 本地运动学服务器地址（可选）
            kinematics_server_port: 本地运动学服务器端口（可选）
        """
        self.resize_size = resize_size
        self.action_horizon = action_horizon
        
        # 初始化策略客户端
        print(f"连接到OpenPI策略服务器: {host}:{port}")
        self.client = websocket_client_policy.WebsocketClientPolicy(
            host=host, port=port, api_key=api_key
        )
        print(f"连接服务器成功✅")
        # 获取服务器元数据
        self.server_metadata = self.client.get_server_metadata()
        print(f"服务器元数据: {self.server_metadata}")
        
        # 初始化本地运动学服务器客户端（如果配置）
        self.kinematics_client = None
        if kinematics_server_host is not None and kinematics_server_port is not None:
            print(f"连接到本地运动学服务器: {kinematics_server_host}:{kinematics_server_port}")
            try:
                self.kinematics_client = websocket_client_policy.WebsocketClientPolicy(
                    host=kinematics_server_host, port=kinematics_server_port, api_key=None
                )
                print(f"✅ 本地运动学服务器连接成功")
            except Exception as e:
                print(f"⚠️ 本地运动学服务器连接失败: {e}")
                print(f"   将直接使用原始服务器返回的动作")
                self.kinematics_client = None
        
        # 机器人配置
        self.num_joints = 14  # A2D机器人14个关节
        self.num_grippers = 2  # 2个夹爪
        self.total_dof = self.num_joints + self.num_grippers  # 总自由度：16
        self.joint_names = [
            "joint_1", "joint_2", "joint_3", "joint_4", 
            "joint_5", "joint_6", "joint_7", "joint_8",
            "joint_9", "joint_10", "joint_11", "joint_12", 
            "joint_13", "joint_14", "left_gripper", "right_gripper"
        ]
        
        print(f"客户端初始化完成 - {self.num_joints}关节机器人")

    def process_image_for_vla(self, img: np.ndarray, target_size: tuple = (256, 256)) -> np.ndarray:
        """为VLA模型处理图像，确保高质量
        
        Args:
            img: 输入图像数组
            target_size: 目标尺寸，默认(256, 256)
            
        Returns:
            处理后的图像数组
        """
        try:   
            # 转换为PIL图像
            pil_img = Image.fromarray(img)
            
            # 确保是RGB格式
            if pil_img.mode != 'RGB':
                pil_img = pil_img.convert('RGB')
            
            # 使用高质量重采样调整大小
            pil_img = pil_img.resize(target_size, Image.Resampling.LANCZOS)
            
            # 转换回numpy数组
            processed_img = np.array(pil_img)
            
            # 确保图像质量
            if np.sum(processed_img) == 0:
                print("处理后的图像全为黑色")
            
            return processed_img
            
        except Exception as e:
            print(f"处理图像失败: {e}")
            # 返回黑色图像作为fallback
            return np.zeros((*target_size, 3), dtype=np.uint8)
    
    def preprocess_images(self, images: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """预处理图像数据"""
        processed_images = {}
        
        # 修复：适配数据转换脚本的键名
        if "image" in images and images["image"] is not None:
            processed_images["observation/head_image"] = self._process_single_image(
                images["image"], "头部相机"
            )
        
        if "hand_left_image" in images and images["hand_left_image"] is not None:
            processed_images["observation/left_image"] = self._process_single_image(
                images["hand_left_image"], "左手相机"
            )
        
        if "hand_right_image" in images and images["hand_right_image"] is not None:
            processed_images["observation/right_image"] = self._process_single_image(
                images["hand_right_image"], "右手相机"
            )
        
        return processed_images
            
    def _process_single_image(self, img: np.ndarray, camera_name: str) -> np.ndarray:
        """处理单张图像 - 使用VLA图像处理函数
        
        Args:
            img: 输入图像
            camera_name: 相机名称（用于日志）
            
        Returns:
            处理后的图像
        """
        try:
            print(f"-------{camera_name}图像处理：使用VLA处理函数-------")
            print(f"原始图像信息: shape={img.shape}, dtype={img.dtype}, mean={img.mean():.2f}")
            
            # 使用VLA图像处理函数
            processed_img = self.process_image_for_vla(img, target_size=(256, 256))
            
            print(f"处理后图像信息: shape={processed_img.shape}, dtype={processed_img.dtype}, mean={processed_img.mean():.2f}")
            
            return processed_img
            
        except Exception as e:
            print(f"{camera_name}图像处理失败: {e}")
            # 返回黑色图像作为fallback
            return np.zeros((256, 256, 3), dtype=np.uint8)
    
    def preprocess_state(self, state: np.ndarray, gripper_state: np.ndarray = None) -> np.ndarray:
        """预处理机器人状态数据，包含夹爪信息
        
        Args:
            state: 14关节状态数据
            gripper_state: 2个夹爪状态数据 [left_gripper, right_gripper]
            
        Returns:
            预处理后的状态数据 (16维: 14关节 + 2夹爪)
        """
        print("="*60)
        print("=== 开始预处理机器人状态数据 ===")
        print(f"输入state: {state}")
        print(f"输入gripper_state: {gripper_state}")
        
        print(f"原始关节状态: shape={state.shape}, dtype={state.dtype}")
        print(f"原始关节状态值: {list(state)}")
        
        # 确保关节状态数据是正确的形状和类型
        if len(state) != self.num_joints:
            print(f"关节状态数据维度不匹配: 期望{self.num_joints}，实际{len(state)}")
            # 如果维度不匹配，进行填充或截断
            if len(state) > self.num_joints:
                joint_state = state[:self.num_joints]
                print(f"截断后关节状态: {list(joint_state)}")
            else:
                joint_state = np.pad(state, (0, self.num_joints - len(state)), 'constant')
                print(f"填充后关节状态: {list(joint_state)}")
        else:
            joint_state = state
            print(f"关节状态维度正确: {list(joint_state)}")
        
        # 处理夹爪状态 - 添加归一化处理
        if gripper_state is None:
            print("夹爪状态数据为空，使用零向量")
            gripper_state = np.zeros(self.num_grippers, dtype=np.float32)
        else:
            print(f"原始夹爪状态: shape={gripper_state.shape}, dtype={gripper_state.dtype}")
            print(f"原始夹爪状态值: {list(gripper_state)}")
            
            # 确保夹爪状态数据是正确的形状和类型
            if len(gripper_state) != self.num_grippers:
                print(f"夹爪状态数据维度不匹配: 期望{self.num_grippers}，实际{len(gripper_state)}")
                if len(gripper_state) > self.num_grippers:
                    gripper_state = gripper_state[:self.num_grippers]
                    print(f"截断后夹爪状态: {list(gripper_state)}")
                else:
                    gripper_state = np.pad(gripper_state, (0, self.num_grippers - len(gripper_state)), 'constant')
                    print(f"填充后夹爪状态: {list(gripper_state)}")
            else:
                print(f"夹爪状态维度正确: {list(gripper_state)}")
            
            # 归一化夹爪数据到[0,1]范围，与训练数据保持一致
            # 智元G01夹爪范围是0-120mm
            # gripper_state = np.clip(gripper_state / 120.0, 0.0, 1.0)
            # print(f"归一化后夹爪状态: {list(gripper_state)}")
            # 上面好像不需要归一化了，训练数据已经归一化过
        # 组合关节状态和夹爪状态
        combined_state = np.concatenate([joint_state.astype(np.float32), gripper_state.astype(np.float32)])
        
        print(f"最终组合状态: shape={combined_state.shape}, dtype={combined_state.dtype}")
        print(f"最终组合状态值: {list(combined_state)}")
        print("=== 机器人状态数据预处理完成 ===")
        print("="*60)
        
        return combined_state
    
    def construct_observation(
        self, 
        images: Dict[str, np.ndarray], 
        state: np.ndarray, 
        gripper_state: np.ndarray,
        prompt: str
    ) -> Dict:
        """构造OpenPI推理所需的观察数据"""
        print("===== Construct_Observation被调用 ========")
        
        # 打印输入参数
        print("=== 输入参数详情 ===")
        print(f"images keys: {list(images.keys()) if images else 'None'}")
        print(f"state: {state}")
        print(f"gripper_state: {gripper_state}")
        print(f"prompt: {prompt}")
        
        # 预处理图像
        processed_images = self.preprocess_images(images)
        
        # 预处理状态（包含夹爪）
        processed_state = self.preprocess_state(state, gripper_state)
        print("[DEBUG] processed_images keys:", processed_images.keys())

        # 构造观察数据
        observation = {
            **processed_images,  # 展开处理后的图像
            "observation/state": processed_state,
            "prompt": prompt
        }
        
        # 打印最终发送给服务器的observation
        print("=== 最终发送给服务器的observation ===")
        for key, value in observation.items():
            if isinstance(value, np.ndarray):
                print(f"{key}: shape={value.shape}, dtype={value.dtype}")
                if "state" in key:
                    print(f"  state值: {list(value)}")
                elif "image" in key:
                    print(f"  image统计: mean={value.mean():.2f}, max={value.max()}, min={value.min()}")
            else:
                print(f"{key}: {value}")
        return observation
    
    def infer(self, observation: Dict) -> Dict:
        """执行推理
        
        Args:
            observation: 观察数据字典
            
        Returns:
            推理结果，包含actions等字段
        """
        try:
            start_time = time.time()
            
            # 调用策略服务器
            result = self.client.infer(observation)
            
            inference_time = (time.time() - start_time) * 1000  # 转换为毫秒
            print(f"推理完成，耗时: {inference_time:.2f}ms")
            
            # 验证返回的动作数据
            if "actions" in result:
                actions = result["actions"]
                print(f"获得动作数据: 形状{actions.shape}")
                
                # 记录动作统计信息
                if actions.size > 0:
                    print(f"动作范围: [{actions.min():.6f}, {actions.max():.6f}]")
                
                # 如果配置了本地运动学服务器，进行逆解转换
                if self.kinematics_client is not None:
                    try:
                        print(f"\n{'='*60}")
                        print(f"[客户端] 通过本地运动学服务器进行转换...")
                        
                        # 打印发送给运动学服务器的关节角数据
                        if len(actions.shape) == 1:
                            # 单步动作
                            print(f"[客户端] 发送给运动学服务器的16维关节角+夹爪:")
                            print(f"  {actions}")
                        else:
                            # 动作块
                            for i, action in enumerate(actions):
                                print(f"[客户端] 动作 {i+1}/{len(actions)} 发送给运动学服务器的16维关节角+夹爪:")
                                print(f"  {action}")
                        
                        # 构造发送给运动学服务器的观察数据
                        # 需求：发送当前观测到的16维状态，而不是策略输出动作
                        obs_state = observation.get("observation/state", None)
                        if obs_state is None:
                            raise ValueError("observation/state 不存在，无法发送给运动学服务器")
                        
                        kinematics_obs = {
                            "actions": obs_state,
                            "observation/state": obs_state,
                            "input_type": "joints"  # 明确指定输入类型为关节角
                        }
                        
                        # 调用本地运动学服务器
                        kinematics_result = self.kinematics_client.infer(kinematics_obs)
                        print(f"{'='*60}\n")
                        
                        if "actions" in kinematics_result:
                            # 使用转换后的关节角动作
                            result["actions"] = kinematics_result["actions"]
                            print(f"✅ 逆解转换完成: 形状{result['actions'].shape}")
                        else:
                            print(f"⚠️ 运动学服务器未返回actions，使用原始动作")
                            
                    except Exception as e:
                        print(f"⚠️ 运动学服务器转换失败: {e}")
                        print(f"   使用原始服务器返回的动作")
            
            return result
            
        except Exception as e:
            print(f"推理失败: {e}")
            raise
    
    def get_action_chunk(self, observation: Dict) -> np.ndarray:
        """获取动作块数据
        
        Args:
            observation: 观察数据
            
        Returns:
            动作块数组，形状为(action_horizon, action_dim)
        """
        result = self.infer(observation)
        return result["actions"]
    
    def reset(self):
        """重置策略状态"""
        self.client.reset()
        print("策略状态已重置")
    
    def close(self):
        """关闭客户端连接"""
        # 注意：WebsocketClientPolicy没有显式的close方法
        # 但可以在这里添加清理逻辑
        print("客户端已关闭")


class RealTimeInferenceSystem:
    """实时推理系统，集成相机和推理客户端"""
    
    def __init__(
        self,
        openpi_host: str = "33.205.129.226",
        openpi_port: int = 8001,
        camera_group: List[str] = None,
        inference_interval: float = 0.1,  # 推理间隔（秒）
        display_images: bool = True,
        kinematics_server_host: Optional[str] = None,  # 本地运动学服务器地址
        kinematics_server_port: Optional[int] = None   # 本地运动学服务器端口
    ):
        """
        初始化实时推理系统
        
        Args:
            openpi_host: OpenPI服务器IP地址
            openpi_port: OpenPI服务器端口
            camera_group: 相机组列表
            inference_interval: 推理间隔
            display_images: 是否显示图像
        """
        self.inference_interval = inference_interval
        self.display_images = display_images
        self.running = False

        # 初始化相机接口
        print("初始化相机接口...")
        self.camera_interface = ZhiyuanCameraInterface(camera_group)
        
        # 初始化OpenPI推理客户端
        print("初始化OpenPI推理客户端...")
        self.inference_client = TaskOpenPIClient(
            host=openpi_host, 
            port=openpi_port,
            kinematics_server_host=kinematics_server_host,
            kinematics_server_port=kinematics_server_port
        )
        
        # 推理统计
        self.inference_count = 0
        self.total_inference_time = 0.0
        
        print("实时推理系统初始化完成")

        # 初始化机器人控制器
        print("初始化机器人控制器...")
        self.robot_controller = RobotController()


    def get_robot_state(self) -> tuple[np.ndarray, np.ndarray]:
        """
        获取机器人状态数据，包含夹爪信息
        这里需要根据实际的机器人接口来实现
        
        Returns:
            (joint_state, gripper_state): 关节状态和夹爪状态
        """
        # 返回机器人状态数据（关节+夹爪）
        return self.robot_controller.get_robot_state()
    
    # 更新后的 execute_actions 方法 
    def execute_actions(self, action_chunk: np.ndarray):
        """
        执行推理得到的动作，智能选择轨迹规划或逐步执行
        
        Args:
            action_chunk: 动作块数组，形状为(action_horizon, action_dim)
        """
        try:
            print(f"开始执行动作，动作形状: {action_chunk.shape}")
            
            # 确保动作是2D数组
            if len(action_chunk.shape) == 1:
                action_chunk = action_chunk.reshape(1, -1)
            

            print(f"action_chunk shape: {action_chunk.shape}")

            # 单步动作或简单动作，使用传统方法
            print(f"检测到单步动作，使用传统逐步执行")
            
            # 完整动作（手臂 + 夹持器）
            self.robot_controller.execute_action(action_chunk)

            
            # 记录执行完成
            print(f"动作执行完成")
            
        except Exception as e:
            print(f"执行动作失败: {e}")
            # 可以在这里添加错误恢复逻辑
            try:
                # 获取当前机器人状态以确保系统仍然正常
                current_state = self.robot_controller.get_robot_state()
                print(f"当前机器人状态: {current_state}")
            except:
                print("无法获取机器人状态，系统可能需要重启")


    def run_inference_loop(self, task_prompt: str = "pick up the red box from the table"):
        """运行推理循环"""
        print(f"开始推理循环，任务: {task_prompt}")
        self.running = True
        
        try:
            while self.running:
                loop_start_time = time.time()
                
                # 获取实时图像
                images = self.camera_interface.get_all_latest_images()
                
                print(f"[DEBUG] images keys: {list(images.keys())}") 
                #for cam_name, img in images.items():
                 #   print(f"[DEBUG] {cam_name} 图像: shape={img.shape}, dtype={img.dtype}, mean={img.mean():.2f}, max={img.max()}, min={img.min()}")

                #if not images:
               #     print("未获取到相机图像，跳过本次推理")
               #     time.sleep(self.inference_interval)
                  #  continue
                
                # 获取机器人状态（关节+夹爪）
                print("************开始获取机器人状态******************")

                robot_state = self.get_robot_state()
                print("************获取机器人状态成功******************")
                joint_state = robot_state[:14]  # 前14个是关节状态
                gripper_state = robot_state[14:]  # 后2个是夹爪状态
                
                # 构造观察数据前打印调试信息
                print("=== 调用 construct_observation 前 ===")
                import inspect
                print("函数对象 id:", id(self.inference_client.construct_observation))
                print("函数定义文件:", inspect.getfile(self.inference_client.__class__))

                # 构造观察数据
                observation = self.inference_client.construct_observation(
                    images, joint_state, gripper_state, task_prompt
                )
                
                print("=== Debug Observation ===")
                for k, v in observation.items():
                    if isinstance(v, np.ndarray):
                        print(f"{k}: shape={v.shape}, dtype={v.dtype}, mean={v.mean():.2f}, max={v.max()}, min={v.min()}")
                    else:
                        print(f"{k}: {v}")
                
                # 执行推理
                try:
                    inference_start_time = time.time()
                    action_chunk = self.inference_client.get_action_chunk(observation)
                    inference_time = time.time() - inference_start_time
                    
                    # 更新统计信息
                    self.inference_count += 1
                    self.total_inference_time += inference_time
                    
                    # 记录推理结果
                    print(f"推理 #{self.inference_count}: 动作形状{action_chunk.shape}, "
                            f"耗时{inference_time*1000:.2f}ms")
                    
                    # 执行动作序列
                    self.execute_actions(action_chunk)
                    
                except Exception as e:
                    print(f"推理失败: {e}")
                
                # 控制推理频率
                elapsed_time = time.time() - loop_start_time
                if elapsed_time < self.inference_interval:
                    time.sleep(self.inference_interval - elapsed_time)
                
        except KeyboardInterrupt:
            print("用户中断推理循环")
        except Exception as e:
            print(f"推理循环出错: {e}")
        finally:
            self.running = False
            print("推理循环结束")

    
    def _display_images(self, images: Dict[str, np.ndarray]):
        """显示相机图像"""
        try:
            for camera_name, image in images.items():
                if image is not None:
                    # 调整图像大小以便显示
                    display_image = cv2.resize(image, (640, 480))
                    
                    # 添加相机名称标签
                    cv2.putText(display_image, camera_name, (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    
                    # 添加推理信息
                    cv2.putText(display_image, f"Inference: {self.inference_count}", (10, 70), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    
                    cv2.imshow(f'{camera_name} Camera', display_image)
            
            # 检查退出条件
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.running = False
                
        except Exception as e:
            print(f"显示图像时出错: {e}")
    
    def get_performance_stats(self) -> Dict:
        """获取性能统计信息"""
        if self.inference_count > 0:
            avg_inference_time = self.total_inference_time / self.inference_count
        else:
            avg_inference_time = 0.0
        
        return {
            'total_inferences': self.inference_count,
            'avg_inference_time_ms': avg_inference_time * 1000,
            'total_inference_time_s': self.total_inference_time,
            'camera_status': self.camera_interface.get_camera_status()
        }
    
    def stop(self):
        """停止推理系统"""
        print("停止推理系统...")
        self.running = False
        
        # 关闭显示窗口
        if self.display_images:
            cv2.destroyAllWindows()
    
    def close(self):
        """关闭系统资源"""
        print("关闭推理系统...")
        self.stop()
        
        # 关闭相机接口
        if hasattr(self, 'camera_interface'):
            self.camera_interface.close()
        
        # 关闭推理客户端
        if hasattr(self, 'inference_client'):
            self.inference_client.close()
        
        # 关闭机器人控制器
        if hasattr(self, 'robot_controller'):
            self.robot_controller.close()

        print("推理系统已关闭")


class DataCollectionWebSocketClient:
    """作为WebSocket客户端连接运动学服务器，执行其下发动作并回传观测数据"""

    def __init__(
        self,
        server_host: str = "127.0.0.1",
        server_port: int = 8001,
        camera_group: Optional[List[str]] = None,
        action_settle_time: float = 2.0,
        reconnect_interval: float = 2.0,
        save_root: str = "data_logs",
    ):
        self._server_host = server_host
        self._server_port = server_port
        self._uri = f"ws://{server_host}:{server_port}"
        self._action_settle_time = action_settle_time
        self._reconnect_interval = reconnect_interval
        self._save_root = Path(save_root)

        print("初始化数据采集相机接口...")
        self.camera_interface = ZhiyuanCameraInterface(camera_group)

        print("初始化机器人控制器（仅用于状态采集/命令执行）...")
        self.robot_controller = RobotController()

        self._packer = msgpack_numpy.Packer()

        # 准备数据保存目录：head / left / right / state
        (self._save_root / "head").mkdir(parents=True, exist_ok=True)
        (self._save_root / "left").mkdir(parents=True, exist_ok=True)
        (self._save_root / "right").mkdir(parents=True, exist_ok=True)
        (self._save_root / "state").mkdir(parents=True, exist_ok=True)

    def _collect_payload(self) -> Dict[str, np.ndarray]:
        """采集三路图像与16维状态"""
        images = self.camera_interface.get_all_latest_images() or {}
        state = self.robot_controller.get_robot_state()
        return {
            "images": {
                "image": images.get("image"),
                "hand_left_image": images.get("hand_left_image"),
                "hand_right_image": images.get("hand_right_image"),
            },
            "state": state,
            "timestamp": time.time(),
        }

    def _save_payload(self, payload: Dict[str, np.ndarray]) -> None:
        """将一帧数据保存到磁盘：三路图像 + state json，对齐使用同一时间戳命名"""
        ts = payload.get("timestamp", time.time())
        ts_ms = int(ts * 1000)
        base_name = f"{ts_ms}"

        images = payload.get("images", {})
        state = payload.get("state", None)

        # 保存图像：head / left / right
        head_img = images.get("image")
        left_img = images.get("hand_left_image")
        right_img = images.get("hand_right_image")

        try:
            # 将BGR转换为RGB再保存，保证文件内通道顺序为RGB
            if head_img is not None:
                head_rgb = cv2.cvtColor(head_img, cv2.COLOR_BGR2RGB)
                head_path = self._save_root / "head" / f"{base_name}.png"
                cv2.imwrite(str(head_path), head_rgb)
            if left_img is not None:
                left_rgb = cv2.cvtColor(left_img, cv2.COLOR_BGR2RGB)
                left_path = self._save_root / "left" / f"{base_name}.png"
                cv2.imwrite(str(left_path), left_rgb)
            if right_img is not None:
                right_rgb = cv2.cvtColor(right_img, cv2.COLOR_BGR2RGB)
                right_path = self._save_root / "right" / f"{base_name}.png"
                cv2.imwrite(str(right_path), right_rgb)
        except Exception as e:
            print(f"[DataClient] 保存图像失败: {e}")

        # 保存 state 为 json
        try:
            if state is not None:
                state_path = self._save_root / "state" / f"{base_name}.json"
                with open(state_path, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "timestamp": ts,
                            "state": np.asarray(state, dtype=float).tolist(),
                        },
                        f,
                        ensure_ascii=False,
                        indent=2,
                    )
        except Exception as e:
            print(f"[DataClient] 保存 state 失败: {e}")

    async def _handle_request(self, request: dict) -> dict:
        """执行动作（如果提供）后，采集并返回数据"""
        actions = request.get("actions", None)
        if actions is not None:
            actions = np.asarray(actions, dtype=np.float32)
            if actions.ndim == 1:
                actions = actions.reshape(1, -1)
            print(f"[DataClient] 收到服务器动作，shape={actions.shape}")
            self.robot_controller.execute_action(actions)
            await asyncio.sleep(self._action_settle_time)
        else:
            print("[DataClient] 服务器请求仅需当前观测")

        payload = self._collect_payload()
        print("[DataClient] 采集完成，准备回传数据包")
        return payload

    async def _run_once(self):
        print(f"[DataClient] 尝试连接 {self._uri} ...")
        async with websockets.connect(
            self._uri,
            max_size=None,
            compression=None,
        ) as websocket:
            print(f"[DataClient] ✅ 已连接 {self._uri}")

            # 第一次消息是服务器元数据，读取并丢弃
            try:
                raw_meta = await websocket.recv()
                _ = msgpack_numpy.unpackb(raw_meta)
                print("[DataClient] 已接收服务器元数据")
            except Exception as exc:
                print(f"[DataClient] 解析服务器元数据失败: {exc}")

            # 循环：发送当前state给运动学服务器，接收关节动作并（可选）执行
            while True:
                # 采集当前观测
                payload = self._collect_payload()
                # 保存本次数据包到磁盘
                self._save_payload(payload)
                state = payload["state"]

                obs = {
                    "state": state.astype(np.float32),
                }

                # 发送关节状态给运动学服务器
                await websocket.send(self._packer.pack(obs))
                print("[DataClient] 已发送当前 state 给运动学服务器")

                # 接收服务器返回的关节动作
                raw = await websocket.recv()
                try:
                    response = msgpack_numpy.unpackb(raw)
                except Exception as exc:
                    print(f"[DataClient] 解析服务器返回数据失败: {exc}")
                    continue

                actions = response.get("actions", None)
                if actions is not None:
                    actions = np.asarray(actions, dtype=np.float32)
                    if actions.ndim == 1:
                        actions = actions.reshape(1, -1)
                    print(f"[DataClient] 收到服务器关节命令，shape={actions.shape}")

                    # 执行动作（RobotController 内已注释真实下发，保证真机不动）
                    self.robot_controller.execute_action(actions)
                    await asyncio.sleep(self._action_settle_time)

    async def run(self):
        while True:
            try:
                await self._run_once()
            except websockets.ConnectionClosed:
                print("[DataClient] 连接被关闭，等待重连...")
            except Exception as exc:
                print(f"[DataClient] 连接或处理失败: {exc}")
                traceback.print_exc()
            await asyncio.sleep(self._reconnect_interval)


def main():
    """启动仅采集/执行的WebSocket客户端"""

    config = {
        "server_host": "127.0.0.1",
        "server_port": 8001,
        "camera_group": ['head', 'hand_left', 'hand_right'],
        "action_settle_time": 2.0,
    }

    try:
        print("=== 启动数据采集WebSocket客户端 ===")
        print(f"目标服务器: ws://{config['server_host']}:{config['server_port']}")
        client = DataCollectionWebSocketClient(
            server_host=config["server_host"],
            server_port=config["server_port"],
            camera_group=config["camera_group"],
            action_settle_time=config["action_settle_time"],
        )
        asyncio.run(client.run())
    except KeyboardInterrupt:
        print("程序被用户中断")
    except Exception as exc:
        print(f"程序执行时发生错误: {exc}")
        traceback.print_exc()
    finally:
        print("程序结束")


if __name__ == "__main__":
    main()
