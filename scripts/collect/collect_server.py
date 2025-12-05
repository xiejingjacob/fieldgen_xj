#!/usr/bin/env python3
"""
本地收集服务器 - 集成G1正逆运动学
接收客户端发送的末端位姿动作，通过逆解转换为关节角后返回
"""

import asyncio
import http
import logging
import time
import traceback
import sys
from pathlib import Path

import numpy as np
from openpi_client import base_policy as _base_policy
from openpi_client import msgpack_numpy
import websockets.asyncio.server as _server
import websockets.frames
import h5py
from scipy.spatial.transform import Rotation as R

# 添加路径以导入G1运动学模块
_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))
try:
    from third_party.G1_Kinematics.G1_Kinematics import (
        ee_pose_16d_to_joints_16d,
        joints_16d_to_ee_pose_16d,
        build_model
    )
except ImportError as e:
    print(f"❌ 导入G1运动学模块失败: {e}")
    print(f"   请确保 third_party/G1_Kinematics/G1_Kinematics.py 存在")
    raise

logger = logging.getLogger(__name__)


class H5PoseIterator:
    def __init__(self, root: str | Path):
        self._root = Path(root)
        self._poses: list[np.ndarray] = []
        self._idx = 0
        try:
            for h5_path in sorted(self._root.glob("*/aligned_joints.h5")):
                pose = self._pose_from_h5(h5_path)
                if pose is not None:
                    self._poses.append(pose)
        except Exception:
            traceback.print_exc()

    def _pose_from_h5(self, h5_path: Path) -> np.ndarray | None:
        try:
            with h5py.File(str(h5_path), "r") as f:
                end = np.asarray(f["state/end"][0], dtype=np.float64)
                left_eff = float(np.asarray(f["state/left_effector"][0], dtype=np.float64))
                right_eff = float(np.asarray(f["state/right_effector"][0], dtype=np.float64))
            left_pos = end[0:3]
            left_rpy = end[3:6]
            right_pos = end[6:9]
            right_rpy = end[9:12]
            left_quat = R.from_euler("xyz", left_rpy).as_quat()
            right_quat = R.from_euler("xyz", right_rpy).as_quat()
            pose_16d = np.array([
                left_pos[0], left_pos[1], left_pos[2],
                left_quat[0], left_quat[1], left_quat[2], left_quat[3],
                right_pos[0], right_pos[1], right_pos[2],
                right_quat[0], right_quat[1], right_quat[2], right_quat[3],
                left_eff, right_eff
            ], dtype=np.float64)
            return pose_16d
        except Exception:
            traceback.print_exc()
            return None

    def __len__(self) -> int:
        return len(self._poses)

    def next(self) -> np.ndarray | None:
        if not self._poses:
            return None
        if self._idx >= len(self._poses):
            return None
        pose = self._poses[self._idx]
        self._idx += 1
        return pose


class KinematicsPolicy(_base_policy.BasePolicy):
    """
    基于正逆运动学的策略
    接收关节角，正解转换为位姿并打印
    使用预设位姿逆解为关节角返回给客户端
    """
    
    def __init__(self, target_ee_pose_16d: np.ndarray = None):
        """
        初始化运动学模型
        
        Args:
            target_ee_pose_16d: 预设的目标末端位姿（16维），如果为None则使用默认值
                格式: [左位置(3) + 左四元数(4), 右位置(3) + 右四元数(4), 左夹爪, 右夹爪]
        """
        super().__init__()
        print("正在加载G1运动学模型...")
        self.model, self.data, self.left_ids, self.right_ids, self.left_ee, self.right_ee = build_model()
        print("✅ G1运动学模型加载完成")
        
        # IK参数
        self.ik_eps = 1e-4
        self.ik_max_iter = 400
        self.ik_dt = 0.2
        self.ik_damp = 1e-6
        
        # 预设的目标末端位姿（16维）
        if target_ee_pose_16d is None:
            # 默认位姿：使用当前标定得到的双臂目标位姿 + 夹爪
            # 格式: [左位置3, 左四元数4, 右位置3, 右四元数4, 左夹爪, 右夹爪]
            self.target_ee_pose_16d = np.array([
                0.5827051,   0.38884406,  0.9037848,   # 左手位置 (m)
                0.75821567, -0.29379228,  0.54225165,  0.21156141,  # 左手四元数 [x,y,z,w]
                0.5993648,  -0.34472975,  0.87895643,  # 右手位置 (m)
               -0.30816337,  0.72448885,  0.3387421,   0.5151747,   # 右手四元数 [x,y,z,w]
                34.93,       34.98        # 左夹爪(mm), 右夹爪(mm)
            ], dtype=np.float64)
            print(f"[服务器] 使用默认目标位姿")
        else:
            self.target_ee_pose_16d = np.asarray(target_ee_pose_16d, dtype=np.float64)
            if len(self.target_ee_pose_16d) != 16:
                raise ValueError(f"目标位姿维度错误，期望16维，得到{len(self.target_ee_pose_16d)}维")
            print(f"[服务器] 使用预设目标位姿")
        
        print(f"[服务器] 目标位姿 (16维): {self.target_ee_pose_16d}")
        
    def infer(self, obs: dict) -> dict:
        """
        推理函数：将末端位姿动作转换为关节角，或接收关节角转换为位姿
        
        Args:
            obs: 观察数据，包含 "actions" 字段
                - 如果是16维末端位姿：转换为关节角
                - 如果是16维关节角：转换为位姿并打印
            
        Returns:
            包含转换后关节角的字典
        """
        try:
            # 获取关节角来源：优先使用 obs["state"]，其次 observation/state，最后 actions
            if "state" in obs:
                actions = obs["state"]
                print("[服务器] 使用 obs['state'] 作为关节输入")
            else:
                raise ValueError("观察数据中缺少 'state' 字段")
            actions = np.asarray(actions, dtype=np.float32)
            
            print(f"\n{'='*60}")
            print(f"[服务器] 收到动作: shape={actions.shape}, dtype={actions.dtype}")
            
            # 处理动作块（可能是2D数组）
            if len(actions.shape) == 1:
                # 单步动作，转换为2D
                actions = actions.reshape(1, -1)
            
            # 检查动作维度
            if actions.shape[1] != 16:
                raise ValueError(f"动作维度错误，期望16维，得到{actions.shape[1]}维")
            
            # 检测输入类型：判断是关节角还是末端位姿
            # 通过检查数值范围来判断（关节角通常在[-π, π]范围内，位置通常在[-1, 1]米范围内）
            # 更可靠的方法是检查是否有"input_type"字段，或者通过数值范围判断
            input_type = obs.get("input_type", None)
            
            # 如果没有明确指定，尝试自动判断
            if input_type is None:
                # 检查第一个动作的数值范围
                first_action = actions[0]
                # 如果前14个值（关节角）的绝对值大部分小于3.14，可能是关节角
                joint_values = first_action[:14]
                if np.all(np.abs(joint_values) < 4.0):  # 关节角通常在±π范围内
                    input_type = "joints"
                    print(f"[服务器] 自动检测：输入类型为关节角")
                else:
                    input_type = "pose"
                    print(f"[服务器] 自动检测：输入类型为末端位姿")
            else:
                print(f"[服务器] 指定输入类型: {input_type}")
            
            # 如果是关节角输入：
            #   1) 对当前关节做正解 FK，只打印“当前末端位姿”
            #   2) 使用预设目标末端位姿 self.target_ee_pose_16d 做 IK，生成关节角返回，用于控制机器人
            if input_type == "joints":
                print(f"\n[服务器] 模式: 当前关节 FK 打印 + 目标位姿 IK 控制")

                converted_actions = []
                for i, action in enumerate(actions):
                    joints_16d = action.astype(np.float64)
                    print(f"\n[服务器] 动作 {i+1}/{len(actions)} 原始16维关节角+夹爪:")
                    print(f"  {joints_16d}")

                    # 第一步：正解，得到当前末端位姿（仅用于打印，不作为IK目标）
                    try:
                        ee_pose_16d = joints_16d_to_ee_pose_16d(
                            joints_16d,
                            model=self.model,
                            data=self.data,
                            left_ids=self.left_ids,
                            right_ids=self.right_ids,
                            left_ee=self.left_ee,
                            right_ee=self.right_ee,
                        )
                        print(f"[服务器]  正解得到16维位姿+夹爪:")
                        print(f"  {ee_pose_16d}")
                    except Exception as e:
                        print(f"[服务器]  动作 {i+1} 正解转换失败: {e}")
                        traceback.print_exc()

                    # 第二步：对“预设目标末端位姿”做逆解
                    # 使用当前关节作为 IK 初始值，提高收敛性
                    q_init = None
                    try:
                        q_init = np.zeros(self.model.nq, dtype=np.float64)
                        # 左臂
                        for local_idx, joint_id in enumerate(self.left_ids):
                            idx_q = self.model.joints[joint_id].idx_q
                            q_init[idx_q] = joints_16d[local_idx]
                        # 右臂
                        for local_idx, joint_id in enumerate(self.right_ids):
                            idx_q = self.model.joints[joint_id].idx_q
                            q_init[idx_q] = joints_16d[7 + local_idx]
                    except Exception as e:
                        print(f"[服务器]  构造 IK 初始值失败: {e}")

                    try:
                        joints_16d = ee_pose_16d_to_joints_16d(
                            self.target_ee_pose_16d,
                            q_init=q_init,
                            model=self.model,
                            data=self.data,
                            left_ids=self.left_ids,
                            right_ids=self.right_ids,
                            left_ee=self.left_ee,
                            right_ee=self.right_ee,
                            ik_eps=self.ik_eps,
                            ik_max_iter=self.ik_max_iter,
                            ik_dt=self.ik_dt,
                            ik_damp=self.ik_damp,
                            verbose=False
                        )
                        converted_actions.append(joints_16d)
                        # 打印针对目标位姿IK得到的16维关节角+夹爪（将下发给机器人）
                        print(f"[服务器]  针对目标位姿IK得到16维关节角+夹爪（用于控制）:")
                        print(f"  {joints_16d}")
                        
                    except RuntimeError as e:
                        # IK 未收敛：打印警告，本次不生成控制指令
                        print(f"[服务器]  动作 {i+1} 逆解失败: {e}")
                        print("[服务器][警告] IK 未收敛，本次不下发关节指令")
                        continue
                
                # 如有成功的IK解，转换为numpy数组并返回；否则仅返回计时信息，不下发动作
                if converted_actions:
                    converted_actions = np.array(converted_actions, dtype=np.float32)
                    print(f"\n[服务器] 转换完成: shape={converted_actions.shape}")
                    print(f"{'='*60}\n")
                    return {
                        "actions": converted_actions,
                        "server_timing": {
                            "infer_ms": 0.0
                        }
                    }
                else:
                    print("\n[服务器][警告] 本次所有IK均未收敛，不下发任何关节指令")
                    print(f"{'='*60}\n")
                    return {
                        "server_timing": {
                            "infer_ms": 0.0
                        }
                    }
            
            # 如果是末端位姿输入，转换为关节角（原有逻辑）
            print(f"\n[服务器] 执行逆解：末端位姿 -> 关节角")
            
            # 获取当前状态作为IK初始值（如果提供）
            q_init = None
            if "observation/state" in obs:
                current_state = obs["observation/state"]
                current_state = np.asarray(current_state, dtype=np.float64)
                if len(current_state) == 16:
                    # 使用当前关节角作为初始值
                    q_init = np.zeros(self.model.nq, dtype=np.float64)
                    # 设置左臂关节
                    for local_idx, joint_id in enumerate(self.left_ids):
                        idx_q = self.model.joints[joint_id].idx_q
                        q_init[idx_q] = current_state[local_idx]
                    # 设置右臂关节
                    for local_idx, joint_id in enumerate(self.right_ids):
                        idx_q = self.model.joints[joint_id].idx_q
                        q_init[idx_q] = current_state[7 + local_idx]
            
            # 对每个动作进行逆解
            converted_actions = []
            for i, action in enumerate(actions):
                # 假设action是16维末端位姿格式：
                # [左位置(3) + 左四元数(4), 右位置(3) + 右四元数(4), 左夹爪, 右夹爪]
                ee_pose_16d = action.astype(np.float64)
                
                try:
                    # 通过逆解转换为关节角
                    joints_16d = ee_pose_16d_to_joints_16d(
                        ee_pose_16d,
                        q_init=q_init,
                        model=self.model,
                        data=self.data,
                        left_ids=self.left_ids,
                        right_ids=self.right_ids,
                        left_ee=self.left_ee,
                        right_ee=self.right_ee,
                        ik_eps=self.ik_eps,
                        ik_max_iter=self.ik_max_iter,
                        ik_dt=self.ik_dt,
                        ik_damp=self.ik_damp,
                        verbose=False
                    )
                    
                    # 更新初始值用于下一个动作
                    if q_init is not None:
                        for local_idx, joint_id in enumerate(self.left_ids):
                            idx_q = self.model.joints[joint_id].idx_q
                            q_init[idx_q] = joints_16d[local_idx]
                        for local_idx, joint_id in enumerate(self.right_ids):
                            idx_q = self.model.joints[joint_id].idx_q
                            q_init[idx_q] = joints_16d[7 + local_idx]
                    
                    converted_actions.append(joints_16d)
                    
                    # 打印完整的16维关节角数据
                    print(f"[服务器] 动作 {i+1}/{len(actions)} 逆解转换成功，16维关节角+夹爪:")
                    print(f"  {joints_16d}")
                    
                except RuntimeError as e:
                    print(f"[服务器] 动作 {i+1} 逆解失败: {e}")
                    # 如果逆解失败，返回零动作或使用原始动作
                    # 这里我们返回零动作作为fallback
                    converted_actions.append(np.zeros(16, dtype=np.float32))
            
            # 转换为numpy数组
            converted_actions = np.array(converted_actions, dtype=np.float32)
            
            print(f"\n[服务器] 逆解转换完成: shape={converted_actions.shape}")
            print(f"{'='*60}\n")
            
            return {
                "actions": converted_actions,
                "server_timing": {
                    "infer_ms": 0.0  # 可以添加实际计时
                }
            }
            
        except Exception as e:
            logger.error(f"推理失败: {e}")
            import traceback
            traceback.print_exc()
            raise


class KinematicsServer:
    """基于正逆运动学的WebSocket服务器"""
    
    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 8000,
        metadata: dict | None = None,
        target_ee_pose_16d: np.ndarray = None,
        h5_root: str | Path | None = None,
    ):
        """
        初始化服务器
        
        Args:
            host: 服务器主机地址
            port: 服务器端口
            metadata: 服务器元数据
            target_ee_pose_16d: 预设的目标末端位姿（16维），如果为None则使用默认值
                格式: [左位置(3) + 左四元数(4), 右位置(3) + 右四元数(4), 左夹爪, 右夹爪]
        """
        self._policy = KinematicsPolicy(target_ee_pose_16d=target_ee_pose_16d)
        self._host = host
        self._port = port
        self._metadata = metadata or {
            "name": "G1 Kinematics Server",
            "version": "1.0.0",
            "description": "G1机器人正逆运动学转换服务器"
        }
        self._h5_iter = H5PoseIterator(h5_root) if h5_root is not None else None
        if self._h5_iter is not None:
            try:
                print(f"H5目标位姿数量: {len(self._h5_iter)}")
            except Exception:
                pass
        logging.getLogger("websockets.server").setLevel(logging.INFO)
        
    def serve_forever(self) -> None:
        """启动服务器（阻塞）"""
        asyncio.run(self.run())
    
    async def run(self):
        """异步运行服务器"""
        async with _server.serve(
            self._handler,
            self._host,
            self._port,
            compression=None,
            max_size=None,
            process_request=_health_check,
        ) as server:
            print(f"🚀 G1运动学服务器启动成功")
            print(f"   地址: ws://{self._host}:{self._port}")
            print(f"   等待客户端连接...")
            await server.serve_forever()
    
    async def _handler(self, websocket: _server.ServerConnection):
        """处理WebSocket连接"""
        logger.info(f"客户端连接: {websocket.remote_address}")
        packer = msgpack_numpy.Packer()
        
        # 发送服务器元数据
        await websocket.send(packer.pack(self._metadata))
        print(f"✅ 客户端已连接: {websocket.remote_address}")
        
        prev_total_time = None
        while True:
            try:
                start_time = time.monotonic()
                
                # 接收观察数据
                obs = msgpack_numpy.unpackb(await websocket.recv())
                if self._h5_iter is not None:
                    try:
                        next_pose = self._h5_iter.next()
                        if next_pose is not None:
                            self._policy.target_ee_pose_16d = next_pose
                        else:
                            print("[服务器] H5 数据已读取完所有数据")
                    except Exception:
                        pass
                
                # 执行推理（逆解转换）
                infer_time = time.monotonic()
                action = self._policy.infer(obs)
                infer_time = time.monotonic() - infer_time
                
                # 添加时间信息
                action["server_timing"] = {
                    "infer_ms": infer_time * 1000,
                }
                if prev_total_time is not None:
                    action["server_timing"]["prev_total_ms"] = prev_total_time * 1000
                
                # 发送转换后的动作
                await websocket.send(packer.pack(action))
                prev_total_time = time.monotonic() - start_time
                
            except websockets.ConnectionClosed:
                logger.info(f"客户端断开连接: {websocket.remote_address}")
                break
            except Exception:
                error_msg = traceback.format_exc()
                logger.error(f"服务器错误:\n{error_msg}")
                await websocket.send(error_msg.encode())
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal server error. Traceback included in previous frame.",
                )
                raise


def _health_check(connection: _server.ServerConnection, request: _server.Request) -> _server.Response | None:
    """健康检查端点"""
    if request.path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    return None


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="G1运动学服务器")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="服务器主机地址")
    parser.add_argument("--port", type=int, default=8000, help="服务器端口")
    parser.add_argument("--target-pose", type=str, default=None, 
                        help="预设目标位姿（16维，逗号分隔），格式: 左位置3,左四元数4,右位置3,右四元数4,左夹爪,右夹爪")
    parser.add_argument("--h5-root", type=str, default=None, help="H5数据根目录，读取*/aligned_joints.h5 的首帧位姿")
    
    args = parser.parse_args()
    
    # 解析预设位姿
    target_ee_pose_16d = None
    if args.target_pose:
        try:
            target_ee_pose_16d = np.array([float(x) for x in args.target_pose.split(',')], dtype=np.float64)
            if len(target_ee_pose_16d) != 16:
                raise ValueError(f"目标位姿维度错误，期望16维，得到{len(target_ee_pose_16d)}维")
            print(f"使用命令行指定的目标位姿: {target_ee_pose_16d}")
        except Exception as e:
            print(f"解析目标位姿失败: {e}")
            print("使用默认目标位姿")
            target_ee_pose_16d = None
    
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # 创建并启动服务器
    server = KinematicsServer(
        host=args.host, 
        port=args.port,
        target_ee_pose_16d=target_ee_pose_16d,
        h5_root=args.h5_root
    )
    
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务器已停止")


if __name__ == "__main__":
    main()
