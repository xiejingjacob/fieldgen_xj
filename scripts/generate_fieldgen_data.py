#!/usr/bin/env python3
"""
完整LeRobot格式RPY末端位姿转换工具
使用LeRobotDataset API确保完整兼容性
"""

import argparse
import sys
import pinocchio as pin
import numpy as np
import h5py
import logging
from tqdm import tqdm
import time
import os
import yaml
from pathlib import Path
from typing import Dict, List, Optional
from scipy.interpolate import interp1d
from PIL import Image
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def visualize_trajectories(curve_list: List[np.ndarray],
                           chunk_curve_list: List[np.ndarray],
                           static_arm_curve_list: List[np.ndarray],
                           task_name: str = "task",
                           save_dir: Optional[str] = None,
                           sample_step: int = 100,
                           visualize_static: bool = False) -> None:
    if save_dir is None:
        save_dir = str(Path(__file__).resolve().parent)
    os.makedirs(save_dir, exist_ok=True)

    def _prepare_pts(arrs: List[np.ndarray], step: int) -> List[np.ndarray]:
        if not arrs:
            return []
        idxs = list(range(0, len(arrs), step)) or [0]
        pts = []
        for i in idxs:
            a = np.asarray(arrs[i])
            if a.ndim == 1 and a.size >= 3:
                a = a.reshape(1, -1)
            if a.ndim == 2 and a.shape[1] >= 3:
                pts.append(a[:, :3])
        return pts

    def _bounds(pts_groups: List[np.ndarray]) -> Optional[tuple]:
        if not pts_groups:
            return None
        all_pts = np.vstack(pts_groups)
        lo = all_pts.min(axis=0)
        hi = all_pts.max(axis=0)
        return lo, hi

    def _set_equal_3d(ax, lo, hi):
        rng = hi - lo
        max_rng = float(np.max(rng)) if np.max(rng) > 0 else 1.0
        mid = (lo + hi) / 2.0
        ax.set_xlim(mid[0] - max_rng / 2, mid[0] + max_rng / 2)
        ax.set_ylim(mid[1] - max_rng / 2, mid[1] + max_rng / 2)
        ax.set_zlim(mid[2] - max_rng / 2, mid[2] + max_rng / 2)

    def _set_equal_2d(ax, lo, hi, xi, yi):
        lx, hx = lo[xi], hi[xi]
        ly, hy = lo[yi], hi[yi]
        rx = hx - lx
        ry = hy - ly
        r = max(rx, ry) if max(rx, ry) > 0 else 1.0
        mx = (lx + hx) / 2.0
        my = (ly + hy) / 2.0
        ax.set_xlim(mx - r / 2, mx + r / 2)
        ax.set_ylim(my - r / 2, my + r / 2)

    def _plot_group_3d(pts: List[np.ndarray], save_name: str, title: str):
        if not pts:
            return
        b = _bounds(pts)
        if b is None:
            return
        lo, hi = b
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection='3d')
        cmap = plt.cm.get_cmap('tab20', max(len(pts), 20))
        for i, p in enumerate(pts):
            ax.plot(p[:, 0], p[:, 1], p[:, 2], color=cmap(i % cmap.N), linewidth=1.2, alpha=0.9)
        _set_equal_3d(ax, lo, hi)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(title)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, save_name), dpi=300)
        plt.close(fig)

    def _plot_group_2d(pts: List[np.ndarray], xi: int, yi: int, save_name: str, title: str):
        if not pts:
            return
        b = _bounds(pts)
        if b is None:
            return
        lo, hi = b
        fig = plt.figure(figsize=(7, 6))
        ax = fig.add_subplot(111)
        cmap = plt.cm.get_cmap('tab20', max(len(pts), 20))
        for i, p in enumerate(pts):
            ax.plot(p[:, xi], p[:, yi], color=cmap(i % cmap.N), linewidth=1.2, alpha=0.9)
        _set_equal_2d(ax, lo, hi, xi, yi)
        labels = ['X', 'Y', 'Z']
        ax.set_xlabel(labels[xi])
        ax.set_ylabel(labels[yi])
        ax.set_title(title)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, save_name), dpi=300)
        plt.close(fig)

    def _plot_chunk_static(chunk_pts: List[np.ndarray], static_pts: List[np.ndarray], save_suffix: str, mode: str, xi: int = 0, yi: int = 1):
        if not visualize_static:
            static_pts = []
        groups = []
        if chunk_pts:
            groups.append(np.vstack(chunk_pts))
        if static_pts:
            groups.append(np.vstack(static_pts))
        if not groups:
            return
        lo, hi = _bounds(groups)
        if mode == '3d':
            fig = plt.figure(figsize=(8, 6))
            ax = fig.add_subplot(111, projection='3d')
            cmap_chunk = plt.cm.get_cmap('tab20', max(len(chunk_pts), 20))
            cmap_static = plt.cm.get_cmap('Set3', max(len(static_pts), 12))
            for i, p in enumerate(chunk_pts):
                ax.plot(p[:, 0], p[:, 1], p[:, 2], color=cmap_chunk(i % cmap_chunk.N), linewidth=1.2, alpha=0.9)
            for i, p in enumerate(static_pts):
                ax.plot(p[:, 0], p[:, 1], p[:, 2], color=cmap_static(i % cmap_static.N), linewidth=1.2, alpha=0.9)
            _set_equal_3d(ax, lo, hi)
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
        else:
            fig = plt.figure(figsize=(7, 6))
            ax = fig.add_subplot(111)
            cmap_chunk = plt.cm.get_cmap('tab20', max(len(chunk_pts), 20))
            cmap_static = plt.cm.get_cmap('Set3', max(len(static_pts), 12))
            for i, p in enumerate(chunk_pts):
                ax.plot(p[:, xi], p[:, yi], color=cmap_chunk(i % cmap_chunk.N), linewidth=1.2, alpha=0.9)
            for i, p in enumerate(static_pts):
                ax.plot(p[:, xi], p[:, yi], color=cmap_static(i % cmap_static.N), linewidth=1.2, alpha=0.9)
            _set_equal_2d(ax, lo, hi, xi, yi)
            labels = ['X', 'Y', 'Z']
            ax.set_xlabel(labels[xi])
            ax.set_ylabel(labels[yi])
        from matplotlib.lines import Line2D
        legend_elems = [Line2D([0], [0], color='tab:blue', lw=2, label='chunk_curves')]
        if visualize_static and static_pts:
            legend_elems.append(Line2D([0], [0], color='tab:orange', lw=2, label='static_arm'))
        ax.legend(handles=legend_elems)
        ax.set_title(f"{task_name} chunk & static")
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{task_name}_chunk_static_{save_suffix}.png"), dpi=300)
        plt.close(fig)

    pts_curve = _prepare_pts(curve_list, sample_step)
    _plot_group_3d(pts_curve, f"{task_name}_curve_list_3d.png", f"{task_name} curve_list 3D")
    _plot_group_2d(pts_curve, 0, 1, f"{task_name}_curve_list_xy.png", f"{task_name} curve_list XY")
    _plot_group_2d(pts_curve, 2, 0, f"{task_name}_curve_list_zx.png", f"{task_name} curve_list ZX")
    _plot_group_2d(pts_curve, 1, 2, f"{task_name}_curve_list_yz.png", f"{task_name} curve_list YZ")

    pts_chunk = _prepare_pts(chunk_curve_list, sample_step)
    pts_static = _prepare_pts(static_arm_curve_list, sample_step)
    _plot_chunk_static(pts_chunk, pts_static, '3d', '3d')
    _plot_chunk_static(pts_chunk, pts_static, 'xy', '2d', 0, 1)
    _plot_chunk_static(pts_chunk, pts_static, 'zx', '2d', 2, 0)
    _plot_chunk_static(pts_chunk, pts_static, 'yz', '2d', 1, 2)
sys.path.append(str(Path(__file__).resolve().parent))
from generate_points import (
    generate_zorder_points,
    generate_hilbert_points,
    synthesize_rpy_sequence,
    parse_vec3
)

sys.path.append(str(Path(__file__).resolve().parents[1]))
from generate import generate_curve

from utils.rpy_util import generate_rpy_trajectory

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 常量
FULL_POSE_DIM = 7  # xyz(3) + rpy(3) + gripper(1)
DUAL_ARM_DIM = 14  # 双臂
GRIPPER_SCALE = 120.0  # 根据GDK文档：夹爪范围 0-120mm (0=张开, 120=闭合)
DEFAULT_GRIPPER = 34.0  # 默认中间位置

class RPYForwardKinematics:
    """RPY格式的正向运动学计算器"""
    
    def __init__(self, urdf_path: str, config: Dict):
        print(f"🤖 加载URDF: {urdf_path}")
        self.model = pin.buildModelFromUrdf(urdf_path)
        self.data = self.model.createData()
        self.config = config
        
        # 缓存关节ID
        self.left_joint_ids = [
            self.model.getJointId(name) 
            for name in config['left_joint_names']
        ]
        
        if 'right_joint_names' in config:
            self.right_joint_ids = [
                self.model.getJointId(name)
                for name in config['right_joint_names']
            ]
        else:
            self.right_joint_ids = []
        
        # 缓存Frame ID
        self.left_ee_id = self.model.getFrameId(config['left_ee'])
        if 'right_ee' in config:
            self.right_ee_id = self.model.getFrameId(config['right_ee'])
        
        print(f"✅ 模型加载成功: {len(self.left_joint_ids)}+{len(self.right_joint_ids)}自由度")
    
    def compute_ee_pose(self, joint_angles: np.ndarray) -> np.ndarray:
        """计算末端位姿（RPY格式）"""
        # 初始化
        q = pin.neutral(self.model)
        
        # 设置左臂关节
        for i, joint_id in enumerate(self.left_joint_ids):
            if i < len(joint_angles):
                q[self.model.joints[joint_id].idx_q] = joint_angles[i]
        
        # 设置右臂关节
        left_joints = len(self.left_joint_ids)
        for i, joint_id in enumerate(self.right_joint_ids):
            joint_idx = left_joints + i
            if joint_idx < len(joint_angles):
                q[self.model.joints[joint_id].idx_q] = joint_angles[joint_idx]
        
        # 执行FK
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        
        # 计算左臂位姿
        left_pose = self._compute_arm_pose(self.left_ee_id, joint_angles, 'left')
        
        # 计算右臂位姿
        if len(self.right_joint_ids) > 0:
            right_pose = self._compute_arm_pose(self.right_ee_id, joint_angles, 'right')
            return np.concatenate([left_pose, right_pose])
        else:
            return left_pose
    
    def _compute_arm_pose(self, frame_id: int, joint_angles: np.ndarray, arm: str) -> np.ndarray:
        """计算单臂位姿"""
        ee_placement = self.data.oMf[frame_id]
        position = ee_placement.translation
        rotation = ee_placement.rotation
        
        # 转换为RPY
        rpy = pin.rpy.matrixToRpy(rotation)
        
        # 获取夹爪
        gripper_key = f'{arm}_gripper_idx'
        if gripper_key in self.config and self.config[gripper_key] is not None:
            gripper_idx = self.config[gripper_key]
            if 0 <= gripper_idx < len(joint_angles):
                gripper = np.clip(joint_angles[gripper_idx], 0.0, 120.0)
            else:
                gripper = DEFAULT_GRIPPER
        else:
            gripper = DEFAULT_GRIPPER
        
        return np.array([
            position[0], position[1], position[2],
            rpy[0], rpy[1], rpy[2],
            gripper
        ], dtype=np.float32)

def load_config() -> Dict:
    """加载默认配置"""
    return {
        "type": "agibot_g1_dual_arm",
        "data_dim": 16,
        "output_dim": 14,
        "left_joints": 7,
        "left_joint_names": [
            "idx21_arm_l_joint1", "idx22_arm_l_joint2", "idx23_arm_l_joint3",
            "idx24_arm_l_joint4", "idx25_arm_l_joint5", "idx26_arm_l_joint6",
            "idx27_arm_l_joint7"
        ],
        "left_ee": "gripper_l_center_link",
        "left_gripper_idx": 14,
        "right_joints": 7,
        "right_joint_names": [
            "idx61_arm_r_joint1", "idx62_arm_r_joint2", "idx63_arm_r_joint3",
            "idx64_arm_r_joint4", "idx65_arm_r_joint5", "idx66_arm_r_joint6",
            "idx67_arm_r_joint7"
        ],
        "right_ee": "gripper_r_center_link",
        "right_gripper_idx": 15
    }

def load_episode_data(episode_dir: Path) -> Optional[Dict]:
    """加载episode原始数据"""
    try:
        h5_path = episode_dir / "record" / "raw_joints.h5"
        
        if not h5_path.exists():
            logger.warning(f"H5文件不存在: {h5_path}")
            return None
        
        with h5py.File(h5_path, 'r') as f:
            # 检查数据结构
            if 'state' not in f or 'action' not in f:
                logger.error(f"H5文件缺少state或action数据")
                return None
            
            # 加载关节数据
            state_positions = f['state']['joint']['position'][:]
            state_timestamps = f['state']['joint']['timestamp'][:]
            action_positions = f['action']['joint']['position'][:]
            action_timestamps = f['action']['joint']['timestamp'][:]
            
            # 加载夹爪数据（使用正确的路径）
            left_gripper_pos = f['state']['left_effector']['position'][:]
            left_gripper_ts = f['state']['left_effector']['timestamp'][:]
            right_gripper_pos = f['state']['right_effector']['position'][:]
            right_gripper_ts = f['state']['right_effector']['timestamp'][:]
            
            left_gripper_action = f['action']['left_effector']['position'][:]
            left_gripper_action_ts = f['action']['left_effector']['timestamp'][:]
            right_gripper_action = f['action']['right_effector']['position'][:]
            right_gripper_action_ts = f['action']['right_effector']['timestamp'][:]
        
        # 查找图像（使用正确的路径结构）并按时间戳排序
        camera_dir = episode_dir / "camera"
        
        head_images = []
        if (camera_dir / "head" / "color").exists():
            head_images = list((camera_dir / "head" / "color").glob("*.jpg"))
            head_images.sort(key=lambda x: int(x.stem))
        
        left_images = []
        if (camera_dir / "hand_left" / "color").exists():
            left_images = list((camera_dir / "hand_left" / "color").glob("*.jpg"))
            left_images.sort(key=lambda x: int(x.stem))
        
        right_images = []
        if (camera_dir / "hand_right" / "color").exists():
            right_images = list((camera_dir / "hand_right" / "color").glob("*.jpg"))
            right_images.sort(key=lambda x: int(x.stem))
        
        print(f"  状态数据: {len(state_timestamps)} 帧")
        print(f"  动作数据: {len(action_timestamps)} 帧")
        print(f"  主相机图像: {len(head_images)} 张")
        print(f"  左手图像: {len(left_images)} 张")
        print(f"  右手图像: {len(right_images)} 张")
        
        return {
            'state_positions': state_positions,
            'state_timestamps': state_timestamps,
            'action_positions': action_positions,
            'action_timestamps': action_timestamps,
            'left_gripper_pos': left_gripper_pos,
            'left_gripper_ts': left_gripper_ts,
            'right_gripper_pos': right_gripper_pos,
            'right_gripper_ts': right_gripper_ts,
            'left_gripper_action': left_gripper_action,
            'left_gripper_action_ts': left_gripper_action_ts,
            'right_gripper_action': right_gripper_action,
            'right_gripper_action_ts': right_gripper_action_ts,
            'head_images': head_images,
            'left_images': left_images,
            'right_images': right_images
        }
    
    except Exception as e:
        logger.error(f"加载episode数据失败: {e}")
        return None

def synchronize_data(episode_data: Dict, target_fps: int) -> Optional[List[Dict]]:
    """同步并插值数据到目标频率"""
    try:
        # 计算时间范围
        t_min = min(
            episode_data['state_timestamps'][0],
            episode_data['action_timestamps'][0]
        )
        t_max = max(
            episode_data['state_timestamps'][-1],
            episode_data['action_timestamps'][-1]
        )
        
        # 生成目标时间戳（时间戳单位是纳秒，需要转换为秒）
        duration = (t_max - t_min) / 1e9  # 纳秒转秒
        n_frames = int(duration * target_fps)
        
        if n_frames < 2:
            logger.error("数据时长太短，无法重采样")
            return None
        
        target_timestamps = np.linspace(t_min, t_max, n_frames)
        print(f"  时长: {duration:.2f}秒, 降采样到: {n_frames}帧 @ {target_fps}fps")
        
        # 插值state关节
        state_interp = interp1d(
            episode_data['state_timestamps'],
            episode_data['state_positions'],
            axis=0,
            kind='linear',
            fill_value='extrapolate'
        )
        
        # 插值action关节
        action_interp = interp1d(
            episode_data['action_timestamps'],
            episode_data['action_positions'],
            axis=0,
            kind='linear',
            fill_value='extrapolate'
        )
        
        # 插值夹爪（确保数据是1维的）
        left_gripper_interp = interp1d(
            episode_data['left_gripper_ts'],
            episode_data['left_gripper_pos'].flatten(),  # 展平为1维
            kind='linear',
            fill_value='extrapolate'
        )
        right_gripper_interp = interp1d(
            episode_data['right_gripper_ts'],
            episode_data['right_gripper_pos'].flatten(),  # 展平为1维
            kind='linear',
            fill_value='extrapolate'
        )
        left_gripper_action_interp = interp1d(
            episode_data['left_gripper_action_ts'],
            episode_data['left_gripper_action'].flatten(),  # 展平为1维
            kind='linear',
            fill_value='extrapolate'
        )
        right_gripper_action_interp = interp1d(
            episode_data['right_gripper_action_ts'],
            episode_data['right_gripper_action'].flatten(),  # 展平为1维
            kind='linear',
            fill_value='extrapolate'
        )
        
        # 插值图像索引
        head_indices = np.linspace(0, len(episode_data['head_images']) - 1, n_frames).astype(int)
        left_indices = np.linspace(0, len(episode_data['left_images']) - 1, n_frames).astype(int)
        right_indices = np.linspace(0, len(episode_data['right_images']) - 1, n_frames).astype(int)
        
        # 构建同步数据
        synchronized = []
        for i, t in enumerate(target_timestamps):
            # 关节+夹爪
            state_joints = state_interp(t)
            action_joints = action_interp(t)
            
            state_full = np.concatenate([
                state_joints,
                [left_gripper_interp(t), right_gripper_interp(t)]
            ])
            
            action_full = np.concatenate([
                action_joints,
                [left_gripper_action_interp(t), right_gripper_action_interp(t)]
            ])
            
            synchronized.append({
                'timestamp': float(t),
                'state': state_full.astype(np.float32),
                'action': action_full.astype(np.float32),
                'head_image_path': episode_data['head_images'][head_indices[i]] if head_indices[i] < len(episode_data['head_images']) else None,
                'left_image_path': episode_data['left_images'][left_indices[i]] if left_indices[i] < len(episode_data['left_images']) else None,
                'right_image_path': episode_data['right_images'][right_indices[i]] if right_indices[i] < len(episode_data['right_images']) else None,
            })
        
        print(f"  同步完成: {len(synchronized)} 帧 @ {target_fps} FPS")
        return synchronized
    
    except Exception as e:
        logger.error(f"数据同步失败: {e}")
        return None

def init_cli_and_fk():
    parser = argparse.ArgumentParser(description='完整LeRobot格式RPY末端位姿转换')
    parser.add_argument('--config', type=str, default=str(Path('config/generate_fieldgen_data.yaml')))
    base = parser.parse_args()
    cfg_path = Path(base.config)
    with open(cfg_path, 'r') as f:
        cfg = yaml.safe_load(f) or {}

    points_cfg = cfg.get('generate_points', {})
    trajectories_cfg = cfg.get('generate_trajectory', {})
    tasks_cfg = cfg.get('tasks', {})

    # Validate configuration sections
    if not isinstance(points_cfg, dict) or len(points_cfg) == 0:
        raise ValueError('Config error: generate_points section is missing or empty')
    if not isinstance(trajectories_cfg, dict) or len(trajectories_cfg) == 0:
        raise ValueError('Config error: generate_trajectory section is missing or empty')
    if not isinstance(tasks_cfg, dict):
        raise ValueError('Config error: tasks section is missing or invalid')
    if len(tasks_cfg) == 0:
        raise ValueError('Config error: no tasks configured in config.yaml')

    config = load_config()
    
    urdf_path = points_cfg.get('urdf_path')
    if urdf_path is None or not os.path.isfile(urdf_path):
        raise FileNotFoundError(f"URDF file not found: {urdf_path}")
    fk_calculator = RPYForwardKinematics(urdf_path, config)

    def _print_loaded_config(points_cfg, trajectories_cfg, tasks_cfg):
        print("====== Loaded FieldGen Configuration ======")
        # Points generation
        print(f"[Points] urdf_path: {points_cfg.get('urdf_path')}")
        print(f"[Points] fps: {points_cfg.get('fps', 10)}")
        print(f"[Points] hand: {points_cfg.get('hand', 'right')}")
        print(f"[Points] n: {points_cfg.get('n')}")
        print(f"[Points] thetas: {points_cfg.get('thetas')}")
        print(f"[Points] periods: {points_cfg.get('periods')}")
        print(f"[Points] dt: {points_cfg.get('dt')}")
        print(f"[Points] curve_type: {points_cfg.get('generate_points_curve_type')}")
        # Trajectory generation
        print(f"[Trajectory] curve_type: {trajectories_cfg.get('trajectory_curve_type')}")
        print(f"[Trajectory] chunk_size: {trajectories_cfg.get('chunk_size')}")
        print(f"[Trajectory] beta: {trajectories_cfg.get('beta')}")
        print(f"[Trajectory] endpoint_random_radius: {trajectories_cfg.get('endpoint_random_radius')}")
        print(f"[Trajectory] multiplier: {trajectories_cfg.get('multiplier')}")
        print(f"[Trajectory] reward_target_min: {trajectories_cfg.get('reward_target_min')}")
        print(f"[Trajectory] reward_target_max: {trajectories_cfg.get('reward_target_max')}")
        print(f"[Trajectory] reward: {trajectories_cfg.get('reward')}")
        print(f"[Trajectory] output_path: {trajectories_cfg.get('output_path')}")

        # Tasks brief
        if isinstance(tasks_cfg, dict):
            print(f"[Tasks] count: {len(tasks_cfg)}")
            shown = 0
            for name, t in tasks_cfg.items():
                print(f"  - {name}: path={t.get('path')} max_trajectories={t.get('max_trajectories')}")
                shown += 1
                if shown >= 10:
                    break
            if len(tasks_cfg) > shown:
                print(f"  ... {len(tasks_cfg) - shown} more tasks")
        print("===========================================")

    _print_loaded_config(points_cfg, trajectories_cfg, tasks_cfg)

    return points_cfg, trajectories_cfg, tasks_cfg, fk_calculator

def find_episodes(tasks_cfg) -> List[tuple]:
    episodes_info = []
    if not isinstance(tasks_cfg, dict):
        return episodes_info
    for name, t in tasks_cfg.items():
        tpath = t.get('path')
        if not tpath:
            logger.warning(f"任务 {name} 缺少 path，跳过")
            episodes_info.append(('None', [], None))
            continue
        p = Path(tpath)
        if not p.exists():
            raise FileNotFoundError(f"任务 {name} 配置的 path 不存在: {tpath}")
        # 强制要求至少两个含 raw_joints.h5 的目录
        episodes = [d for d in p.iterdir() if d.is_dir() and (d / "record" / "raw_joints.h5").exists()]

        if len(episodes) < 2:
            raise ValueError(f"任务 {name} 在 {tpath} 下找到的episodes数量为 {len(episodes)}，少于2，请检查目录结构与数据文件")
        print(f"📂 任务 {name} 找到 {len(episodes)} 个episodes")
        max_traj = t.get('max_trajectories', None)
        try:
            max_traj = int(max_traj) if max_traj is not None else None
        except Exception:
            max_traj = None
        episodes_info.append((name, episodes, max_traj))
    return episodes_info

def compute_episode_frames(episodes: List[Path], points_cfg, fk_calculator):
    fps = points_cfg.get('fps')
    
    start_frames = []
    end_frames = []
    for ep_idx, episode_dir in enumerate(episodes):
        print(f"\n🔄 处理Episode {ep_idx + 1}/{len(episodes)}: {episode_dir.name}")
        episode_data = load_episode_data(episode_dir)
        if episode_data is None:
            logger.warning(f"跳过Episode {ep_idx}")
            continue
        synchronized = synchronize_data(episode_data, fps)
        if synchronized is None:
            logger.warning(f"跳过Episode {ep_idx}")
            continue
        print(f"  转换到RPY末端位姿 ({len(synchronized)}帧)...")
        states_joint = np.array([frame['state'] for frame in synchronized])
        start_frames.append(np.array(fk_calculator.compute_ee_pose(states_joint[0])))
        end_frames.append(np.array(fk_calculator.compute_ee_pose(states_joint[-1])))
        print(f"  FK计算完成!")
        print(f"  Episode {ep_idx + 1}  起点pos: {start_frames[-1].tolist()}")
        print(f"  Episode {ep_idx + 1}  终点pos: {end_frames[-1].tolist()}")
    return start_frames, end_frames

def compute_workspace_metrics(start_frames, end_frames, points_cfg):
    hand = points_cfg.get('hand')

    print(f"  workspace 结果如下：")

    p0 = np.array([])
    p1 = np.array([])
    init_rpy = np.array([])
    static_arm = np.array([])
    end_mean = np.array([])
    end_rpy = np.array([])
    if len(start_frames) > 0:
        if hand == 'right':
            xyz = np.stack([f[7:10] for f in start_frames], axis=0)
            rpy = np.stack([f[10:13] for f in start_frames], axis=0)
            static_arm_stack = np.stack([f[0:6] for f in start_frames], axis=0)
        else:
            xyz = np.stack([f[0:3] for f in start_frames], axis=0)
            rpy = np.stack([f[3:6] for f in start_frames], axis=0)
            static_arm_stack = np.stack([f[7:13] for f in start_frames], axis=0)
        p0 = xyz.min(axis=0)
        p1 = xyz.max(axis=0)
        # init_rpy = rpy.mean(axis=0)
        init_rpy = rpy[0]
        static_arm = static_arm_stack.mean(axis=0)
        p0_str = ",".join(f"{x:.2f}" for x in p0)
        p1_str = ",".join(f"{x:.2f}" for x in p1)
        print(f"workspace p0: {p0_str}")
        print(f"workspace p1: {p1_str}")
        init_rpy_str = ",".join(f"{x:.2f}" for x in init_rpy)
        print(f"init rpy: {init_rpy_str}")
    if len(end_frames) > 0:
        if hand == 'right':
            end_xyz = np.stack([f[7:10] for f in end_frames], axis=0)
            end_rpy_stack = np.stack([f[10:13] for f in end_frames], axis=0)
        else:
            end_xyz = np.stack([f[0:3] for f in end_frames], axis=0)
            end_rpy_stack = np.stack([f[3:6] for f in end_frames], axis=0)
        end_mean = end_xyz.mean(axis=0)
        # end_rpy = end_rpy_stack.mean(axis=0)
        end_rpy = end_rpy_stack[0]
        end_mean_str = ",".join(f"{x:.2f}" for x in end_mean)
        print(f"end_frames mean: {end_mean_str}")
        end_rpy_str = ",".join(f"{x:.2f}" for x in end_rpy)
        print(f"end rpy mean: {end_rpy_str}")
    return p0, p1, init_rpy, end_mean, end_rpy, static_arm


def generate_workspace_points(p0: np.ndarray, p1: np.ndarray, init_rpy: np.ndarray, points_cfg: dict) -> np.ndarray:
    generate_points_curve_type = points_cfg.get('generate_points_curve_type')
    thetas_cfg = points_cfg.get('thetas')
    periods_cfg = points_cfg.get('periods')
    n = int(points_cfg.get('n'))
    dt = float(points_cfg.get('dt'))

    def _ensure_vec3(value, name):
        if isinstance(value, str):
            return parse_vec3(value, name)
        arr = np.asarray(value, dtype=float)
        if arr.shape != (3,):
            raise ValueError(f"{name} must be 3 elements")
        return arr

    thetas = _ensure_vec3(thetas_cfg, 'thetas')
    periods = _ensure_vec3(periods_cfg, 'periods')

    print("\n===== Points Generation Parameters =====")
    print(f"Curve type       : {generate_points_curve_type}")
    print(f"Thetas (rad)     : {thetas.tolist()}")
    print(f"Periods (sec)    : {periods.tolist()}")
    print(f"N (points)       : {n}")
    print(f"dt (sec)         : {dt}")
    print("=======================================\n")

    lo = np.minimum(p0, p1)
    hi = np.maximum(p0, p1)
    p0, p1 = lo, hi
    if generate_points_curve_type == 'zorder':
        xyz = generate_zorder_points(p0, p1, n)
    else:
        xyz = generate_hilbert_points(p0, p1, n)
    rpy = synthesize_rpy_sequence(init_rpy, thetas, periods, xyz.shape[0], dt)
    pos = np.concatenate([xyz, rpy], axis=1)

    print(f"生成点位数量: {pos.shape[0]}")

    return pos

def generate_episode(output_path, episode_cnt, combined_data, reward_value=None):
    episode_path = os.path.join(output_path, f"episode{episode_cnt}")
    os.makedirs(episode_path, exist_ok=True)

    h5_path = os.path.join(episode_path, 'aligned_joints.h5')
    with h5py.File(h5_path, 'w') as h5_file:
        g_action = h5_file.create_group('action')
        g_state = h5_file.create_group('state')
        g_action_eef = g_action.create_group('end')
        g_state_eef = g_state.create_group('end')
        g_action_left_effector = g_action.create_group('left_effector')
        g_action_right_effector = g_action.create_group('right_effector')
        g_state_left_effector = g_state.create_group('left_effector')
        g_state_right_effector = g_state.create_group('right_effector')

        if reward_value is not None:
            g_reward = h5_file.create_group('reward')
            g_reward.create_dataset('value', data=reward_value)

        g_action_eef.create_dataset('position', data=combined_data[:, 0:12])
        g_state_eef.create_dataset('position', data=combined_data[:, 0:12])
        g_action_left_effector.create_dataset('position', data=combined_data[:, 12:13])
        g_action_right_effector.create_dataset('position', data=combined_data[:, 13:14])
        g_state_left_effector.create_dataset('position', data=combined_data[:, 12:13])
        g_state_right_effector.create_dataset('position', data=combined_data[:, 13:14])

        g_action_eef.create_dataset('timestamp', data=np.arange(len(combined_data)))
        g_state_eef.create_dataset('timestamp', data=np.arange(len(combined_data)))
        g_action_left_effector.create_dataset('timestamp', data=np.arange(len(combined_data)))
        g_action_right_effector.create_dataset('timestamp', data=np.arange(len(combined_data)))
        g_state_left_effector.create_dataset('timestamp', data=np.arange(len(combined_data)))
        g_state_right_effector.create_dataset('timestamp', data=np.arange(len(combined_data)))


        # g_image = h5_file.create_group('image')
        # img_path = './'
        # left_path = os.path.join(img_path, 'img', 'left.jpg')
        # right_path = os.path.join(img_path, 'img', 'right.jpg')
        # head_path = os.path.join(img_path, 'img', 'head.jpg')
        # for name, path in [('left', left_path), ('right', right_path), ('head', head_path)]:
        #     if os.path.exists(path):
        #         with open(path, 'rb') as f:
        #             jpeg_bytes = f.read()
        #         g_image.create_dataset(name, data=np.frombuffer(jpeg_bytes, dtype=np.uint8))
        #     else:
        #         logger.warning(f"图像不存在: {path}")

def generate_trajectory_points(points, end_mean, end_rpy, trajectories_cfg, stats, task_name, max_trajectories, static_arm, points_cfg):

    per_task_stats = {}

    trajectory_curve_type = trajectories_cfg.get('trajectory_curve_type')
    chunk_size = trajectories_cfg.get('chunk_size')
    output_path = trajectories_cfg.get('output_path')
    beta = trajectories_cfg.get('beta')
    endpoint_random_radius = trajectories_cfg.get('endpoint_random_radius')
    multiplier = trajectories_cfg.get('multiplier')
    reward_target_min = trajectories_cfg.get('reward_target_min')
    reward_target_max = trajectories_cfg.get('reward_target_max')
    reward = bool(trajectories_cfg.get('reward'))  
    visualize_flag = bool(trajectories_cfg.get('visualize', False))

    print("\n===== Trajectory Generation Parameters =====")
    print(f"Curve type              : {trajectory_curve_type}")
    print(f"Chunk size              : {chunk_size}")
    print(f"Output path             : {output_path}")
    print(f"Beta (density)          : {beta}")
    print(f"Endpoint random radius  : {endpoint_random_radius}")
    print(f"Multiplier              : {multiplier}")
    print(f"Reward target min       : {reward_target_min}")
    print(f"Reward target max       : {reward_target_max}")
    print(f"Reward mode             : {'ENABLED' if reward else 'disabled'}")
    print(f"Task max trajectories   : {max_trajectories}")
    print("===========================================\n")

    max_radius_ratio = max(0.0, min(1.0, 1.0 - reward_target_min))

    # Update stats with configuration
    stats['curve_type_used'] = trajectory_curve_type
    stats['chunk_size_used'] = chunk_size

    episode_cnt = 0
    len_min = 10000
    episode_id = 0

    curve_list = [] if visualize_flag else None
    chunk_curve_list = [] if visualize_flag else None
    static_arm_curve_list = [] if visualize_flag else None

    stats['total_eef_positions'] += len(points)
    # initialize per-task stats
    per_task_stats[task_name] = {
        'total_eef_positions': len(points),
        'items_to_process': 0,
        'successful_episodes': 0,
        'skipped_episodes': 0,
        'missing_image_paths': 0,
        'total_images_processed': 0,
        'curve_lengths': [],
        'episodes_with_truncated_curves': 0,
        'episodes_with_extended_curves': 0,
        }

    if not reward:
        if max_trajectories is not None and max_trajectories > 0:
            items_to_process = min(max_trajectories, len(points))
            print(f"  Limiting trajectories to: {items_to_process} (task quota)")
        else:
            items_to_process = len(points)
            print(f"  Processing all trajectories: {items_to_process}")

        per_task_stats[task_name]['items_to_process'] = items_to_process
        sampled_indices = np.random.permutation(len(points))[:items_to_process]
        pbar = tqdm(total=items_to_process, desc=f"Processing {task_name}")

        for idx in sampled_indices:
            point = points[idx]
            xyz_start = point[0:3]
            rpy_start = point[3:6]
            xyz_end = end_mean[0:3]
            rpy_end = end_rpy[0:3]

            curve = generate_curve(trajectory_curve_type, xyz_start, xyz_end, rpy_end, beta)
            curve_length = len(curve)
            if curve_length == 0:
                curve = np.vstack([curve, xyz_end[np.newaxis, :]])
                curve_length = 1
            per_task_stats[task_name]['curve_lengths'].append(curve_length)
            if curve_length < len_min:
                len_min = curve_length
            gripper = np.tile([1.0], (curve_length, 1))

            if visualize_flag:
                curve_list.append(curve)

            if curve_length < chunk_size:
                per_task_stats[task_name]['episodes_with_extended_curves'] += 1
                gripper[-1] = [0.0]
                while len(curve) < chunk_size:
                    curve = np.vstack([curve, curve[-1]])
                    gripper = np.vstack([gripper, gripper[-1]])
                curve_length = len(curve)
            elif curve_length > chunk_size:
                curve = curve[:chunk_size]
                gripper = gripper[:chunk_size]
                curve_length = chunk_size
                per_task_stats[task_name]['episodes_with_truncated_curves'] += 1

            rpy_state = generate_rpy_trajectory(rpy_start, rpy_end, curve_length)

            static_arm_expanded = np.tile(static_arm.reshape(1, -1), (curve_length, 1))
            static_gripper = np.tile([1.0], (curve_length, 1))

            hand = points_cfg.get('hand')

            if hand == 'right':
              combined_data = np.hstack((static_arm_expanded, curve, rpy_state, static_gripper, gripper))
            else:
              combined_data = np.hstack((curve, rpy_state, static_arm_expanded, gripper, static_gripper))

            generate_episode(output_path, episode_cnt, combined_data, reward_value=None)
            episode_cnt += 1
            per_task_stats[task_name]['successful_episodes'] += 1
            stats['total_successful_episodes'] += 1

            if visualize_flag:
                chunk_curve_list.append(curve)
                static_arm_curve_list.append(static_arm_expanded[0:3])

            pbar.update(1)
        pbar.close()

        if visualize_flag:
            visualize_trajectories(curve_list, chunk_curve_list, static_arm_curve_list, task_name=task_name, save_dir=str(Path(__file__).resolve().parent), sample_step=100)

    else:
        if max_trajectories is not None and max_trajectories > 0:
            base_items = min(max_trajectories, len(points))
            print(f"  Limiting base trajectories: {base_items} (task quota)")
        else:
            base_items = len(points)
            print(f"  Processing all base trajectories: {base_items}")
        items_to_process = base_items * multiplier
        per_task_stats[task_name]['items_to_process'] = items_to_process
        print(f"  Applying multiplier={multiplier} -> planning to generate {items_to_process} episodes")
        base_indices = np.random.permutation(len(points))[:base_items]
        pbar = tqdm(total=items_to_process, desc=f"Processing {task_name} [reward]")
        for idx in base_indices:
            point = points[idx]
            xyz_start = point[0:3]
            original_endpoint_pos = end_mean[0:3]
            rpy_start = point[3:6]
            rpy_end = end_rpy[0:3]

            R_radius = endpoint_random_radius

            if multiplier > 1:
                radii = np.linspace(0.0, max_radius_ratio * R_radius, multiplier)
            else:
                radii = np.array([0.0])
            for radius in radii:
                rand_dir = np.random.normal(size=3)
                base_dir = rand_dir / (np.linalg.norm(rand_dir) + 1e-9)
                random_endpoint_pos = original_endpoint_pos - base_dir * radius
                dist_random = np.linalg.norm(original_endpoint_pos - random_endpoint_pos)
                if dist_random < 1e-9 or R_radius < 1e-7:
                    reward_value = 1.0
                else:
                    reward_value = 1.0 - (dist_random / (R_radius + 1e-12))
                reward_value = min(max(reward_value, reward_target_min), reward_target_max)
                xyz_end = random_endpoint_pos
                curve = generate_curve(trajectory_curve_type, xyz_start, xyz_end, rpy_end, beta)
                curve_length = len(curve)
                if curve_length == 0:
                    curve = np.vstack([curve, xyz_end[np.newaxis, :]])
                    curve_length = 1
                per_task_stats[task_name]['curve_lengths'].append(curve_length)
                if curve_length < len_min:
                    len_min = curve_length
                gripper = np.tile([1.0], (curve_length, 1))
                if curve_length < chunk_size:
                    per_task_stats[task_name]['episodes_with_extended_curves'] += 1
                    gripper[-1] = [0.0]
                    while len(curve) < chunk_size:
                        curve = np.vstack([curve, curve[-1]])
                        gripper = np.vstack([gripper, gripper[-1]])
                    curve_length = len(curve)
                elif curve_length > chunk_size:
                    curve = curve[:chunk_size]
                    gripper = gripper[:chunk_size]
                    curve_length = chunk_size
                    per_task_stats[task_name]['episodes_with_truncated_curves'] += 1
                rpy_state = generate_rpy_trajectory(rpy_start, rpy_end, curve_length)

                static_arm_expanded = np.tile(static_arm.reshape(1, -1), (curve_length, 1))
                static_gripper = np.tile([1.0], (curve_length, 1))

                hand = points_cfg.get('hand')

                if hand == 'right':
                    combined_data = np.hstack((static_arm_expanded, curve, rpy_state, static_gripper, gripper))
                else:
                    combined_data = np.hstack((curve, rpy_state, static_arm_expanded, gripper, static_gripper))

                per_task_stats[task_name].setdefault('reward_means', []).append(reward_value)
                per_task_stats[task_name].setdefault('reward_mins', []).append(reward_value)
                per_task_stats[task_name].setdefault('reward_maxs', []).append(reward_value)
                stats.setdefault('reward_all', []).append(reward_value)

                generate_episode(output_path, episode_cnt, combined_data, reward_value=reward_value)
                episode_cnt += 1
                per_task_stats[task_name]['successful_episodes'] += 1
                stats['total_successful_episodes'] += 1
                pbar.update(1)
        pbar.close()

   # Print simplified global statistics and per-task summaries
    print("\n" + "="*60)
    print("           Processing Complete - Summary")
    print("="*60)
    print(f"Curve type used: {stats['curve_type_used']}")
    print(f"Chunk size: {stats['chunk_size_used']}")
    if reward:
        print(f"Reward mode: multiplier={multiplier} radius={endpoint_random_radius} range=[{reward_target_min},{reward_target_max}]")
    print()

    print("Global statistics:")
    print(f"  Total EEF positions: {stats['total_eef_positions']}")
    if 'max_trajectories' in locals() and max_trajectories is not None and max_trajectories > 0:
        print(f"  Global trajectory cap (config): {max_trajectories}")
    print(f"  Total successful episodes: {stats['total_successful_episodes']}")
    print(f"  Total images processed: {stats['total_images_processed']}")
    print(f"  Missing / inaccessible image paths: {stats['total_missing_image_paths']}")
    print()

    print("Per-task summary:")
    for tname, tstats in per_task_stats.items():
        print(f"  Task: {tname}")
        print(f"    EEF point count: {tstats['total_eef_positions']}")
        print(f"    Planned episodes: {tstats['items_to_process']}")
        print(f"    Successful episodes: {tstats['successful_episodes']}")
        print(f"    Skipped episodes: {tstats['skipped_episodes']}")
        print(f"    Missing image paths: {tstats['missing_image_paths']}")
        print(f"    Images processed: {tstats['total_images_processed']}")
        if tstats['curve_lengths']:
            avg_len = np.mean(tstats['curve_lengths'])
            std_len = np.std(tstats['curve_lengths'])
            print(f"    Mean curve length: {avg_len:.2f} ± {std_len:.2f}")
            print(f"    Curves truncated: {tstats['episodes_with_truncated_curves']}")
            print(f"    Curves extended: {tstats['episodes_with_extended_curves']}")
        if reward and tstats.get('reward_means'):
            r_task_mean = np.mean(tstats['reward_means'])
            r_task_std = np.std(tstats['reward_means'])
            r_task_min = np.min(tstats['reward_mins'])
            r_task_max = np.max(tstats['reward_maxs'])
            print(f"    Reward distribution: mean={r_task_mean:.4f} ± {r_task_std:.4f} min={r_task_min:.4f} max={r_task_max:.4f}")
        print()

    print("Done. Refer to the per-task summaries above.")


def main():
    # 初始化参数和fk
    points_cfg, trajectories_cfg, tasks_cfg, fk_calculator = init_cli_and_fk()

    start_time = time.time()
    
    # 查找episodes
    episodes_info = find_episodes(tasks_cfg)
    if len(episodes_info) == 0:
        logger.error("No episodes found. Please check your tasks configuration.")
        sys.exit(1)

    for task_name, episodes, max_trajectories in episodes_info:
        banner = f"=== 🚀Start Processing Task: {task_name} ({len(episodes)} episodes, quota={max_trajectories}) ==="
        line = "=" * len(banner)
        print(line)
        print(banner)
        print(line)

        # Initialize simplified global statistics and per-task stats container
        stats = {
            'total_eef_positions': 0,
            'total_successful_episodes': 0,
            'total_images_processed': 0,
            'total_missing_image_paths': 0,
            'curve_type_used': '',
            'chunk_size_used': 0,
        }

        # 计算所有episode的起点和终点位姿
        start_frames, end_frames = compute_episode_frames(episodes, points_cfg, fk_calculator)

        # 计算workspace的参数
        p0, p1, init_rpy, end_mean, end_rpy, static_arm = compute_workspace_metrics(start_frames, end_frames, points_cfg)

        # 根据curve type 在workspace中生成新的起点位姿
        points = generate_workspace_points(p0, p1, init_rpy, points_cfg)
    
        # 生成trajectory
        generate_trajectory_points(points, end_mean, end_rpy, trajectories_cfg, stats, task_name, max_trajectories, static_arm, points_cfg)

        banner = f"=== 🚀End Processing Task: {task_name} ({len(episodes)} episodes, quota={max_trajectories}) ==="
        line = "=" * len(banner)
        print(line)
        print(banner)
        print(line)

    # Calculate processing time
    end_time = time.time()
    processing_time = end_time - start_time
    print(f"Processing time: {processing_time:.2f} s")

if __name__ == "__main__":
    main()
