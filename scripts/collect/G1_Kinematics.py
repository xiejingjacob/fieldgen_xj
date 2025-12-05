#!/usr/bin/env python3
"""
G1 机器人正向和逆向运动学接口

提供两个主要接口函数：
1. joints_16d_to_ee_pose_16d: 16维关节角 -> 16维末端位姿+夹爪
2. ee_pose_16d_to_joints_16d: 16维末端位姿+夹爪 -> 16维关节角
"""

import numpy as np
import pinocchio as pin
from pathlib import Path
from scipy.spatial.transform import Rotation as R


# ============================================================================
# 配置常量
# ============================================================================

URDF_PATH = Path(__file__).resolve().parent / "G1_URDF_120s/urdf/G1/G1_120s.urdf"

LEFT_JOINTS = [
    "idx21_arm_l_joint1", "idx22_arm_l_joint2", "idx23_arm_l_joint3",
    "idx24_arm_l_joint4", "idx25_arm_l_joint5", "idx26_arm_l_joint6",
    "idx27_arm_l_joint7",
]

RIGHT_JOINTS = [
    "idx61_arm_r_joint1", "idx62_arm_r_joint2", "idx63_arm_r_joint3",
    "idx64_arm_r_joint4", "idx65_arm_r_joint5", "idx66_arm_r_joint6",
    "idx67_arm_r_joint7",
]

LEFT_EE = "gripper_l_center_link"
RIGHT_EE = "gripper_r_center_link"


# ============================================================================
# 模型构建和辅助函数
# ============================================================================

def build_model():
    """构建Pinocchio模型和数据结构"""
    model = pin.buildModelFromUrdf(str(URDF_PATH))
    data = model.createData()
    left_ids = [model.getJointId(name) for name in LEFT_JOINTS]
    right_ids = [model.getJointId(name) for name in RIGHT_JOINTS]
    left_ee = model.getFrameId(LEFT_EE)
    right_ee = model.getFrameId(RIGHT_EE)
    return model, data, left_ids, right_ids, left_ee, right_ee


def set_arm_joints(model, joint_ids, q, values):
    """设置机械臂关节角度"""
    for local_idx, joint_id in enumerate(joint_ids):
        idx_q = model.joints[joint_id].idx_q
        q[idx_q] = values[local_idx]


def get_arm_joints(model, joint_ids, q):
    """获取机械臂关节角度"""
    vals = []
    for joint_id in joint_ids:
        idx_q = model.joints[joint_id].idx_q
        vals.append(float(q[idx_q]))
    return np.array(vals)


def forward_pose(model, data, q, frame_id):
    """计算末端执行器位姿"""
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    placement = data.oMf[frame_id]
    return placement.translation.copy(), placement.rotation.copy()


def damped_least_squares_ik(
    model, data, q_init, frame_id, target_se3,
    joint_ids, eps=1e-4, it_max=400, dt=0.2, damp=1e-6, verbose=False
):
    """
    阻尼最小二乘法求解逆运动学
    
    Args:
        model: Pinocchio模型
        data: Pinocchio数据
        q_init: 初始关节配置
        frame_id: 目标帧ID
        target_se3: 目标SE3位姿
        joint_ids: 关节ID列表
        eps: 收敛精度
        it_max: 最大迭代次数
        dt: 步长
        damp: 阻尼系数
        verbose: 是否打印迭代信息
    
    Returns:
        q: 求解得到的关节配置
    
    Raises:
        RuntimeError: 如果IK未收敛
    """
    q = q_init.copy()
    velocity_indices = []
    for joint_id in joint_ids:
        joint = model.joints[joint_id]
        velocity_indices.extend(range(joint.idx_v, joint.idx_v + joint.nv))

    for it in range(it_max):
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        current_pose = data.oMf[frame_id]
        err_se3 = pin.log(target_se3.actInv(current_pose))
        R = current_pose.rotation
        err_linear = R @ err_se3.linear
        err_angular = R @ err_se3.angular
        err = np.hstack((err_linear, err_angular))

        err_norm = np.linalg.norm(err)
        if verbose and (it % 50 == 0 or err_norm < eps):
            print(f"[IK] iter={it} err={err_norm:.2e}")

        if err_norm < eps:
            return q

        jacobian = pin.computeFrameJacobian(
            model, data, q, frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )
        J_arm = jacobian[:, velocity_indices]
        hessian = J_arm.T @ J_arm + damp * np.eye(J_arm.shape[1])
        gradient = -J_arm.T @ err
        dq_arm = np.linalg.solve(hessian, gradient)

        dq_full = np.zeros(model.nv)
        dq_full[velocity_indices] = dq_arm
        q = pin.integrate(model, q, dq_full * dt)

    raise RuntimeError("IK 未收敛")


# ============================================================================
# 主要接口函数
# ============================================================================

def joints_16d_to_ee_pose_16d(joints_16d, model=None, data=None, 
                                left_ids=None, right_ids=None, 
                                left_ee=None, right_ee=None):
    """
    正向运动学：将16维关节角转换为16维末端位姿+夹爪向量
    
    输入格式: [左臂7关节, 右臂7关节, 左夹爪, 右夹爪] (16维)
    输出格式: [左位置(3) + 左四元数(4), 右位置(3) + 右四元数(4), 左夹爪, 右夹爪] (16维)
    
    Args:
        joints_16d: numpy array of shape (16,)
            输入格式: [左臂7关节, 右臂7关节, 左夹爪, 右夹爪]
        model, data, left_ids, right_ids, left_ee, right_ee: 可选的模型参数
            如果为None，会在函数内部构建（首次调用会较慢）
    
    Returns:
        ee_pose_16d: numpy array of shape (16,)
            输出格式: [左位置(3) + 左四元数(4), 右位置(3) + 右四元数(4), 左夹爪, 右夹爪]
            四元数格式: [x, y, z, w] (scipy标准格式)
    
    Example:
        >>> joints = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7,  # 左臂7关节
        ...                     0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7,  # 右臂7关节
        ...                     0.5, 0.5])  # 左夹爪, 右夹爪
        >>> ee_pose = joints_16d_to_ee_pose_16d(joints)
        >>> print(ee_pose.shape)  # (16,)
    """
    joints_16d = np.asarray(joints_16d, dtype=np.float64)
    if joints_16d.shape != (16,):
        raise ValueError(f"输入维度错误，期望(16,)，得到{joints_16d.shape}")
    
    # 如果模型参数未提供，构建模型
    if model is None:
        model, data, left_ids, right_ids, left_ee, right_ee = build_model()
    
    # 提取关节角和夹爪值
    left_joints = joints_16d[0:7]
    right_joints = joints_16d[7:14]
    left_gripper = joints_16d[14]
    right_gripper = joints_16d[15]
    
    # 构建完整的关节配置（包括其他关节，设为中性位置）
    q = pin.neutral(model)
    set_arm_joints(model, left_ids, q, left_joints)
    set_arm_joints(model, right_ids, q, right_joints)
    
    # 计算左臂末端位姿
    left_pos, left_rot = forward_pose(model, data, q, left_ee)
    left_quat = R.from_matrix(left_rot).as_quat()  # [x, y, z, w] 格式
    
    # 计算右臂末端位姿
    right_pos, right_rot = forward_pose(model, data, q, right_ee)
    right_quat = R.from_matrix(right_rot).as_quat()  # [x, y, z, w] 格式
    
    # 组装16维输出向量: [左位置(3) + 左四元数(4), 右位置(3) + 右四元数(4), 左夹爪, 右夹爪]
    ee_pose_16d = np.concatenate([
        left_pos,           # 3维
        left_quat,          # 4维 [x, y, z, w]
        right_pos,          # 3维
        right_quat,         # 4维 [x, y, z, w]
        [left_gripper],     # 1维
        [right_gripper]     # 1维
    ])
    
    return ee_pose_16d.astype(np.float32)


def ee_pose_16d_to_joints_16d(ee_pose_16d, q_init=None, model=None, data=None,
                                left_ids=None, right_ids=None,
                                left_ee=None, right_ee=None,
                                ik_eps=1e-4, ik_max_iter=400, ik_dt=0.2, ik_damp=1e-6,
                                verbose=False):
    """
    逆向运动学：将16维末端位姿+夹爪向量转换为16维关节角
    
    输入格式: [左位置(3) + 左四元数(4), 右位置(3) + 右四元数(4), 左夹爪, 右夹爪] (16维)
    输出格式: [左臂7关节, 右臂7关节, 左夹爪, 右夹爪] (16维)
    
    Args:
        ee_pose_16d: numpy array of shape (16,)
            输入格式: [左位置(3) + 左四元数(4), 右位置(3) + 右四元数(4), 左夹爪, 右夹爪]
            四元数格式: [x, y, z, w] (scipy标准格式)
        q_init: 可选的初始关节配置，如果为None，使用中性位置
        model, data, left_ids, right_ids, left_ee, right_ee: 可选的模型参数
            如果为None，会在函数内部构建（首次调用会较慢）
        ik_eps: IK收敛精度，默认1e-4
        ik_max_iter: IK最大迭代次数，默认400
        ik_dt: IK步长，默认0.2
        ik_damp: IK阻尼系数，默认1e-6
        verbose: 是否打印IK求解过程，默认False
    
    Returns:
        joints_16d: numpy array of shape (16,)
            输出格式: [左臂7关节, 右臂7关节, 左夹爪, 右夹爪]
    
    Raises:
        RuntimeError: 如果左臂或右臂IK求解失败
    
    Example:
        >>> ee_pose = np.array([0.3, 0.2, 0.5,  # 左位置
        ...                      0, 0, 0, 1,     # 左四元数 [x,y,z,w]
        ...                      0.3, -0.2, 0.5, # 右位置
        ...                      0, 0, 0, 1,     # 右四元数 [x,y,z,w]
        ...                      0.5, 0.5])      # 左夹爪, 右夹爪
        >>> joints = ee_pose_16d_to_joints_16d(ee_pose)
        >>> print(joints.shape)  # (16,)
    """
    ee_pose_16d = np.asarray(ee_pose_16d, dtype=np.float64)
    if ee_pose_16d.shape != (16,):
        raise ValueError(f"输入维度错误，期望(16,)，得到{ee_pose_16d.shape}")
    
    # 如果模型参数未提供，构建模型
    if model is None:
        model, data, left_ids, right_ids, left_ee, right_ee = build_model()
    
    # 提取末端位姿和夹爪值
    left_pos = ee_pose_16d[0:3]
    left_quat = ee_pose_16d[3:7]  # [x, y, z, w]
    right_pos = ee_pose_16d[7:10]
    right_quat = ee_pose_16d[10:14]  # [x, y, z, w]
    left_gripper = ee_pose_16d[14]
    right_gripper = ee_pose_16d[15]
    
    # 将四元数转换为旋转矩阵
    left_rot = R.from_quat(left_quat).as_matrix()
    right_rot = R.from_quat(right_quat).as_matrix()
    
    # 构建目标SE3位姿
    left_target_se3 = pin.SE3(left_rot, left_pos)
    right_target_se3 = pin.SE3(right_rot, right_pos)
    
    # 初始化关节配置
    if q_init is None:
        q = pin.neutral(model)
    else:
        q = q_init.copy()
    
    # 对左臂进行IK求解
    try:
        q = damped_least_squares_ik(
            model, data, q, left_ee, left_target_se3, left_ids,
            eps=ik_eps, it_max=ik_max_iter, dt=ik_dt, damp=ik_damp,
            verbose=verbose
        )
    except RuntimeError as e:
        if verbose:
            print(f"左臂IK求解失败: {e}")
        raise RuntimeError(f"左臂IK求解失败: {e}")
    
    # 对右臂进行IK求解
    try:
        q = damped_least_squares_ik(
            model, data, q, right_ee, right_target_se3, right_ids,
            eps=ik_eps, it_max=ik_max_iter, dt=ik_dt, damp=ik_damp,
            verbose=verbose
        )
    except RuntimeError as e:
        if verbose:
            print(f"右臂IK求解失败: {e}")
        raise RuntimeError(f"右臂IK求解失败: {e}")
    
    # 提取左右臂关节角
    left_joints = get_arm_joints(model, left_ids, q)
    right_joints = get_arm_joints(model, right_ids, q)
    
    # 组装16维输出向量: [左臂7关节, 右臂7关节, 左夹爪, 右夹爪]
    joints_16d = np.concatenate([
        left_joints,        # 7维
        right_joints,       # 7维
        [left_gripper],     # 1维
        [right_gripper]     # 1维
    ])
    
    return joints_16d.astype(np.float32)


# ============================================================================
# 测试函数
# ============================================================================

def test_fk_ik_16d(seed=42, verbose=False):
    """
    测试16维FK和IK的往返转换
    
    Args:
        seed: 随机种子
        verbose: 是否打印详细信息
    
    Returns:
        tuple: (原始关节角, FK结果, IK恢复的关节角)
    """
    print("=" * 60)
    print("测试16维FK/IK接口函数")
    print("=" * 60)
    
    # 构建模型
    model, data, left_ids, right_ids, left_ee, right_ee = build_model()
    
    # 生成随机16维关节角
    rng = np.random.default_rng(seed)
    joints_16d = np.concatenate([
        rng.uniform(low=-1.5, high=1.5, size=7),  # 左臂7关节
        rng.uniform(low=-1.5, high=1.5, size=7),  # 右臂7关节
        rng.uniform(low=0.0, high=1.0, size=1),   # 左夹爪
        rng.uniform(low=0.0, high=1.0, size=1)    # 右夹爪
    ])
    
    print(f"\n原始16维关节角:")
    print(f"  左臂: {joints_16d[0:7]}")
    print(f"  右臂: {joints_16d[7:14]}")
    print(f"  左夹爪: {joints_16d[14]:.4f}, 右夹爪: {joints_16d[15]:.4f}")
    
    # FK: 关节角 -> 末端位姿
    ee_pose_16d = joints_16d_to_ee_pose_16d(
        joints_16d, model, data, left_ids, right_ids, left_ee, right_ee
    )
    print(f"\nFK结果 (16维末端位姿+夹爪):")
    print(f"  左位置: {ee_pose_16d[0:3]}")
    print(f"  左四元数: {ee_pose_16d[3:7]}")
    print(f"  右位置: {ee_pose_16d[7:10]}")
    print(f"  右四元数: {ee_pose_16d[10:14]}")
    print(f"  左夹爪: {ee_pose_16d[14]:.4f}, 右夹爪: {ee_pose_16d[15]:.4f}")
    
    # IK: 末端位姿 -> 关节角
    # 使用原始关节角作为初始值，这样更可能找到接近原始解的解
    q_init_from_joints = pin.neutral(model)
    set_arm_joints(model, left_ids, q_init_from_joints, joints_16d[0:7])
    set_arm_joints(model, right_ids, q_init_from_joints, joints_16d[7:14])
    
    joints_16d_recovered = ee_pose_16d_to_joints_16d(
        ee_pose_16d, q_init=q_init_from_joints,
        model=model, data=data, left_ids=left_ids, right_ids=right_ids,
        left_ee=left_ee, right_ee=right_ee, verbose=verbose
    )
    
    print(f"\nIK恢复的16维关节角:")
    print(f"  左臂: {joints_16d_recovered[0:7]}")
    print(f"  右臂: {joints_16d_recovered[7:14]}")
    print(f"  左夹爪: {joints_16d_recovered[14]:.4f}, 右夹爪: {joints_16d_recovered[15]:.4f}")
    
    # 计算误差
    joint_error = np.linalg.norm(joints_16d - joints_16d_recovered)
    print(f"\n关节角误差 (L2范数): {joint_error:.6f}")
    
    # 验证：用恢复的关节角再次做FK，检查末端位姿是否一致
    ee_pose_16d_verify = joints_16d_to_ee_pose_16d(
        joints_16d_recovered, model, data, left_ids, right_ids, left_ee, right_ee
    )
    pose_error = np.linalg.norm(ee_pose_16d - ee_pose_16d_verify)
    print(f"末端位姿误差 (L2范数): {pose_error:.6f}")
    
    if joint_error < 0.01 and pose_error < 0.001:
        print("\n✅ 测试通过！")
    else:
        print("\n⚠️  测试警告：误差较大，可能需要调整IK参数")
    
    return joints_16d, ee_pose_16d, joints_16d_recovered


if __name__ == "__main__":
    # 运行测试
    test_fk_ik_16d(seed=42, verbose=False)

