# G1运动学服务器使用说明

## 概述

本目录包含一个本地运动学服务器，用于将OpenPI策略服务器返回的末端位姿动作转换为关节角动作。

## 工作流程

1. **客户端** (`data_collect_client.py`) 从OpenPI策略服务器获取动作（16维末端位姿格式）
2. **本地运动学服务器** (`collect_server.py`) 接收这些动作，通过逆解转换为关节角
3. **客户端** 接收转换后的关节角，发送给机器人执行

## 文件说明

- `collect_server.py`: 本地运动学服务器，集成G1正逆运动学
- `README.md`: 本说明文件

## 使用方法

### 1. 启动本地运动学服务器

```bash
# 在项目根目录下
cd data_collect_auto
python collect_server.py --host 0.0.0.0 --port 8001
```

或者使用默认配置：
```bash
python collect_server.py
```

服务器将在 `ws://0.0.0.0:8000` 启动（默认端口8000）。

### 2. 配置客户端使用本地服务器

在 `data_collect_client.py` 的 `main()` 函数中，配置参数：

```python
config = {
    "openpi_host": "120.255.8.153",      # OpenPI策略服务器地址
    "openpi_port": 6792,                  # OpenPI策略服务器端口
    "camera_group": ['head', 'hand_left', 'hand_right'],
    "inference_interval": 0.1,
    "display_images": False,
    "kinematics_server_host": "localhost",  # 本地运动学服务器地址
    "kinematics_server_port": 8001          # 本地运动学服务器端口
}
```

### 3. 运行客户端

```bash
cd packages/openpi-client
python data_collect_client.py
```

## 动作格式说明

### 输入格式（从OpenPI策略服务器）
16维末端位姿：
- `[左位置(3) + 左四元数(4), 右位置(3) + 右四元数(4), 左夹爪, 右夹爪]`

### 输出格式（发送给机器人）
16维关节角：
- `[左臂7关节, 右臂7关节, 左夹爪, 右夹爪]`

## 注意事项

1. **端口冲突**: 确保本地运动学服务器端口与OpenPI策略服务器端口不同
2. **依赖**: 需要安装以下依赖：
   - `pinocchio` (通过 `pin` 包)
   - `numpy`
   - `websockets`
   - `msgpack-numpy`
3. **URDF文件**: 确保 `third_party/G1_Kinematics/G1_URDF_120s/urdf/G1/G1_120s.urdf` 存在

## 故障排除

### 服务器启动失败
- 检查端口是否被占用
- 检查URDF文件路径是否正确
- 检查Pinocchio是否正确安装

### 逆解失败
- 检查输入动作是否在机器人工作空间内
- 调整IK参数（`ik_eps`, `ik_max_iter`, `ik_dt`, `ik_damp`）
- 检查当前机器人状态是否合理

### 客户端连接失败
- 确认本地服务器已启动
- 检查 `kinematics_server_host` 和 `kinematics_server_port` 配置
- 检查防火墙设置

## 调试

服务器和客户端都会输出详细的日志信息，包括：
- 连接状态
- 动作形状和范围
- 逆解转换结果
- 错误信息

可以通过日志来诊断问题。

