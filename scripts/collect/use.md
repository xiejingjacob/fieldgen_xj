## 运动学服务器 + 数据采集客户端 启动说明

本说明介绍如何在本机启动并联调：

- 运动学服务器：`data_collect_auto/collect_server.py`
- 数据采集客户端：`packages/openpi-client/data_collect_client.py`

整体流程为：

> 每约 2 秒：客户端上传当前 16 维关节状态 → 服务器对当前关节做 FK 并打印当前末端位姿 → 使用预设目标末端位姿做 IK → 将 IK 得到的 16 维关节角+夹爪下发给客户端 → 客户端执行关节指令并采集图像+状态保存到本地。

---

## 1. 环境准备

cd /home/jikangyi/vla/openpi
conda activate pin   # 或你的实际 Conda 环境名确保该环境中已安装：

- `pinocchio`
- A2D 机器人 SDK (`a2d_sdk`)
- `numpy` / `scipy`（与 SDK 兼容的版本）
- `opencv-python`（用于图像保存）

---

## 2. 启动运动学服务器（collect_server）

在 **终端 1** 中执行：

cd /home/jikangyi/vla/openpi

python3 data_collect_auto/collect_server.py \
  --host 0.0.0.0 \
  --port 8001启动成功后，会看到类似输出：

正在加载G1运动学模型...
✅ G1运动学模型加载完成
[服务器] 使用默认目标位姿
[服务器] 目标位姿 (16维): [ ... 16个数 ... ]
🚀 G1运动学服务器启动成功
   地址: ws://0.0.0.0:8001
   等待客户端连接...### 2.1 服务器行为概览

- 接收来自客户端的 `obs`：
  - 当 `obs["state"]` 存在且 `input_type` 自动检测为 `"joints"` 时，`state` 被视为 16 维关节角+夹爪。
- 对输入关节执行：
  1. **正向运动学（FK）**：
     - 使用 `joints_16d_to_ee_pose_16d(joints_16d, ...)` 计算**当前末端位姿**（16 维：左右位置+四元数+夹爪）。
     - 仅打印，不用于 IK 目标。
  2. **目标末端位姿 IK**：
     - 使用预设目标位姿 `self.target_ee_pose_16d` 做逆解：
      
       joints_16d = ee_pose_16d_to_joints_16d(
           self.target_ee_pose_16d,
           q_init=当前关节展开到 Pinocchio 配置,
           ...
       )
            - 打印“针对目标位姿 IK 得到的 16 维关节角+夹爪（用于控制）”。

- **IK 失败处理**：
  - 如果某个动作的 IK 抛出 `RuntimeError`，服务器会打印：
   
    [服务器]  动作 i 逆解失败: ...
    [服务器][警告] IK 未收敛，本次不下发关节指令
      - 该动作不会加入返回列表。
  - 如果本轮所有动作都 IK 失败，则服务器不返回 `"actions"` 字段，只返回 `server_timing`，意味着**本轮不下发任何新指令**。

---

## 3. 启动数据采集客户端（data_collect_client）

在 **终端 2** 中执行：

cd /home/jikangyi/vla/openpi

python3 packages/openpi-client/data_collect_client.py启动成功日志示例：

=== 启动数据采集WebSocket客户端 ===
目标服务器: ws://127.0.0.1:8001
初始化数据采集相机接口...
初始化机器人控制器（仅用于状态采集/命令执行）...
[DataClient] 尝试连接 ws://127.0.0.1:8001 ...
[DataClient] ✅ 已连接 ws://127.0.0.1:8001
[DataClient] 已接收服务器元数据
...### 3.1 客户端行为概览

`DataCollectionWebSocketClient` 的主要逻辑：

1. **采集当前观测（每一轮）**：
  
   payload = {
       "images": {
           "image": head_img,
           "hand_left_image": left_img,
           "hand_right_image": right_img,
       },
       "state": state,            # 16 维: 14 关节 + 2 夹爪 (mm)
       "timestamp": time.time(),
   }
   2. **保存观测到本地**（对齐时间戳）：
   - 根目录：`data_logs/`
   - 使用毫秒时间戳 `ts_ms = int(timestamp * 1000)` 作为统一前缀 `base_name`。
   - 三路图像（先从 BGR 转为 RGB 再保存）：
     - `data_logs/head/{base_name}.png`
     - `data_logs/left/{base_name}.png`
     - `data_logs/right/{base_name}.png`
   - 状态 JSON：
     - `data_logs/state/{base_name}.json`
     - 内容：
      
       {
         "timestamp": <float>,
         "state": [16个浮点数]
       }
       3. **上传当前关节状态到运动学服务器**：
  
   obs = {
       "state": state.astype(np.float32)
   }
   await websocket.send(msgpack_pack(obs))
   4. **接收服务器返回的 IK 关节命令并执行**：
  
   raw = await websocket.recv()
   response = msgpack_unpack(raw)
   actions = response.get("actions", None)

   if actions is not None:
       actions = np.asarray(actions, dtype=np.float32).reshape(1, -1)
       self.robot_controller.execute_action(actions)
       await asyncio.sleep(action_settle_time)
      - 当服务器未返回 `"actions"`（例如 IK 未收敛）时，本轮不会调用 `execute_action`，机器人保持上一状态。

### 3.2 控制频率（2 秒一次）

- 在 `DataCollectionWebSocketClient.__init__` 和 `main()` 的 `config` 中：

"action_settle_time": 2.0,表示每次执行完 IK 下发的指令后，客户端会 `await asyncio.sleep(2.0)`，因此约 **每 2 秒** 向服务器上传一次 `state` 并下发一次新指令。

如需修改频率：

- 将 `2.0` 改为你想要的秒数，例如 `1.0` 或 `0.5`。

---

## 4. 目标末端位姿的配置

在 `data_collect_auto/collect_server.py` 的 `KinematicsPolicy.__init__` 中，默认目标末端位姿为：

# 格式: [左位置3, 左四元数4, 右位置3, 右四元数4, 左夹爪(mm), 右夹爪(mm)]
self.target_ee_pose_16d = np.array([
    0.5827051,   0.38884406,  0.9037848,   # 左手位置 (m)
    0.75821567, -0.29379228,  0.54225165,  0.21156141,  # 左手四元数 [x,y,z,w]
    0.5993648,  -0.34472975,  0.81895643,  # 右手位置 (m)
   -0.30816337,  0.72448885,  0.3387421,   0.5151747,   # 右手四元数 [x,y,z,w]
    34.93,       34.98        # 左夹爪(mm), 右夹爪(mm)
], dtype=np.float64)- 修改这 16 个数即可改变“机器人要到达的末端目标位姿”。
- 服务器对每一轮上传的关节 `state`，都会用这组目标位姿做 IK 得到新的关节目标。

---

## 5. 夹爪控制与归一化

在 `robot_controller.py` 中，夹爪控制函数 `_move_gripper_direct`：

def _move_gripper_direct(self, target_positions: List[float]):
    # target_positions: 物理单位为 mm，大约范围 [35, 120]
    tp = np.asarray(target_positions, dtype=np.float32)
    # 映射到 [0,1]：35mm -> 0.0, 120mm -> 1.0
    tp = (tp - 35.0) / (120.0 - 35.0)
    tp = np.clip(tp, 0.0, 1.0).tolist()

    print(f"夹持器原始目标(mm): {list(target_positions)}")
    print(f"夹持器归一化下发([0,1]): {tp}")

    self.robot.move_gripper(tp)因此：

- 服务器返回的第 15/16 维夹爪值仍以**mm** 表达（如 34.93, 119.95），  
- 客户端在下发前会映射到 [0,1]，适配 SDK 的期望格式。

---

## 6. 安全注意事项

- 当前 `RobotController` 中的 `move_arm` / `move_gripper` 已恢复真实下发，请务必：
  - 确保机器人周围无人员与障碍物；
  - 初次测试时速度可适当降低，或先线下只跑 FK/IK 验证脚本。
- 如需仅做离线验证，可暂时在 `robot_controller.py` 中注释：
 
  self.robot.move_arm(...)
  self.robot.move_gripper(...)
    这样整条链路仍会运行、打印、保存数据，但不会驱动真机。

---