# G1 Locomotion

基于Isaac Lab v3.0.0、Isaac Sim 6.2/PhysX和RSL-RL的G1 29DOF平地速度跟踪工程，采用Manager-based工作流，训练行为以本地宇树实现为基准。

- [工程职责与运行](docs/工程职责与运行.md)：资产、任务配置和官方训练入口如何配合。
- [任务设计与宇树对照](docs/任务设计与宇树对照.md)：任务细节、功能范围和验证结果。

机器人配置在[assets/g1.py](src/g1_locomotion/assets/g1.py)；任务的场景、动作、观测、奖励等配置按职责拆分，由[env_cfg.py](src/g1_locomotion/tasks/velocity/config/g1/env_cfg.py)组合；PPO配置在[agents/](src/g1_locomotion/tasks/velocity/config/g1/agents)。

## 环境与工程安装

以下服务器端命令均从工作区根目录执行，先激活本工程的`.venv`（教程第2、3章）。生成器只创建工程文件。首次使用，或修改依赖、任务入口等包元数据后，在工程目录里同步一次环境：

```bash
cd projects/g1_locomotion
uv sync          # 创建或更新本工程自己的 .venv
cd ../..
source projects/g1_locomotion/.venv/bin/activate
```

`uv sync`按本工程`pyproject.toml`创建`.venv`并写出`uv.lock`；依赖里的`isaaclab-dev`是Isaac Lab源码仓库，通过`[tool.uv.sources]`的相对路径`../../IsaacLab`找到，所以`IsaacLab/`子模块要先取出。工程以可编辑方式安装，普通代码修改无需重新同步。日常运行只需激活环境。

[scripts/train.sh](scripts/train.sh)和[scripts/play.sh](scripts/play.sh)保存常用命令，分别调用官方`run_train_cli`和`run_play_cli`。脚本直接使用本工程`.venv`里的Python，不需要先激活环境，也不安装依赖；在命令末尾追加官方参数，可覆盖同名选项。

两脚本默认使用物理GPU7，对应进程内的`cuda:0`，并设置`OMNI_KIT_ACCEPT_EULA=yes`，表示接受NVIDIA软件许可、允许无交互启动。也可显式选择GPU，进程内仍使用`cuda:0`：

```bash
CUDA_VISIBLE_DEVICES=6 bash projects/g1_locomotion/scripts/play.sh
```

## 资产检查

这两个辅助脚本使用工程中的G1模型与资产配置，不执行训练，也不需要检查点：

```bash
# 读取USD中的刚体、关节名称和连接关系，无需启动仿真。
python projects/g1_locomotion/scripts/inspect_usd.py

# 固定基座，改变左膝目标角度，检查模型加载、PD响应与状态读取。
OMNI_KIT_ACCEPT_EULA=yes CUDA_VISIBLE_DEVICES=7 \
python projects/g1_locomotion/scripts/inspect_robot.py \
  --num_envs 1 --steps 240 --fixed-base --device cuda:0 --viz none
```

`inspect_usd.py --usd-path /路径/机器人.usd`可读取其他模型。`inspect_robot.py`默认在40步后将左膝目标增加0.2 rad，240步后退出；用`--joint-name`、`--target-offset`调整检查对象和目标，用`--viz viser`或`--viz kit`查看画面。其简单场景与物理循环仅供资产检查，正式训练与策略演示仍使用下文的官方入口。

## 训练与续训

默认训练4096个副本、50000轮，关闭显示。初次检查流程时先用32个副本短跑：

```bash
# 正式训练。
bash projects/g1_locomotion/scripts/train.sh

# 短训练，仅检查流程。
bash projects/g1_locomotion/scripts/train.sh --num_envs 32 --max_iterations 3 --run_name smoke
```

### 训练参数

下表是本工程脚本与任务配置的默认值，不是所有Isaac Lab任务的默认值。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--task` | `G1Locomotion-Velocity-Flat-G1` | 已注册的训练任务 |
| `--rl_library` | `rsl_rl` | 强化学习库 |
| `--device` | `cuda:0` | 进程内的计算设备，物理GPU由`CUDA_VISIBLE_DEVICES`选择 |
| `--num_envs` | `4096` | 并行环境副本数 |
| `--max_iterations` | `50000` | 本次执行的采样/PPO更新轮数；续训时也是额外轮数 |
| `--viz` | `none` | 查看方式，见[实时查看](#实时查看远程桌面与浏览器) |
| `--seed` | `42` | 环境和算法随机种子 |
| `--run_name` | 未设置 | 给运行目录追加名称，便于区分实验 |
| `--experiment_name` | `g1_velocity` | 日志的实验分组名称 |
| `--logger` | `tensorboard` | 日志后端 |
| `--checkpoint` | 未设置 | 不传则从头训练；传入绝对路径或`latest`则续训 |

每轮每个副本采样24个环境步，再进行PPO更新；训练轮数不等于环境步数或物理步数。

### 断点续训

使用本任务最新的可用检查点，额外训练100轮：

```bash
bash projects/g1_locomotion/scripts/train.sh --checkpoint latest --max_iterations 100 --run_name continued
```

也可指定检查点绝对路径。下面使用已有的流程验证权重，正式使用时替换为自己的文件：

```bash
CHECKPOINT=/home/liuhongyuan/workspace/isaaclab_ws/projects/g1_locomotion/logs/rsl_rl/g1_velocity/2026-11-10_07-25-54_lean_structure/model_2.pt
bash projects/g1_locomotion/scripts/train.sh --checkpoint "$CHECKPOINT" --num_envs 32 --max_iterations 100 --run_name continued
```

无需额外添加`--resume`。默认恢复网络、优化器、学习率和迭代编号，仿真环境重新创建；续训输出写入新的运行目录。保留权重相邻的`params/`和`run.json`，使用相同机器人、任务及网络配置。若需要保留网络但使用新优化器和当前配置的学习率，可追加`--no-resume_optimizer_state`。

## 策略演示

默认加载本任务最新检查点，创建4个副本并开启Viser：

```bash
bash projects/g1_locomotion/scripts/play.sh
```

### 策略演示参数

`--task`、`--rl_library`、`--device`和`--seed`与训练默认值相同，其余常用选项如下：

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--checkpoint` | `latest` | 查找本任务最新的可用检查点；也可传入具体文件的绝对路径 |
| `--num_envs` | `4` | 同时运行的机器人副本数 |
| `--viz` | `viser` | 浏览器查看；也可选`kit`或`none` |
| `--real-time` | 不启用 | 尽可能按仿真时间的节奏运行策略，不能保证达到实时速度 |

指定策略时追加`--checkpoint`和绝对路径。普通策略演示持续运行，在服务器终端按Ctrl+C结束；关闭浏览器不会停止仿真。策略演示时会自动导出JIT/ONNX网络，位置见[输出文件](#输出文件与帮助)。

## 实时查看：远程桌面与浏览器

训练和策略演示通过`--viz`选择查看器，使用同一套任务与物理流程，无须修改任务代码；实时查看不会自动录制视频。

| 选项 | 使用方式 |
| --- | --- |
| `--viz kit` | 在支持GPU图形加速的远程桌面内打开Isaac Sim窗口 |
| `--viz viser` | 服务器运行Viser，本地浏览器经SSH隧道查看三维场景 |
| `--viz none` | 关闭全部查看器，仿真继续运行；正式训练默认采用此方式 |

### 远程桌面：Kit窗口

在**远程桌面内的终端**运行，可调整视角、观察机器人和检查场景对象。普通SSH终端不一定连接该桌面。

```bash
# 策略演示最新策略。
bash projects/g1_locomotion/scripts/play.sh --viz kit --num_envs 1 --real-time

# 用少量副本查看训练过程。
bash projects/g1_locomotion/scripts/train.sh --viz kit --num_envs 32 --max_iterations 100
```

### Web浏览器：Viser

在服务器终端运行，SSH终端也可以，无须桌面会话：

```bash
# 策略演示最新策略。
bash projects/g1_locomotion/scripts/play.sh --viz viser --num_envs 1 --real-time

# 查看训练过程。
bash projects/g1_locomotion/scripts/train.sh --viz viser --num_envs 32 --max_iterations 100
```

再在**本地电脑的终端**建立SSH隧道，并保持该终端开启：

```bash
ssh -N -L 8080:127.0.0.1:8080 -p 24022 liuhongyuan@120.224.26.55
```

浏览器打开[http://127.0.0.1:8080](http://127.0.0.1:8080)。端口占用时，在服务器命令末尾追加`env.sim.visualizer_cfgs.port=8081`，隧道改为`-L 8081:127.0.0.1:8081`，浏览器也改用8081。

查看器会增加运行开销，调试时先用少量副本。策略演示也需要关闭显示时，使用`bash projects/g1_locomotion/scripts/play.sh --viz none`。

## 视频录制

录制器把查看器或相机传感器的图像保存为MP4。常用方式是训练时定期录短片、训练后录策略演示；不必录下整个训练过程，也不会自动为每台机器人分别生成视频。

### 录制来源与窗口

录制需要能提供图像帧的来源，**不要求一定使用Kit，也不要求一定显示桌面窗口**。

| 来源 | 使用方式 | 本工程情况 |
| --- | --- | --- |
| Kit查看器 | `--viz kit --video` | 复用Isaac Sim视角，下面的示例采用此方式 |
| Newton GL查看器 | `--viz newton_gl --video` | 可替换Kit；这是查看器选择，不会把PhysX物理后端换成Newton |
| 场景相机传感器 | 配置`VideoRecorderCfg(source="sensor:相机名称")` | 需先添加相机和录制配置，目前未接入 |
| Viser | 单独使用`--viz viser --video`不支持MP4录制 | 可用于实时查看，录MP4时需另有图像来源 |

离屏渲染是在GPU内存中生成图像，再编码成视频，无须在屏幕显示。Kit与Newton GL都支持相应的无窗口运行方式；下面的Kit命令使用远程桌面窗口。Linux上未设置`DISPLAY`时，Newton GL会选择EGL离屏渲染，仍需可用的GPU/EGL环境。

若从场景相机录制，`source="sensor:camera"`中的`camera`是场景相机的名称。添加相机及对应录制配置后，可以使用`--viz none`关闭查看器并继续录制；当前工程没有该配置，不能直接用`--viz none --video`。

### 录制依赖

以下命令复用官方录制接口，无须修改任务代码。视频编码依赖`moviepy<2`已随教程第2章的`--extra video`装好，无需另外安装。

### 策略演示时录一段

```bash
bash projects/g1_locomotion/scripts/play.sh --viz kit --num_envs 1 --video --video_length 500
```

默认加载最新检查点，从策略演示开始录制，录完500个环境步后自动结束。需要固定策略时追加`--checkpoint`和检查点绝对路径。视频采用Kit视角，录制开始前的视角由查看器配置决定，也可在窗口中调整。

上述Kit命令在支持GPU图形加速的远程桌面终端执行。若改用Newton GL，例如在没有桌面的SSH会话中录制，可使用：

```bash
bash projects/g1_locomotion/scripts/play.sh --viz newton_gl --num_envs 1 --video --video_length 500
```

这两条命令是不同查看器的用法示例，实际录制尚未验收；选择Newton GL后，视频采用它自己的视角与渲染效果。

### 训练定期录制

```bash
bash projects/g1_locomotion/scripts/train.sh     --viz kit --num_envs 32 --max_iterations 500     --video --video_length 500 --video_interval 2000
```

| 参数 | 含义 |
| --- | --- |
| `--video` | 开启录制；不传时不录制 |
| `--video_length 500` | 每段覆盖500个环境步 |
| `--video_interval 2000` | 每2000个环境步启动一段；改为0则只录开头一段 |

当前任务每个环境步为`0.005 × 4 = 0.02`秒。因此本例每40秒仿真时间启动一段10秒视频，即录10秒、间隔30秒，再录10秒。步数不乘副本数，也不等于PPO轮数或实际运行秒数；默认50帧/秒，完整视频约10秒，生成耗时取决于仿真、渲染和编码速度。

本工程单独传`--video`时，官方入口默认每段200步、每2000步启动一段。训练录完片段后继续，正常结束时未录满的片段可能较短；play则在完成第一段后退出。

片段写出前的帧占用内存，视频采集和编码也增加开销。长训练建议定期录短片；增大间隔不会关闭查看器本身。训练示例同样可以把`--viz kit`替换为`--viz newton_gl`。

## 输出文件与帮助

默认日志和权重位于以下目录；`--experiment_name`改变实验分组，`--run_name`追加运行名称：

```text
projects/g1_locomotion/logs/rsl_rl/g1_velocity/<时间戳>[_run_name]/
├── model_数字.pt       # 训练检查点
├── params/            # 环境和算法配置快照
├── run.json           # 运行元数据，供检查点发现等流程使用
├── events.out.tfevents.*  # TensorBoard日志
├── exported/          # 官方play生成的policy.pt、policy.onnx
└── videos/
    ├── train/         # 本次训练录制的MP4
    └── play/          # 从该运行检查点策略演示时录制的MP4
```

训练视频按`clip_0000.mp4`等编号保存，策略演示视频前缀会带`model_数字`；终端会打印写入路径。`exported/`只包含导出的网络，训练检查点仍保存在运行目录下。

查看完整官方选项：

```bash
bash projects/g1_locomotion/scripts/train.sh --help
bash projects/g1_locomotion/scripts/play.sh --help
```

目前已验证短训练、续训与Viser策略演示，尚未完成稳定行走能力验收；Kit远程桌面显示和MP4录制仍需在具备相应条件后实际验证。
