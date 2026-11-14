# 搭建与检查 Isaac Lab 环境：一个进程要找到什么

前一章认识了仿真、任务和学习的分工。要让这套分工真正跑起来，启动训练的那个 Python 进程必须同时找到四样东西：Isaac Sim 提供的仿真运行时、Isaac Lab 框架、RSL-RL 学习库，以及本工作区的 G1 任务包 `g1_locomotion`。它们谁依赖谁？按什么顺序安装？装完又用什么确认？

本文先给出组件与版本的总表，看清依赖方向；再沿首次安装的顺序走一遍：创建环境、安装 Isaac Sim、安装 Isaac Lab。随后说明本工作区怎样用 Git 子模块把源码固定在 v3.0.0，以及任务包为什么以可编辑方式、并且带 `--no-deps` 安装。第 5 节回答一个实际会踩到的问题：为什么直接调用环境里的 Python 会缺图形库。第 6 节解释 `pip check` 报告的两处冲突为什么不用修。最后一节用三条检查确认整条链路可用。

本机的这套环境已经装好并通过验证；文中的安装命令供你在新机器上复现，不需要在本工作区重复执行。每条命令的来源和含义在首次出现处解释。

## 1. 一个进程要找到哪些东西

先看总表。这些版本是本机实际安装并验证过的组合，后面各节按它展开：

| 组件 | 负责什么 | 本机版本 |
| --- | --- | --- |
| Python 解释器（Conda 环境 `isaaclab-3.0`） | 提供独立的解释器与包环境 | 3.12.16 |
| Isaac Sim（pip 包 `isaacsim`） | 仿真运行时：PhysX 物理、Kit 应用运行时与渲染 | 6.2.0.0 |
| Isaac Lab 发行标签 | 框架源码的整体版本 | v3.0.0（提交 `e3f7d9ff`） |
| `isaaclab` 核心包 | 框架核心：配置体系、资产与环境组织 | 28.0.0 |
| `isaaclab-physx` | PhysX 后端的资产与仿真适配 | 8.0.0 |
| `isaaclab-rl` | 与学习库的对接层 | 1.5.1 |
| PyTorch（`torch`） | 张量计算与策略网络 | 2.11.0+cu130 |
| TorchVision（`torchvision`） | 视觉相关工具 | 0.26.0+cu130 |
| RSL-RL（`rsl-rl-lib`） | 强化学习算法实现，本例用其中的 PPO | 5.5.1 |
| `g1_locomotion` | 本工作区的 G1 速度跟踪任务包 | 0.1.0 |

这些组件不是平铺的一堆包，依赖方向决定了安装顺序：Isaac Lab 的子包构建在 Isaac Sim 运行时之上，PyTorch 和 RSL-RL 是学习一侧的依赖，`g1_locomotion` 只依赖 Isaac Lab 的子包、不自带 Isaac Sim。所以必须先有 Python 环境，再装 Isaac Sim，然后装 Isaac Lab，最后装任务包。

还要注意版本的两层含义：Isaac Lab 各子包**分别发布版本号**（`isaaclab` 是 28.0.0，`isaaclab-physx` 是 8.0.0），不能只看某一个子包的数字判断发行标签；整体版本以 Git 标签 v3.0.0 为准。Isaac Sim 的版本也随 Isaac Lab 标签确定，确认方法见第 2.2 节。

本文记录的安装发生在一台 Linux 服务器上，机器情况如下：

| 项目 | 本机情况 |
| --- | --- |
| 操作系统 | Ubuntu 22.04.5 LTS（x86_64），内核 5.15 |
| GLIBC | 2.35 |
| GPU | 8×NVIDIA GeForce RTX 3090 |
| 驱动 | 595.99.02（驱动支持 CUDA 13.2） |

`nvidia-smi` 是 NVIDIA 驱动提供的状态工具，显示物理 GPU 编号、显存、驱动版本和负载。安装前先运行它，确认驱动与 GPU 可见、驱动版本满足要求。它显示的 CUDA 版本是**驱动支持**的版本；PyTorch 实际使用的是自己的 CUDA 构建版本（本机为 13.0），两者可以不同，不必强求一致。

选择 Conda 作安装方式，是因为它提供独立的 Python 解释器和依赖隔离，与系统 Python 互不影响。**Git 克隆只取得源码文件**，不会自动安装任何 Python 包或 Isaac Sim 运行时，所以源码和运行时要分别安装——这正是下一节的内容。

## 2. 首次安装：先环境、再 Isaac Sim、后 Isaac Lab

三个步骤各解决一个问题：先有一个干净的 Python 环境，再往里放进仿真运行时，最后让框架和学习库都指向这个环境。

### 2.1 创建并激活 Conda 环境

`conda create` 创建新环境，`-n` 指定名称，`python=3.12` 指定解释器版本；`conda activate` 把当前 shell 切换到该环境，此后 `python` 和 `pip` 都指到环境内部：

```bash
conda create -n isaaclab-3.0 python=3.12
conda activate isaaclab-3.0
```

后续所有安装命令都在激活后的环境中执行。解释器路径与包版本留到第 7 节统一检查。

### 2.2 安装 Isaac Sim：版本由 Isaac Lab 标签决定

**先确定版本，再安装。** Isaac Sim 的版本必须与 Isaac Lab 版本对应，不能随意选：打开[官方安装说明](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html)，页首徽章和安装命令标明了该 Isaac Lab 版本支持的 Isaac Sim 版本。Isaac Lab v3.0.0 对应 **Isaac Sim 6.2.0.0**（官方明确 5.1 及更早版本不支持）。换用其他 Isaac Lab 标签时，按同样方式重新确认，不要沿用本文数字。

用 pip 安装，并添加 NVIDIA 的包索引获取相关依赖：

```bash
python -m pip install "isaacsim[all,extscache]==6.2.0.0" --extra-index-url https://pypi.nvidia.com
```

`[all,extscache]` 是安装选项：`all` 选择完整功能依赖，`extscache` 额外安装扩展缓存。`--extra-index-url` 让 pip 同时到 NVIDIA 的包索引查找驱动 Isaac Sim 所需的包。采用 pip 方式后，不需要再下载独立的 Isaac Sim 安装包或建立 `_isaac_sim` 链接。

首次启动 Isaac Sim 需要接受 NVIDIA 软件许可。无交互的环境（例如 SSH 脚本）可以设置 `OMNI_KIT_ACCEPT_EULA=yes` 表示接受；本工作区的训练和演示脚本都带了这个设置。

### 2.3 安装 Isaac Lab 源码与学习依赖

取得 Isaac Lab v3.0.0 源码。可以直接克隆官方仓库并检出标签：

```bash
git clone https://github.com/isaac-sim/IsaacLab.git --branch v3.0.0
```

本工作区用 Git 子模块把源码固定在 `IsaacLab/` 目录（见第 3 节）；源码放在哪个目录由你决定，下文以 `IsaacLab/` 为例。

进入源码目录，运行官方安装入口 `isaaclab.sh`：

```bash
cd IsaacLab
./isaaclab.sh -i 'rl[rsl-rl]'
```

`-i` 是 `--install` 的简写。它把 Isaac Lab 的**全部核心子包**（`isaaclab`、`isaaclab-physx`、`isaaclab-rl`、`isaaclab-tasks` 等十二个）可编辑安装到当前激活的环境，并安装表中 CUDA 13.0 版的 PyTorch 及公共依赖；Isaac Sim 已在上一步装好，不会重装。引号里的 `'rl[rsl-rl]'` 是额外依赖选择器，安装强化学习一侧的 RSL-RL 库。含方括号的选择器要加引号，避免 shell 对方括号做特殊处理；官方帮助也明确给出了这一写法。

`isaaclab.sh` 在 v3.0.0 仍可用，但官方已标记它将在后续版本移除（脚本运行时会打印相应提示），新版官方文档推荐 `uv` 工作流。本文沿用本机实际使用的入口。安装完成后，再固定四个依赖版本：

```bash
python -m pip install numba==0.64.0 llvmlite==0.46.0 click==8.3.3 huggingface-hub==1.16.1
```

这些版本与本机的已验证组合一致，避免 pip 在后续安装中自行选择不匹配的版本。另外两处 `fsspec` 和 `urllib3` 的版本覆盖放到第 6 节单独解释，因为它们涉及 `pip check` 的冲突提示。

## 3. 子模块：把源码固定在 v3.0.0

本工作区的 `IsaacLab/` 不是一份普通拷贝，而是唯一的 Git 子模块，固定在官方标签 v3.0.0 对应的提交 `e3f7d9ff`。子模块的意义是：主仓库记录"此时应使用哪个提交"，克隆主仓库时可以按记录精确还原框架源码，保证教程中的 API 与命令和本地源码一致。

克隆主仓库后，若 `IsaacLab/` 目录为空，在工作区根目录执行：

```bash
git submodule update --init --recursive
```

注意**不要加 `--remote`**：那会拉取子模块远程分支的最新提交，破坏固定版本。同理，本工作区不擅自升级 Isaac Lab 标签；教程中所有接口和行为都以这份本地源码为准。

## 4. 可编辑安装与 `--no-deps`：任务包怎样进入环境

任务包 `g1_locomotion` 的安装命令是：

```bash
python -m pip install --no-deps -e projects/g1_locomotion
```

两个选项各解决一个问题。

`-e`（`--editable`）是**可编辑安装**：pip 不把代码复制进环境的 site-packages，只记录一条指向源码目录的引用；`import g1_locomotion` 时直接加载 `projects/g1_locomotion` 里的源码。因此普通的源码修改（改配置、改函数）立即生效，无需重装。两种情况需要重新执行安装：移动了源码目录，或修改了包元数据（例如 `pyproject.toml` 里的入口声明）。第 2.3 节的 `isaaclab.sh -i` 对框架子包用的也是可编辑安装。

`--no-deps` 的意思是**只安装本包，不解析它的依赖列表**。这个工程的 `pyproject.toml` 声明了 `isaaclab-dev` 等依赖；如果让 pip 正常解析，它会去检查并可能升级整套 Isaac Lab 与 Isaac Sim 依赖，破坏已经装好并验证过的版本组合。加 `--no-deps` 的前提是依赖已经在环境里——第 2 节的安装保证了这一点。移动目录、改入口声明后重装时同样要带上它。

## 5. 激活钩子与 `.runtime/`：为什么不能直接调用环境里的 Python

一个实际会踩到的问题：`conda activate isaaclab-3.0` 之后一切正常；但如果跳过激活，直接运行 `/home/用户名/miniconda3/envs/isaaclab-3.0/bin/python` 启动仿真，进程会找不到 Vulkan、EGL 等图形库而启动失败。环境里明明装了 Isaac Sim，为什么还缺库？

因为 Isaac Sim 的渲染路径需要 Vulkan、EGL 图形库和与驱动匹配的 NVIDIA 驱动库，而 pip 装进 Conda 环境的 Isaac Sim 包不包含这些库。本工作区把它们放在工作区的 `.runtime/` 目录下：`ubuntu22/` 是 Ubuntu 22.04 的系统图形库副本，`nvidia-595.99.02/` 是与本机驱动匹配的 NVIDIA 驱动库和 Vulkan/EGL 描述文件。进程要找到它们，靠的是几个环境变量；设置这些变量的，是激活时自动执行的**钩子脚本**。

Conda 激活环境时会执行 `envs/isaaclab-3.0/etc/conda/activate.d/` 目录下的脚本。本机的钩子（`zz_isaaclab3_runtime.sh`，路径为本机样例）导出以下变量：

| 变量 | 指向 | 作用 |
| --- | --- | --- |
| `LD_LIBRARY_PATH` | `.runtime/ubuntu22/...` 与 `.runtime/nvidia-595.99.02/lib` 两个目录 | 动态库搜索路径，进程据此找到图形与驱动库 |
| `VK_ICD_FILENAMES`、`VK_DRIVER_FILES` | `.runtime/nvidia-595.99.02/nvidia_icd.json` | Vulkan 加载哪份驱动描述 |
| `__EGL_VENDOR_LIBRARY_FILENAMES` | `.runtime/nvidia-595.99.02/10_nvidia.json` | EGL 选择哪个厂商实现 |
| `ISAACLAB_PATH` | 工作区 `IsaacLab/` 目录 | Isaac Lab 源码位置 |

脚本开头用 `_ISAACLAB3_RUNTIME_ACTIVE` 变量做守卫：已设置就跳过，避免重复激活时把路径叠加多份。`.runtime/` 目录为本机所有、不入 Git，其余机器需要按各自系统与驱动版本准备对应内容。

这就是本套教程所有命令都从 `conda activate isaaclab-3.0` 开始的原因：激活不只切换解释器，还把图形库路径接进进程。

## 6. `pip check` 的两处"冲突"是有意覆盖

`pip check` 是 pip 自带的一致性检查，逐条比对已装包声明的版本约束。在本环境运行，会稳定输出两条：

```text
isaacsim-core 6.2.0.0 has requirement fsspec==2026.2.0, but you have fsspec 2026.9.0.
isaacsim-kernel 6.2.0.0 has requirement urllib3==2.7.0, but you have urllib3 2.8.0.
```

即 Isaac Sim 要求 `fsspec==2026.2.0`、`urllib3==2.7.0`，环境里实际是 `fsspec 2026.9.0` 和 `urllib3 2.8.0`。这不是装错了：Isaac Lab 官方的依赖声明对这两个包做了**有意覆盖**，要求高于 Isaac Sim 固定的版本；本机的实际版本也落在官方覆盖声明的范围内。这套版本组合已通过安装时的验证（物理冒烟测试与短训练）。

所以看到这两条提示不需要"修复"：不要为了消除它们重新解析或降级依赖，那会改变已验证的组合，引入的风险远大于提示本身。除此之外若 `pip check` 还报出其他冲突，才值得排查。

## 7. 装好了吗：三项检查

安装完成后，从工作区根目录激活环境，用三条命令确认进程能找到全部四类组件。以下同时给出本机的实际输出要点，供对照。

**一、确认解释器。** `python -c` 执行引号内的 Python 语句；这里打印解释器路径和版本：

```bash
conda activate isaaclab-3.0
python -c "import sys; print(sys.executable); print(sys.version)"
```

本机输出：

```text
/home/用户名/miniconda3/envs/isaaclab-3.0/bin/python
3.12.16 ...
```

路径在 `envs/isaaclab-3.0/bin/` 下，说明 `python` 确实指向 Conda 环境内部，而不是系统解释器；版本与第 1 节表格一致。

**二、确认包安装位置。** `python -m pip show` 打印已装包的版本与位置信息：

```bash
python -m pip show isaacsim isaaclab isaaclab-physx isaaclab-rl torch rsl-rl-lib g1_locomotion
```

逐项核对三点。第一，各包的 `Version` 与第 1 节表格一致。第二，Isaac Lab 各子包与 `g1_locomotion` 都有 `Editable project location` 一行：`isaaclab` 等指向 `IsaacLab/source/` 下的对应目录，`g1_locomotion` 指向 `projects/g1_locomotion`——这正是第 4 节可编辑安装留下的记录，import 加载的就是这些源码。第三，`isaacsim`、`torch`、`rsl-rl-lib` 没有 `Editable project location`，它们是普通安装，包内容在 site-packages 中；`Location` 字段是安装元数据的位置，与源码路径是两回事。

**三、确认命令入口能找到任务。** `isaaclab` 是 Isaac Lab 安装后提供的官方命令入口，用于发现任务、训练和策略演示（加载已保存的策略，按当前观测实时计算动作并运行仿真），`--help` 查看全部子命令。`list_envs` 子命令列出当前进程能发现的全部任务，`--keyword` 按名称过滤：

```bash
isaaclab list_envs --keyword G1Locomotion
```

本机输出是一张带边框的五列表：

```text
+-----------------------------------------------------------------------------------------------------------------------------------------------------------+
|                                                            Available Environments in Isaac Lab                                                            |
+--------+-------------------------------+---------------------------------+-----------------------------------------------------------------+--------------+
| S. No. | Task Name                     | Entry Point                     | Config                                                          | RL Libraries |
+--------+-------------------------------+---------------------------------+-----------------------------------------------------------------+--------------+
|   1    | G1Locomotion-Velocity-Flat-G1 | isaaclab.envs:ManagerBasedRLEnv | g1_locomotion.tasks.velocity.config.g1.env_cfg:G1VelocityEnvCfg | rsl_rl       |
+--------+-------------------------------+---------------------------------+-----------------------------------------------------------------+--------------+
```

表中唯一的任务行同时确认了两件事：`isaaclab` 命令入口可用；`g1_locomotion` 包已被正确安装并发现，其中的 G1 速度跟踪任务可以按 ID 引用。本节只需确认任务出现在列表中。

三项都通过，说明一个 Python 进程能找到仿真运行时、框架、学习库和任务包，本章的安装链条完整。至于训练能否在 GPU 上顺利跑起来，要由实际运行任务来回答，不属于安装检查的范围。

## 8. 完成标准

- 能按依赖方向说明安装顺序：创建并激活环境 → 按 Isaac Lab 标签确定并安装 Isaac Sim → 安装 Isaac Lab 源码与学习依赖 → 安装任务包。
- 能解释可编辑安装和 `--no-deps` 分别避免什么问题，以及什么情况下需要重装。
- 能解释为什么必须 `conda activate`，而不是直接调用环境里的解释器路径。
- 能运行第 7 节的三项检查，并说清每项输出分别证明了什么。

## 9. 官方参考资料

| 官方资料 | 适合查阅的内容 |
| --- | --- |
| [Isaac Lab v3.0.0 安装说明](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html) | 系统要求、Isaac Sim 版本对应、各安装方式与验证方法 |
| [Isaac Lab v3.0.0 官方源码](https://github.com/isaac-sim/IsaacLab/tree/v3.0.0) | 本文所用安装入口和依赖配置的版本依据 |
