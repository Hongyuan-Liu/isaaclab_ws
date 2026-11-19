# 搭建与检查 Isaac Lab 环境

在一台 Ubuntu 服务器上用 uv 创建环境，装好 Isaac Sim 和 Isaac Lab。命令都从第 2 步创建的工作目录里执行。

## 1. 服务器配置

| 项目 | 配置 |
| --- | --- |
| 操作系统 | Ubuntu 22.04.5 LTS（x86_64），GLIBC 2.35 |
| GPU | 8 张 NVIDIA RTX 3090，每张 24 GB 显存 |
| 驱动 | 580.173.02，支持 CUDA 13.0 |
| 内存 | 376 GB |

驱动和 GPU 用 `nvidia-smi` 查看：

```bash
nvidia-smi
```

输出的第一行信息（GPU 列表较长，只摘表头）：

```text
| NVIDIA-SMI 580.173.02             Driver Version: 580.173.02     CUDA Version: 13.0     |
```

`CUDA Version: 13.0` 表示这个驱动最高能运行 CUDA 13.0 编译的程序，不表示装了 CUDA 13.0 工具包。PyTorch 的预编译包自带 CUDA 运行库，本例的 `torch 2.11.0+cu130` 是 CUDA 13.0 构建，只看驱动支持的 CUDA 版本，与系统里另装的 CUDA 工具包无关（本例服务器 `/usr/local` 下是 CUDA 12.x，不影响）。GPU 列表还显示各卡的显存占用，运行 GPU 任务前先看负载，选空闲的卡。

## 2. 要安装的软件和版本

Isaac Lab v3.0.0 决定了它依赖的其余软件版本。仓库里自带的 `pyproject.toml` 声明了依赖，`uv.lock` 把每个包的确切版本锁定下来，所以我们只选定 Isaac Lab 的版本，其余都由安装时按它的锁文件装入，不用自己写配置，也不用自己选版本。“由哪一步装入”指第 3 节的步骤。

| 软件 | 版本 | 作用 | 由哪一步装入 |
| --- | --- | --- | --- |
| uv | 0.12.10 | Python 的包和环境管理工具：创建环境、解析并安装依赖 | 第 1 步 |
| Isaac Lab 源码 | v3.0.0 | 框架源码仓库，固定在官方标签 | 第 2 步 |
| Python | 3.12 | 解释器，创建环境时由 uv 自动下载 | 第 3 步 |
| Isaac Sim（`isaacsim`） | 6.2.0.0 | PhysX 物理引擎、USD 场景、渲染，以及承载它们的 Omniverse Kit 运行时 | 第 4 步 |
| Isaac Lab 核心包、PyTorch、Warp、Newton、RSL-RL、Viser 等 | 跟随 Isaac Lab | 环境与任务框架、官方任务；张量计算（CUDA 13.0 构建的 PyTorch）；GPU 内核库与另一套物理引擎；PPO 训练；浏览器查看器 | 第 4 步 |

Isaac Sim 的版本由 Isaac Lab 标签决定，这个对应关系有两处可查：官方安装说明中 Isaac Sim 一项写明 v3.0.0 对应 Isaac Sim 6.2；Isaac Lab 源码根目录的 `pyproject.toml` 里，`isaacsim` 可选依赖固定为 `isaacsim[all,extscache]==6.2.0.0`。第 4 步安装的就是这个可选依赖，所以装哪个版本跟着 Isaac Lab 走。换其他 Isaac Lab 版本时，到对应标签的这两处查配套的 Isaac Sim 版本。官方对系统、GPU、驱动、内存的要求见文末的安装说明。

## 3. 安装

官方推荐用 uv 管理环境。下面五步装好环境并说明怎样运行命令。

### 第 1 步：安装 uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

安装脚本把 `uv` 放到 `~/.local/bin`。重新打开终端后，用 `uv --version` 确认能找到它。

### 第 2 步：创建工作目录并取得 Isaac Lab 源码

```bash
mkdir isaaclab_ws && cd isaaclab_ws
git clone https://github.com/isaac-sim/IsaacLab.git --branch v3.0.0
```

工作目录的名字自取，本教程叫 `isaaclab_ws`，后文称为工作区根目录，环境和之后的工程都放在这里，以后的命令也都从这里执行。`git clone` 把官方仓库复制到工作目录下的 `IsaacLab/`，`--branch v3.0.0` 检出发布标签而不是主分支。

### 第 3 步：创建并激活虚拟环境

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
```

`uv venv` 在当前目录创建虚拟环境 `.venv`，`--python 3.12` 指定解释器版本，本机没有时 uv 会自动下载。环境放在工作区根目录，以后各个工程共用它。`source .venv/bin/activate` 激活环境：之后在这个终端里敲的 `python`、`isaaclab` 都指向这个环境。每次新开终端，都要回到工作区根目录再激活一次。

### 第 4 步：安装 Isaac Lab

```bash
cd IsaacLab
uv sync --active --locked --extra isaacsim --extra rsl-rl --extra viser --extra video
cd ..
```

`uv sync` 读取 `IsaacLab/` 里自带的 `pyproject.toml` 和 `uv.lock`，按锁文件安装依赖。几个选项的含义：

- `--active`：装进当前激活的环境，也就是上一步的 `.venv`。不写的话，uv 会忽略激活的环境，转而在 `IsaacLab/` 里另建一个 `.venv`。
- `--locked`：严格按锁文件里的版本安装；如果锁文件与 `pyproject.toml` 不一致，就报错，而不是悄悄改写锁文件。
- `--extra`：选择要安装的可选依赖，它们都在 `IsaacLab/pyproject.toml` 里定义：`isaacsim` 是 Isaac Sim 6.2.0.0，`rsl-rl` 是 RSL-RL，`viser` 是浏览器查看器，`video` 是录制视频用的 moviepy。Isaac Lab 核心包（来自 `IsaacLab/` 源码，可编辑安装）、PyTorch、Warp、Newton 等是默认依赖，不用选。

第一次安装要下载 PyTorch 和 Isaac Sim，本例用了约 30 分钟，`.venv` 约 25 GB，磁盘空间要留够。

> **注意：`uv sync` 是精确同步，会清掉锁文件之外的包。** 所以 `uv sync --active` 只在第一次建环境时执行。以后用 `uv pip install` 装的包（包括后面接入的工程）不会被记录到任何文件里，如果需要再次执行 `uv sync --active`（例如补充一个 `--extra`），要加上 `--inexact` 保留它们；也不要在别的工程目录里执行 `uv sync --active`，它会按那个工程自己的依赖清理环境。不加 `--active` 的 `uv sync` 不会碰这个环境。

### 第 5 步：运行命令

环境激活后，直接运行 `isaaclab ...`、`python ...` 即可，例如第 3 章的 `isaaclab list_envs`。

Isaac Sim 第一次启动要求接受 NVIDIA Omniverse 许可协议；在脚本或 SSH 等无法交互确认的场合，运行时设置环境变量 `OMNI_KIT_ACCEPT_EULA=yes`。首次启动还要下载扩展，可能超过十分钟。

## 官方参考

- [Isaac Lab v3.0.0 安装说明](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html)：官方对操作系统、GPU、驱动、内存等的要求
- [uv 官方文档](https://docs.astral.sh/uv/)
