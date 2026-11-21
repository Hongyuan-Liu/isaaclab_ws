# 累积 Rulings（统一审阅时汇总用；跨批次持久记录）

用户指令：连续推进剩余章节（7→8-13→14-17），最后统一审阅；分支 codex/manager-course-06-14，不 push。

## 基础篇（ch1-4，已交付）
1. 原地工作不建 worktree（feature 分支＋运行核对依赖本工作区环境路径）。若错：提交在当前分支可 reset。
2. 模型选择：implementer/reviewer sonnet，终审 opus。若错：fix-loop 升级。
3. 规范清理以 grep 为闸，残留"工作记录"引用一并清除。若错：无实质风险。
4. list_envs 写五列（源码 list_envs.py:62；设计写四列）。若错：按源码本就正确。
5. ch2 安装命令以 install_profile.yaml 为准 rl[rsl-rl]（旧稿带 visualizer[viser]）。若错：核对 profile 如实写。
6. ch2"四列"判 Important 事实错误，重开 Task3 修复。若错：ch2/ch3 列数不一致误导读者（已修复）。
7. 终审 base 用 68ac231（计划起点）而非 merge-base 6ccd309。若错：范围略窄但本计划全覆盖。
8. M6：ch1 §5.2 2.x 表压缩为要点（设计具体指令优先于规范一般条款），保留六事实。若错：用户偏好表格可还原。
9. M5 保持现状（规范一遍解释规则，视频对比 ch1/ch3 已教）。若错：§82 严格读法欠一句对比可后补。
10. park：ch3"渲染步长与物理步长相互独立"措辞偏松（实为整数倍）。若错：可后改"由物理步长×渲染间隔得出"。
11. park：ch3 空闲句省略 RTX 3090 型号（ch2 机器表已载）。若错：可零成本补回。

## 资产与场景篇（ch5-6，已交付）
1. 原地工作不建 worktree。若错：可 reset。
2. 模型选择 sonnet/opus。若错：fix-loop 升级。
3. 文件名 ch5=5-接入与配置G1资产.md、ch6=6-组织场景与仿真节奏.md（设计新标题）。若错：改名同步 README 成本低。
4. 模型来源只用宇树官方模型库（manifest HF unitreerobotics/unitree_model），去除旧稿 Gitee 链接。若错：用户想要仓库链接可后补。
5. 终审 base 用 36428eb（本篇起点）。若错：范围略窄但本篇全覆盖。
6. M1 GitHub 源码树外链（ch5/ch6）保留（官方钉 v3.0.0、核对用途）。若错：用户偏好 docs-only 两处一起换。
7. M3/M4 措辞润色（21.7 期望、计时器周期与数据计算时机）随修复波改准。若错：无实质风险。

## 环境机制篇（ch7，已交付；含跨篇 ch5/6 链接修复）
1. 原地工作不建 worktree。若错：可 reset。
2. 模型选择 sonnet/opus（ch7 源码锚点已钉死）。若错：fix-loop 升级。
3. 文件名 7-Manager-based环境怎样运转.md。若错：改名同步 README 成本低。
4. 跨篇确认缺陷：ch5/ch6 短式 API URL 失效（503/404），随本篇终审波改 isaaclab.<module>.html（curl 200）。若错：仅 URL 格式，风险低。
5. M3/M4 must-fix（总图 B5 补 recorder、构造骨架补 decimation 旗标来源）；M1/:120/:105/:314/:154 润色随波；M2 保留（语义属 ch11）。若错：措辞/图一致性，风险低。
6. 用户要求连续推进、统一审阅，故不呈现逐篇 finishing 菜单，直接收尾进入下一篇；整合菜单留到全部完成。若错：用户已明示统一审阅。
7. park：ch7:86 代码摘录内注释略超源码注释（"to use it in mdp functions"）。非阻塞，留统一审阅。

## 任务篇（ch8-13，已交付）
1. 原地工作不建 worktree。若错：可 reset。
2. 模型选择 sonnet/opus。若错：fix-loop 升级。
3. 文件名 ch8-命令速度目标怎样产生 / 9-动作从网络输出到关节目标 / 10-观测策略和价值网络看到什么 / 11-奖励怎样评价一步 / 12-终止与事件 / 13-课程难度怎样随表现变化（设计标题去全角冒号）。若错：改名同步 README 成本低。
4. brief 仅含步骤（锚点在计划共享节），各 dispatch 附该章事实锚点＋全局约束；实施者以源码为准。若错：锚点为便利地图，源码权威。
5. ch11 摘录签名 std/command_name 顺序错（Important）重开 fix round 1 对齐 rewards.py:356，15/15 def 复核。若错：摘录保真承诺（已修复）。
6. 终审 2 Important（ch11:84 alive 有界性、ch12:95 height 方向）must-fix＋4 Minor 随波改；其余 acceptable-as-is。若错：均措辞，风险低。
7. park：ch12 §2 摘录省略内联注释未标（注释非语句，约定省略注释）。非阻塞。
8. 连续推进不呈现逐篇 finishing 菜单（沿用用户统一审阅裁定）。

## 训练与评估篇（ch14-17，已交付）
1. 原地工作不建 worktree。若错：可 reset。
2. 模型选择：implementer/reviewer 原 sonnet，因 sonnet 档月度配额耗尽（429，提示 12-11 重置）改 opus 档完成 ch16/17＋审查＋润色。若错：opus 亦受限则转 native（未发生）。
3. 文件名 14-PPO与RSL-RL配置 / 15-训练链路从命令到learn / 16-策略演示与导出 / 17-评估G1是否学会了速度跟踪（设计标题去全角冒号）。若错：改名同步 README 成本低。
4. 运行时章节实跑：ch15 短训练 32×3 产兼容检查点供 ch16/17；play 用 timeout 有界验证；评估三模式+check_model 实跑；运行产物 git-ignored 绝不提交；短训练/短检查点不证明学会行走，结论如实（三模式均~1.3s 摔倒、失败 1.0，展示方法非行走结论）。若错：运行失败则如实记录（未发生）。
5. ch14 超时补值 V(s_{t+1})→V(s_t)（Important，对 RSL-RL ppo.py:130/154-156 核实）重开 fix round 1。若错：源码事实（已修复）。
6. 终审 Ready to merge YES（无 Critical/Important）；做可选润色波 9 项（ch14 维度括号、ch15 suppress 归属/it-0 措辞/版本过滤、ch16/17 换行、ch17 console 换序/Rendering 行/used_layers 行）。若错：均措辞/格式，风险低。
7. 连续推进不呈现逐篇 finishing 菜单（沿用用户统一审阅裁定）；全部完成后统一呈现整合选项。
8. park/acceptable：ch16:130 与 ch15:375 latest 边缘简化（两章共享，版本已同步）；评估产物在 workspace-root logs/（引用与实际一致）。非阻塞。