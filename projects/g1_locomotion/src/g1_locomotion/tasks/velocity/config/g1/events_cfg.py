"""事件配置：启动随机化、回合重置和定时推扰。"""

from isaaclab.envs import mdp
from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.utils import configclass


@configclass
class EventsCfg:
    """组织任务的事件配置。

    Event（事件）是交给框架在指定时机执行的环境操作，例如设置初始状态、
    随机化质量和摩擦系数、施加推扰；不只是指碰撞、摔倒等事情。
    事件也不一定随机，每回合恢复同一个固定姿态也可以配置为事件。

    本例使用三种执行时机，由各项的mode指定：
    - startup：环境启动时执行一次，例如随机设置机器人材质和躯干质量。
    - reset：环境重置、开始新回合时执行，例如设置整体位姿和关节初始状态。
    - interval：仿真运行中按时间间隔执行，例如每隔5秒推扰一次。

    官方还支持prestartup：在仿真开始运行前执行，用于修改USD场景中的属性；本例未使用。
    mode也可以自定义名称，但需要在环境代码中主动触发，单写一个名称不会自动执行。

    本类配置的事件项：
    - material：启动时随机设置机器人碰撞形状的静摩擦、动摩擦和碰撞恢复系数。
    - torso_mass：启动时在原始躯干质量上增加随机变化量，并按质量比例调整转动惯量。
    - external_wrench：重置时给躯干设置外力和外力矩；本例范围均为0，实际不施加。
    - root_state：重置时在默认整体初态上增加随机偏移，计算并设置位置、姿态、线速度和角速度。
    - joint_state：重置时将默认关节角度和角速度乘以随机系数，分别限制到位置软限位和速度限值后设置。
    - push：运行中每隔5秒仿真时间，给实际整体速度增加世界X、Y方向的随机增量，模拟推扰。

    在环境配置中通过events = EventsCfg()使用，由框架按上述时机执行各项操作。
    动作、观测、奖励和终止判断分别放在对应配置中；这里主要配置改变环境或机器人状态、属性的操作。
    """

    # EventTermCfg是Isaac Lab官方的单项事件配置类：
    # func指定执行的官方函数或可调用类，mode指定执行时机，params中的参数传给func。
    # 下方material、torso_mass等是自行指定的事件项名。

    # material：随机设置机器人碰撞形状的摩擦系数和碰撞恢复系数，让策略适应不同的接触条件。
    # 通过官方randomize_rigid_body_material实现；此项修改机器人材质，不修改地面材质。
    material = EventTermCfg(
        func=mdp.randomize_rigid_body_material,
        mode="startup",  # 环境启动时执行一次，不在每回合重新随机化。
        params={
            # asset_cfg指定当前事件作用于哪些对象；SceneEntityCfg是官方提供的对象选择配置类。
            # "robot"选择场景配置中robot属性对应的机器人，body_names=".*"选择它的全部刚体。
            # 本事件因此会随机设置这台机器人所有刚体上碰撞形状的摩擦系数和碰撞恢复系数。
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.0),   # 静摩擦系数随机取0.3～1.0，影响接触后是否开始滑动，无单位。
            "dynamic_friction_range": (0.3, 1.0),  # 动摩擦系数随机取0.3～1.0，影响滑动时的摩擦力，无单位。
            "restitution_range": (0.0, 0.0),       # 碰撞恢复系数的随机取值范围，无单位；上下限都为0，固定取0。
            # PhysX先按上述范围随机生成64组（静摩擦系数、动摩擦系数、碰撞恢复系数），
            # 再为asset_cfg指定的机器人所有刚体上的每个碰撞形状，随机分配其中一组参数。
            "num_buckets": 64,
            # 控制是否保证动摩擦系数不大于静摩擦系数。
            # False时，静摩擦和动摩擦系数独立随机取值，动摩擦系数可能大于静摩擦系数。
            # True时，若采到的动摩擦系数大于静摩擦系数，就将动摩擦系数降为静摩擦系数。
            "make_consistent": False,
        },
    )

    # torso_mass：随机改变G1的躯干质量，使策略练习在躯干轻一些或重一些时控制机器人。
    # 通过官方randomize_rigid_body_mass实现，各环境分别随机设置躯干质量。
    torso_mass = EventTermCfg(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",  # 环境启动时随机设置一次，后续回合重置时不重新随机化质量。
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),  # 本事件只作用于robot机器人的躯干刚体torso_link。
            "mass_distribution_params": (-1.0, 3.0),                        # 当前add操作的质量变化量范围，kg；负值减轻，正值加重。
            # operation指定如何修改质量：add加上随机值，scale乘以随机值，abs直接使用随机值作为质量。
            # 本例选add：新质量 = 原始质量 + 随机变化量；例如原始质量5 kg、随机值2 kg，新质量为7 kg。
            "operation": "add",
            "distribution": "uniform",  # uniform表示在上述范围内均匀随机取值，各环境分别取值。
            # 控制修改质量后，是否同步调整刚体的转动惯量。
            # True时，新惯量 = 原始惯量×新质量/原始质量，让惯量随质量一起变化。
            # False时，只修改质量，保留原始惯量。惯量描述刚体转动时改变转速的难易程度。
            "recompute_inertia": True,
            "min_mass": 1e-6,  # 随机修改后的质量下限，kg；小于此值时设为此值，避免零质量或负质量。
        },
    )

    # external_wrench：给机器人躯干施加外力和外力矩；力推动刚体，力矩使刚体转动。
    # 通过官方apply_external_force_torque实现。
    # 本例所有分量都设为0，函数直接跳过，不施加外力或外力矩；运行中的推扰由下面的push事件实现。
    external_wrench = EventTermCfg(
        func=mdp.apply_external_force_torque,
        mode="reset",  # 每次重置环境、开始新回合时执行。
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),  # 指定本事件的作用对象为robot的躯干刚体。
            # 三个分量分别沿躯干刚体自身的X、Y、Z轴取值，不是沿世界坐标轴。
            "force_range": (0.0, 0.0),   # 外力三个分量各自的随机取值范围，N；上下限都为0，因此全为0。
            "torque_range": (0.0, 0.0),  # 绕三轴的外力矩分量各自的随机取值范围，N·m；本例全为0。
        },
    )

    # root_state：每次重置时，基于默认初态随机调整机器人的整体位置、姿态和速度。
    # 默认初态由assets/g1.py定义，加载机器人时保存；随机偏移范围由下面的params指定。
    # 框架在重置时调用官方reset_root_state_uniform：读取默认初态 → 采样偏移 → 计算最终状态 → 写入仿真。
    root_state = EventTermCfg(
        func=mdp.reset_root_state_uniform,
        mode="reset",  # 每次环境重置、开始新回合时重新设置。
        params={
            "asset_cfg": SceneEntityCfg("robot"),  # 重置场景中robot机器人的整体状态。
            # pose_range指定位置和姿态的随机偏移范围，各环境分别均匀随机取值。
            # 位置 = 所属环境原点 + 默认位置 + 随机偏移；x、y沿世界坐标轴各偏移-0.5～0.5 m。
            # yaw为绕Z轴的转向角，相对默认姿态随机偏转-3.14～3.14 rad，约为-180°～180°。
            # 未写出的z、roll、pitch不增加偏移，因此保留默认高度、侧倾角和俯仰角。
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            # velocity_range指定在默认整体速度上增加的随机速度范围。
            # x、y、z对应世界三轴线速度(m/s)，roll、pitch、yaw对应绕世界三轴的角速度(rad/s)。
            # 下面的字典为六个分量都设置(0.0, 0.0)，即不增加速度；本例默认速度为0，所以从静止开始。
            "velocity_range": {key: (0.0, 0.0) for key in ("x", "y", "z", "roll", "pitch", "yaw")},
        },
    )

    # joint_state：每次重置时，基于默认关节角度和角速度进行随机缩放，设置关节初始状态。
    # 默认值由assets/g1.py定义，加载机器人时保存；缩放系数范围由下面的params指定。
    # 框架重置时调用官方reset_joints_by_scale：读取默认值 → 采样系数 → 相乘 → 按限值裁剪 → 写入仿真。
    # 角度裁剪到关节位置软限位内，角速度裁剪到允许的正、反向速度范围内。
    joint_state = EventTermCfg(
        func=mdp.reset_joints_by_scale,
        mode="reset",  # 每次环境重置、开始新回合时重新设置。
        params={
            "position_range": (1.0, 1.0),   # 关节角度的随机缩放系数范围，无单位；两端都为1，角度=默认角度×1。
            "velocity_range": (-1.0, 1.0),  # 关节角速度的随机缩放系数范围，无单位；角速度=默认角速度×随机系数。
            # 本例所有关节的默认角速度为0，乘任何系数仍为0；(-1, 1)不是直接设置-1～1 rad/s。
            "asset_cfg": SceneEntityCfg("robot"),  # 本事件作用于robot的全部关节，未指定joint_names时不限制关节名称。
        },
    )

    # push：定时给机器人一次速度推扰，让策略练习受扰后保持平衡、继续运动。
    # 通过官方push_by_setting_velocity实现，给当前实际整体速度加一个随机增量。
    # 例如原来沿X以0.2 m/s运动，随机增加0.3 m/s后，实际速度变为0.5 m/s。
    # 此项不修改目标速度命令，策略需要在受扰后恢复对目标速度的跟踪。
    push = EventTermCfg(
        func=mdp.push_by_setting_velocity,
        mode="interval",             # 仿真运行中按时间间隔执行。
        # 两个值指定推扰间隔的随机范围，单位为仿真秒；(5, 5)表示固定间隔5秒。
        # 默认各环境分别计时，每次环境重置后重新等待5秒。
        interval_range_s=(5.0, 5.0),
        params={
            "asset_cfg": SceneEntityCfg("robot"),  # 推扰对象为场景中的robot机器人。
            # velocity_range在这里是实际速度增量的随机范围，不是机器人最终速度的范围。
            # 各环境沿世界X、Y方向分别均匀随机增加-0.5～0.5 m/s；负值表示向该轴负方向增加速度。
            # 未写出的Z方向线速度和三个方向角速度保持原值。
            "velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)},
        },
    )
