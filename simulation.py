import mesa
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from mesa.datacollection import DataCollector

# ==========================================
# 1. 论文参数配置 (Calibration from Literature)
# ==========================================
PARAMS = {
    "N": 100,               # Agents数量
    "K": 1000,              # 资源上限
    "r": 0.3,               # 资源再生率
    "temptation_ratio": 1.5, # I-frame收益是We-frame的倍数
    "damage_ratio": 0.5,    # I-frame基础损害倍数（会被拥挤效应放大）
    "alpha_we": 0.12,       # [Identity Utility] We-frame身份认同bonus (平衡I的物质优势)
    "theta": 0.05,          # [Barrier 1] Activation Threshold (lowered to allow switching)
    "lambda_I": 1.0,        # I-frame 基础损失厌恶系数 (归一化基准)
    "lambda_We": 1.8,       # [Barrier 2] We-frame 损失厌恶系数 (非对称性)
    "gamma": 0.08,          # [Barrier 3] Temporal Accumulation (时间衰减率) - unbounded mode
    "H_max": 0.85,          # [Barrier 3] Bounded mode: 最大习惯强度
    "k_habit": 0.05,        # [Barrier 3] Bounded mode: 习惯形成速率
    "beta": 5.0,            # Logit模型灵敏度 (increased for sharper transitions)
    "memory_window": 5,     # 记忆窗口
    "sim_steps": 200        # 模拟步长
}

# ==========================================
# 2. Agent 定义
# ==========================================
class IdentityAgent(mesa.Agent):
    """
    一个具有双重身份框架 (I-frame vs We-frame) 的智能体。
    决策逻辑遵循 Prospect Theory。
    """
    def __init__(self, model, initial_frame="I"):
        super().__init__(model)  # Mesa 3.x: only pass model, not unique_id
        self.frame = initial_frame  # "I" or "We"
        self.time_in_frame = 0      # 记录在这个身份停留了多久 (Barrier 3)
        self.payoff_history = []    # 记忆窗口

    def get_harvest_amount(self, resource_level):
        """
        根据当前身份决定收割策略
        核心社会困境：I-frame获得更多但造成额外损害

        设计原理（公地悲剧）：
        - MSY (最大可持续产量) = r * K / 4
        - We-agent: 保守收割 = 0.6 * MSY/N（低于可持续水平，留有缓冲）
        - I-agent: 获得 temptation_ratio * 0.6 * MSY/N（个人获利更多）
                   但造成额外资源损害（隐性成本）

        这创造真正的公地悲剧：
        - 个人视角：I总是比We收获更多 → 诱惑切换到I
        - 集体视角：I造成的损害使资源崩溃 → 最终所有人都受损
        - 心理障碍：阻止短视的切换，给合作系统存活的机会
        """
        N = self.model.num_agents
        r = self.model.r
        K = self.model.K

        # 资源可用性因子（资源低于阈值时减少收获）
        availability = min(1.0, resource_level / (K * 0.2))

        # 基础收割量 = 0.6 * MSY / N (留有缓冲，允许一些I-agents存在而不崩溃)
        base_harvest = 0.6 * (r * K / 4.0) / N

        if self.frame == "I":
            # 贪婪策略：获得更多，但也会造成资源损害
            return self.model.temptation_ratio * base_harvest * availability
        else:
            # 合作策略：保守收割
            return base_harvest * availability

    def get_damage_caused(self, harvest_amount):
        """
        计算I-frame造成的额外资源损害
        只有I-frame会造成损害（过度开采、破坏生态等）

        关键设计：损害与I-agent数量非线性相关（拥挤效应）
        - 少量I-agent: 损害较小，系统可以承受
        - 大量I-agent: 损害急剧增加，触发资源崩溃

        这创造了真正的阈值效应：
        - 高We比例 → 少量I造成的损害可被再生抵消 → 稳定
        - 低We比例 → I造成的损害超过再生能力 → 崩溃
        """
        if self.frame == "I":
            # 计算当前I-agent比例
            i_count = sum(1 for a in self.model.agents if a.frame == "I")
            i_ratio = i_count / self.model.num_agents

            # 非线性损害：I比例越高，每个I造成的损害越大
            # damage_multiplier = base * (1 + crowding_effect)
            # 当i_ratio=0.3时，multiplier≈1.0; 当i_ratio=0.7时，multiplier≈2.0
            crowding_factor = 1.0 + (i_ratio ** 2) * 3.0

            return self.model.damage_ratio * harvest_amount * crowding_factor
        return 0.0

    def calculate_utility(self, harvest, resource_level=None):
        """
        效用函数: 基于收获量
        U = ln(harvest + 1)

        注意：agents只能看到自己的收获，看不到造成的资源损害
        这是公地悲剧的关键：个人理性导致集体非理性
        """
        return np.log(harvest + 1)

    def step(self):
        # 1. 获取当前资源信息
        current_resource = self.model.resource

        # 2. 计算实际收割 (Actual Payoff)
        my_harvest = self.get_harvest_amount(current_resource)
        my_utility = self.calculate_utility(my_harvest)

        # 加入身份认同效用 (Identity Utility): We-frame有内在价值
        if self.frame == "We":
            my_utility += self.model.alpha_we

        # 3. 计算反事实收割 (Counterfactual Payoff: "如果我换了身份会怎样？")
        # Agent预估：如果我切换身份，我会获得多少？
        # 注意：Agent只看到收获，看不到造成的损害
        N = self.model.num_agents
        K = self.model.K
        r = self.model.r

        availability = min(1.0, current_resource / (K * 0.2))
        base_harvest = 0.6 * (r * K / 4.0) / N

        if self.frame == "I":
            # 当前是I，考虑切换到We
            alt_harvest = base_harvest * availability
            alt_utility = self.calculate_utility(alt_harvest) + self.model.alpha_we  # We有identity bonus
        else:
            # 当前是We，考虑切换到I（看起来收获更多，但会造成隐性损害）
            alt_harvest = self.model.temptation_ratio * base_harvest * availability
            alt_utility = self.calculate_utility(alt_harvest)  # I没有identity bonus

        # 4. 决策：是否切换身份？ (Triple Barrier Logic)
        self.decide_switching(my_utility, alt_utility)

        # 5. 更新状态
        self.time_in_frame += 1

        # 6. 执行收割和损害 (通知模型扣除资源)
        self.model.total_harvest_this_step += my_harvest
        self.model.total_damage_this_step += self.get_damage_caused(my_harvest)

    def decide_switching(self, current_u, alt_u):
        """
        核心逻辑: Triple Psychological Barrier
        支持不同的 asymmetry_mode 和 temporal_mode
        """
        # [Barrier 1 & 2] Utility Differential with Asymmetry
        diff = alt_u - current_u

        # 根据 asymmetry_mode 决定损失厌恶系数
        if self.model.asymmetry_mode == "none":
            # 无非对称性：两个方向都是 1.0
            effective_diff = diff
        elif self.model.asymmetry_mode == "symmetric":
            # 对称模式：两个方向都使用相同的系数 (lambda_We)
            effective_diff = diff / self.model.lambda_We_ratio
        else:  # "asymmetric"
            # 非对称模式：We->I 的门槛更高
            if self.frame == "We":
                effective_diff = diff / self.model.lambda_We_ratio
            else:
                effective_diff = diff / self.model.lambda_I_ratio

        # [Barrier 1] Activation Threshold (Theta)
        if effective_diff < self.model.theta:
            switch_prob = 0.0
        else:
            # 使用 Sigmoid 函数计算基础概率
            switch_prob = 1.0 / (1.0 + np.exp(-self.model.beta * (effective_diff - self.model.theta)))

            # [Barrier 3] Temporal Accumulation - 根据 temporal_mode 选择不同机制
            if self.model.temporal_mode == "none":
                # 无时间效应
                pass
            elif self.model.temporal_mode == "unbounded":
                # 原始的无界指数衰减: exp(-gamma * t)
                decay_factor = np.exp(-self.model.gamma * self.time_in_frame)
                switch_prob *= decay_factor
            else:  # "bounded"
                # 新的有界习惯强度模型: H(t) = H_max * (1 - exp(-k*t))
                # P_switch = P_base * (1 - H(t))
                H_t = self.model.H_max * (1 - np.exp(-self.model.k_habit * self.time_in_frame))
                switch_prob *= (1 - H_t)

        # 执行随机切换
        if self.random.random() < switch_prob:
            self.frame = "We" if self.frame == "I" else "I"
            self.time_in_frame = 0  # 重置时间

# ==========================================
# 3. Model 定义
# ==========================================
class CollectiveActionModel(mesa.Model):
    def __init__(self, N=100, r=0.3, K=1000,
                 temptation_ratio=1.5,
                 damage_ratio=0.5,
                 alpha_we=0.12,  # Identity utility bonus for We-frame
                 theta=0.05, lambda_We=1.8, gamma=0.08,
                 H_max=0.85, k_habit=0.05,
                 initial_we_ratio=0.3,
                 asymmetry_mode="asymmetric",  # "none" | "symmetric" | "asymmetric"
                 temporal_mode="bounded"):      # "none" | "unbounded" | "bounded"
        super().__init__()
        self.num_agents = N
        self.r = r
        self.K = K
        self.temptation_ratio = temptation_ratio  # I-frame收益倍数
        self.damage_ratio = damage_ratio          # I-frame造成的额外损害倍数
        self.alpha_we = alpha_we                  # We-frame身份认同效用
        self.theta = theta
        self.lambda_We_ratio = lambda_We
        self.lambda_I_ratio = 1.0
        self.gamma = gamma
        self.beta = 5.0  # Increased for sharper transitions

        # Bounded temporal model parameters
        self.H_max = H_max
        self.k_habit = k_habit

        # Mode configuration
        self.asymmetry_mode = asymmetry_mode
        self.temporal_mode = temporal_mode

        self.resource = K  # 初始资源
        self.total_harvest_this_step = 0
        self.total_damage_this_step = 0  # I-frame造成的额外损害

        # 初始化 Agents (Mesa 3.x: agents are auto-managed by Model)
        for i in range(self.num_agents):
            # 根据比例随机分配初始身份
            start_frame = "We" if self.random.random() < initial_we_ratio else "I"
            a = IdentityAgent(self, initial_frame=start_frame)  # Mesa 3.x: no unique_id needed

        self.datacollector = DataCollector(
            model_reporters={
                "Resource": "resource",
                "We_Count": lambda m: sum([1 for a in m.agents if a.frame == "We"]),
                "Avg_Time_In_Frame": lambda m: np.mean([a.time_in_frame for a in m.agents])
            }
        )

    def step(self):
        self.total_harvest_this_step = 0
        self.total_damage_this_step = 0
        self.datacollector.collect(self)
        self.agents.shuffle_do("step")  # Mesa 3.x: replace schedule.step()

        # 资源再生逻辑 (Logistic Growth)
        # R(t+1) = R(t) + r*R(1 - R/K) - Harvest - Damage
        # 其中 Damage 是 I-frame agents 造成的额外资源损害（过度开采、破坏生态等）
        regrowth = self.r * self.resource * (1 - self.resource / self.K)
        self.resource += regrowth
        self.resource -= self.total_harvest_this_step
        self.resource -= self.total_damage_this_step  # I-frame 造成的额外损害

        # 防止资源变成负数
        if self.resource < 0:
            self.resource = 0

# ==========================================
# 4. 实验与绘图 (生成论文所需的3张图)
# ==========================================

def run_threshold_experiment():
    """
    实验 1: Threshold Dynamics (Barrier 1)
    测试不同的 '潜在收益差' 下的切换概率
    """
    print("Running Experiment 1: Threshold Dynamics...")
    diffs = np.linspace(-1.0, 3.0, 100)
    theta = 0.5
    beta = 5.0
    
    probs = []
    for d in diffs:
        if d < theta:
            p = 0
        else:
            p = 1.0 / (1.0 + np.exp(-beta * (d - theta)))
        probs.append(p)
        
    plt.figure(figsize=(8, 5))
    plt.plot(diffs, probs, linewidth=3, color='#2c3e50')
    plt.axvline(x=theta, color='#e74c3c', linestyle='--', label=f'Threshold $\\theta={theta}$')
    plt.title("Hypothesis 1: Activation Threshold Dynamics", fontsize=14)
    plt.xlabel("Utility Differential ($\\Delta V$)", fontsize=12)
    plt.ylabel("Switching Probability", fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("fig1_threshold.png")
    plt.close()

def run_asymmetry_experiment():
    """
    实验 2: Asymmetric Switching Costs (Barrier 2)
    对比 We->I 和 I->We 的切换门槛
    """
    print("Running Experiment 2: Asymmetry Analysis...")
    diffs = np.linspace(0, 2.0, 100)
    theta = 0.5
    beta = 5.0
    lambda_we = 1.4
    
    prob_i_to_we = []
    prob_we_to_i = []
    
    for d in diffs:
        # I -> We (Standard Loss Aversion = 1.0)
        eff_d_1 = d / 1.0
        if eff_d_1 < theta:
            p1 = 0
        else:
            p1 = 1.0 / (1.0 + np.exp(-beta * (eff_d_1 - theta)))
        prob_i_to_we.append(p1)
        
        # We -> I (Higher Loss Aversion = 1.4)
        eff_d_2 = d / lambda_we
        if eff_d_2 < theta:
            p2 = 0
        else:
            p2 = 1.0 / (1.0 + np.exp(-beta * (eff_d_2 - theta)))
        prob_we_to_i.append(p2)

    plt.figure(figsize=(8, 5))
    plt.plot(diffs, prob_i_to_we, label="I $\\to$ We (Entry)", color='#27ae60', linewidth=3)
    plt.plot(diffs, prob_we_to_i, label="We $\\to$ I (Exit/Betrayal)", color='#c0392b', linewidth=3, linestyle='--')
    
    # 标注 Gap
    plt.annotate('Lock-in Gap', xy=(0.6, 0.1), xytext=(0.8, 0.3),
             arrowprops=dict(facecolor='black', shrink=0.05))
    
    plt.title("Hypothesis 2: Asymmetric Switching Costs", fontsize=14)
    plt.xlabel("Raw Payoff Advantage", fontsize=12)
    plt.ylabel("Switching Probability", fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("fig2_asymmetry.png")
    plt.close()

def run_temporal_experiment():
    """
    实验 3: Temporal Accumulation (Barrier 3)
    展示时间对切换概率的锁定效应
    """
    print("Running Experiment 3: Temporal Accumulation...")
    times = np.linspace(0, 50, 100)
    gamma = 0.08
    base_prob = 0.8 # 假设当前收益差很大，本来应该很想换
    
    probs = base_prob * np.exp(-gamma * times)
    
    plt.figure(figsize=(8, 5))
    plt.plot(times, probs, color='#8e44ad', linewidth=3)
    plt.fill_between(times, probs, color='#8e44ad', alpha=0.1)
    
    plt.title("Hypothesis 3: Temporal Accumulation (Identity Hardening)", fontsize=14)
    plt.xlabel("Time Invested in Current Frame ($t$)", fontsize=12)
    plt.ylabel("Switching Probability (given constant advantage)", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.savefig("fig3_temporal.png")
    plt.close()

def run_sensitivity_heatmap():
    """
    敏感性分析: 生成热力图
    X轴: Initial We Ratio (初始 We 比例)
    Y轴: theta (激活阈值)
    颜色: Final Resource Level 和 Final We Ratio
    """
    print("\n=== Running Sensitivity Analysis: Heatmap ===")

    # 参数网格
    initial_we_ratios = np.linspace(0.0, 1.0, 15)
    thetas = np.linspace(0.1, 1.0, 15)

    final_resources = np.zeros((len(thetas), len(initial_we_ratios)))
    final_we_counts = np.zeros((len(thetas), len(initial_we_ratios)))

    total_runs = len(thetas) * len(initial_we_ratios)
    run_count = 0

    for i, theta in enumerate(thetas):
        for j, init_we in enumerate(initial_we_ratios):
            run_count += 1
            print(f"Progress: {run_count}/{total_runs} (theta={theta:.2f}, init_we={init_we:.2f})", end='\r')

            # 运行模拟
            model = CollectiveActionModel(
                N=100,
                initial_we_ratio=init_we,
                theta=theta,
                lambda_We=1.4,  # 固定其他参数
                gamma=0.08
            )

            for _ in range(200):
                model.step()

            df = model.datacollector.get_model_vars_dataframe()
            final_resources[i, j] = df.iloc[-1]["Resource"]
            final_we_counts[i, j] = df.iloc[-1]["We_Count"]

    print("\n")

    # 绘制两张热力图
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 热力图1: Final Resource Level
    im1 = axes[0].imshow(final_resources, cmap='RdYlGn', aspect='auto', origin='lower',
                         extent=[0, 1, thetas[0], thetas[-1]])
    axes[0].set_xlabel('Initial We-frame Ratio', fontsize=12)
    axes[0].set_ylabel('Activation Threshold (θ)', fontsize=12)
    axes[0].set_title('Final Resource Level (Sustainability)', fontsize=14)
    plt.colorbar(im1, ax=axes[0], label='Resource')

    # 热力图2: Final We Count
    im2 = axes[1].imshow(final_we_counts, cmap='viridis', aspect='auto', origin='lower',
                         extent=[0, 1, thetas[0], thetas[-1]])
    axes[1].set_xlabel('Initial We-frame Ratio', fontsize=12)
    axes[1].set_ylabel('Activation Threshold (θ)', fontsize=12)
    axes[1].set_title('Final We-frame Agent Count', fontsize=14)
    plt.colorbar(im2, ax=axes[1], label='We-Agents')

    plt.tight_layout()
    plt.savefig("fig5_sensitivity_heatmap.png", dpi=150)
    plt.close()
    print("[OK] Heatmap saved: fig5_sensitivity_heatmap.png")


def run_hysteresis_analysis():
    """
    滞后回环分析 (Hysteresis Loop) - 修正版
    展示真正的路径依赖性：
    - 从全I状态（悲观）逐渐增加对We的激励 (Ascending)
    - 从全We状态（乐观）逐渐减少对We的激励 (Descending)
    关键：同样的激励水平，不同的历史会导致不同的结局
    """
    print("\n=== Running Hysteresis Loop Analysis ===")

    # X轴：外部激励偏置 (incentive bias for We-frame)
    # 正值=有利于合作，负值=不利于合作
    incentive_biases = np.linspace(-0.3, 0.3, 25)

    # Path 1: Ascending (从全I开始，逐渐增加激励)
    final_we_ascending = []
    for bias in incentive_biases:
        model = CollectiveActionModel(N=100, initial_we_ratio=0.0,  # 从全I开始
                                       theta=0.5 - bias,  # 降低阈值 = 增加激励
                                       lambda_We=1.4, gamma=0.08)
        for _ in range(150):
            model.step()
        df = model.datacollector.get_model_vars_dataframe()
        final_we_ascending.append(df.iloc[-1]["We_Count"])

    # Path 2: Descending (从全We开始，逐渐减少激励)
    final_we_descending = []
    for bias in reversed(incentive_biases):
        model = CollectiveActionModel(N=100, initial_we_ratio=1.0,  # 从全We开始
                                       theta=0.5 - bias,  # 提高阈值 = 减少激励
                                       lambda_We=1.4, gamma=0.08)
        for _ in range(150):
            model.step()
        df = model.datacollector.get_model_vars_dataframe()
        final_we_descending.append(df.iloc[-1]["We_Count"])

    final_we_descending = list(reversed(final_we_descending))

    # 绘制滞后回环图
    plt.figure(figsize=(10, 6))
    plt.plot(incentive_biases, final_we_ascending, 'o-', color='#27ae60',
             linewidth=2.5, markersize=7, label='Ascending: Starting from All-I', alpha=0.8)
    plt.plot(incentive_biases, final_we_descending, 's--', color='#c0392b',
             linewidth=2.5, markersize=7, label='Descending: Starting from All-We', alpha=0.8)

    # 标注滞后区域
    plt.fill_between(incentive_biases, final_we_ascending, final_we_descending,
                     where=(np.array(final_we_ascending) < np.array(final_we_descending)),
                     alpha=0.25, color='orange', label='Hysteresis Zone')

    # 添加关键标注
    plt.axvline(x=0, color='gray', linestyle=':', linewidth=1.5, alpha=0.5, label='Neutral Incentive')
    plt.axhline(y=50, color='gray', linestyle=':', linewidth=1.5, alpha=0.3)

    plt.xlabel('External Incentive Bias for We-frame\n(Negative = I favored, Positive = We favored)', fontsize=12)
    plt.ylabel('Final We-frame Agent Count', fontsize=12)
    plt.title('Hysteresis Loop: Path Dependency & Memory Effects', fontsize=14, fontweight='bold')
    plt.legend(loc='upper left', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.ylim([-5, 105])
    plt.tight_layout()
    plt.savefig("fig6_hysteresis_loop.png", dpi=150)
    plt.close()
    print("[OK] Hysteresis analysis saved: fig6_hysteresis_loop.png")


def run_early_intervention_analysis():
    """
    早期干预的决定性 (Criticality of Early Intervention)
    测试: 在不同时间点引入激励的效果
    """
    print("\n=== Running Early Intervention Analysis ===")

    intervention_times = [0, 10, 20, 50, 100, 150]
    colors = plt.cm.coolwarm(np.linspace(0, 1, len(intervention_times)))

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    for idx, t_intervene in enumerate(intervention_times):
        # 初始: 全部是 I-frame (最糟糕的情况)
        model = CollectiveActionModel(N=100, initial_we_ratio=0.0,
                                       theta=0.5, lambda_We=1.4, gamma=0.08)

        we_counts = []
        resource_levels = []

        for t in range(200):
            model.step()
            df = model.datacollector.get_model_vars_dataframe()
            we_counts.append(df.iloc[-1]["We_Count"])
            resource_levels.append(df.iloc[-1]["Resource"])

            # 在特定时间点注入"干预": 强制转换 30% 的 I-agents 为 We-agents
            if t == t_intervene:
                i_agents = [a for a in model.agents if a.frame == "I"]
                n_convert = int(len(i_agents) * 0.3)
                for agent in i_agents[:n_convert]:
                    agent.frame = "We"
                    agent.time_in_frame = 0  # 重置时间

        # 绘制子图
        ax = axes[idx]
        ax2 = ax.twinx()

        line1 = ax.plot(we_counts, color='#2980b9', linewidth=2, label='We-Agents')
        line2 = ax2.plot(resource_levels, color='#27ae60', linewidth=2,
                        linestyle='--', label='Resource')

        ax.axvline(x=t_intervene, color='red', linestyle=':', linewidth=2, alpha=0.7)
        ax.text(t_intervene + 5, 50, f'Intervene\nat t={t_intervene}',
               color='red', fontsize=9)

        ax.set_xlabel('Time Step', fontsize=10)
        ax.set_ylabel('We-Agent Count', fontsize=10, color='#2980b9')
        ax2.set_ylabel('Resource Level', fontsize=10, color='#27ae60')
        ax.set_title(f'Intervention at t={t_intervene}', fontsize=12)
        ax.tick_params(axis='y', labelcolor='#2980b9')
        ax2.tick_params(axis='y', labelcolor='#27ae60')
        ax.grid(True, alpha=0.3)

        # 只在第一个子图添加图例
        if idx == 0:
            lines = line1 + line2
            labels = [l.get_label() for l in lines]
            ax.legend(lines, labels, loc='upper left')

    plt.tight_layout()
    plt.savefig("fig7_early_intervention.png", dpi=150)
    plt.close()
    print("[OK] Early intervention analysis saved: fig7_early_intervention.png")


def run_lambda_sensitivity():
    """
    Lambda_We 敏感性分析: 测试不对称系数的影响
    """
    print("\n=== Running Lambda_We Sensitivity Analysis ===")

    lambda_values = np.linspace(1.0, 2.5, 8)

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes = axes.flatten()

    for idx, lambda_we in enumerate(lambda_values):
        model = CollectiveActionModel(N=100, initial_we_ratio=0.3,
                                       theta=0.5, lambda_We=lambda_we, gamma=0.08)

        we_counts = []
        for _ in range(200):
            model.step()
            df = model.datacollector.get_model_vars_dataframe()
            we_counts.append(df.iloc[-1]["We_Count"])

        ax = axes[idx]
        ax.plot(we_counts, color='#8e44ad', linewidth=2)
        ax.set_xlabel('Time', fontsize=9)
        ax.set_ylabel('We-Agent Count', fontsize=9)
        ax.set_title(f'λ_We = {lambda_we:.2f}', fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 100])

    plt.suptitle('Effect of Asymmetry Coefficient (λ_We) on Cooperation Stability',
                fontsize=14, y=1.00)
    plt.tight_layout()
    plt.savefig("fig8_lambda_sensitivity.png", dpi=150)
    plt.close()
    print("[OK] Lambda sensitivity analysis saved: fig8_lambda_sensitivity.png")


def run_gamma_sensitivity():
    """
    Gamma 敏感性分析: 测试时间衰减率的影响
    """
    print("\n=== Running Gamma Sensitivity Analysis ===")

    gamma_values = [0.0, 0.02, 0.05, 0.08, 0.12, 0.15, 0.18, 0.20]

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes = axes.flatten()

    for idx, gamma in enumerate(gamma_values):
        model = CollectiveActionModel(N=100, initial_we_ratio=0.5,
                                       theta=0.5, lambda_We=1.4, gamma=gamma)

        we_counts = []
        for _ in range(200):
            model.step()
            df = model.datacollector.get_model_vars_dataframe()
            we_counts.append(df.iloc[-1]["We_Count"])

        ax = axes[idx]
        ax.plot(we_counts, color='#e74c3c', linewidth=2)
        ax.set_xlabel('Time', fontsize=9)
        ax.set_ylabel('We-Agent Count', fontsize=9)
        ax.set_title(f'γ = {gamma:.2f}', fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 100])

    plt.suptitle('Effect of Temporal Accumulation (γ) on Identity Lock-in',
                fontsize=14, y=1.00)
    plt.tight_layout()
    plt.savefig("fig9_gamma_sensitivity.png", dpi=150)
    plt.close()
    print("[OK] Gamma sensitivity analysis saved: fig9_gamma_sensitivity.png")


# ==========================================
# 5. 消融实验 (Ablation Study)
# ==========================================

# 定义7个模型变体
# 新设计: theta=0.05, alpha_we=0.08 实现各barrier的可区分效果
#
# 效用差分析 (alpha_we=0.08, θ=0.05):
#   - Net ΔU (We→I) = 0.14 - 0.08 = 0.064
#   - λ=1.0: eff=0.064 > θ=0.05 → CAN switch (但有门槛)
#   - λ=1.4: eff=0.046 < θ=0.05 → BLOCKED by asymmetry
#   - λ=1.8: eff=0.036 < θ=0.05 → BLOCKED by strong asymmetry
#   - Temporal: 进一步降低切换概率
ABLATION_VARIANTS = {
    "Baseline": {"theta": 0.0, "asymmetry_mode": "none", "temporal_mode": "none", "alpha_we": 0.0, "lambda_We": 1.0},
    "M1": {"theta": 0.05, "asymmetry_mode": "none", "temporal_mode": "none", "alpha_we": 0.08, "lambda_We": 1.0},
    "M2": {"theta": 0.05, "asymmetry_mode": "symmetric", "temporal_mode": "none", "alpha_we": 0.08, "lambda_We": 1.4},
    "M3": {"theta": 0.05, "asymmetry_mode": "asymmetric", "temporal_mode": "none", "alpha_we": 0.08, "lambda_We": 1.8},
    "M4a": {"theta": 0.05, "asymmetry_mode": "none", "temporal_mode": "unbounded", "alpha_we": 0.08, "lambda_We": 1.0},
    "M4b": {"theta": 0.05, "asymmetry_mode": "none", "temporal_mode": "bounded", "alpha_we": 0.08, "lambda_We": 1.0},
    "Full": {"theta": 0.05, "asymmetry_mode": "asymmetric", "temporal_mode": "bounded", "alpha_we": 0.08, "lambda_We": 1.8},
}


def run_single_simulation(variant_config, initial_we_ratio=0.3, steps=200, seed=None):
    """运行单次模拟并返回结果"""
    model = CollectiveActionModel(
        N=100,
        initial_we_ratio=initial_we_ratio,
        **variant_config
    )
    if seed is not None:
        model.random.seed(seed)

    for _ in range(steps):
        model.step()

    df = model.datacollector.get_model_vars_dataframe()
    return {
        "final_we_ratio": df.iloc[-1]["We_Count"] / 100.0,
        "final_resource": df.iloc[-1]["Resource"],
        "trajectory": df
    }


def calculate_critical_mass(variant_config, n_runs=20, steps=200, success_threshold=0.4):
    """
    计算建立合作所需的最小初始We比例 (critical mass)
    扫描initial_we_ratio从0.1到0.9，找到成功率>50%的阈值
    成功定义: 最终We-ratio > success_threshold (降低到0.4以更好区分变体)
    """
    initial_ratios = np.linspace(0.1, 0.9, 17)
    success_rates = []

    for init_ratio in initial_ratios:
        successes = 0
        for run in range(n_runs):
            result = run_single_simulation(variant_config, initial_we_ratio=init_ratio, seed=run)
            # 成功: 最终We-ratio高于初始值的阈值比例
            if result["final_we_ratio"] > success_threshold:
                successes += 1
        success_rates.append(successes / n_runs)

    # 找到成功率首次超过50%的阈值
    critical_mass = None
    for i, rate in enumerate(success_rates):
        if rate >= 0.5:
            critical_mass = initial_ratios[i]
            break

    # 如果没有找到，返回最大值
    if critical_mass is None:
        critical_mass = 1.0

    return initial_ratios, success_rates, critical_mass


def calculate_hysteresis_area(variant_config, n_points=25, steps=150, n_runs=5):
    """
    计算滞后回环面积 (改用initial_we_ratio扫描，固定theta)
    比较：从低到高扫描 vs 从高到低扫描的最终状态差异
    返回: (initial_ratios, ascending_curve, descending_curve, area)
    """
    initial_ratios = np.linspace(0.05, 0.95, n_points)

    # Path 1: Ascending (从低We比例逐步增加)
    final_we_ascending = []
    for init_ratio in initial_ratios:
        we_counts = []
        for run in range(n_runs):
            model = CollectiveActionModel(N=100, initial_we_ratio=init_ratio, **variant_config)
            model.random.seed(run)
            for _ in range(steps):
                model.step()
            df = model.datacollector.get_model_vars_dataframe()
            we_counts.append(df.iloc[-1]["We_Count"])
        final_we_ascending.append(np.mean(we_counts))

    # Path 2: Descending (从高We比例逐步减少)
    final_we_descending = []
    for init_ratio in reversed(initial_ratios):
        we_counts = []
        for run in range(n_runs):
            model = CollectiveActionModel(N=100, initial_we_ratio=init_ratio, **variant_config)
            model.random.seed(run + 100)  # 不同的随机种子
            for _ in range(steps):
                model.step()
            df = model.datacollector.get_model_vars_dataframe()
            we_counts.append(df.iloc[-1]["We_Count"])
        final_we_descending.append(np.mean(we_counts))

    final_we_descending = list(reversed(final_we_descending))

    # 计算滞后面积 (使用梯形积分)
    area = np.trapezoid(np.abs(np.array(final_we_descending) - np.array(final_we_ascending)),
                        initial_ratios)

    return initial_ratios, final_we_ascending, final_we_descending, area


def calculate_intervention_success(variant_config, intervention_time, n_runs=30, steps=200,
                                    intervention_strength=0.4, success_threshold=0.6):
    """
    计算特定干预时间点的成功率
    成功定义: 最终 We-ratio > success_threshold (默认0.6)
    干预强度: intervention_strength (默认40%)
    """
    successes = 0
    for run in range(n_runs):
        model = CollectiveActionModel(N=100, initial_we_ratio=0.0, **variant_config)
        model.random.seed(run)

        for t in range(steps):
            model.step()
            # 在特定时间点注入干预: 强制转换 intervention_strength% 的 I-agents 为 We-agents
            if t == intervention_time:
                i_agents = [a for a in model.agents if a.frame == "I"]
                n_convert = int(len(i_agents) * intervention_strength)
                for agent in list(i_agents)[:n_convert]:
                    agent.frame = "We"
                    agent.time_in_frame = 0

        df = model.datacollector.get_model_vars_dataframe()
        if df.iloc[-1]["We_Count"] / 100.0 > success_threshold:
            successes += 1

    return successes / n_runs


def run_ablation_study(n_runs=50):
    """
    运行完整的消融实验
    返回: 包含所有指标的 DataFrame
    """
    print("\n" + "=" * 60)
    print("ABLATION STUDY - 7 MODEL VARIANTS (REVISED)")
    print("=" * 60)

    results = []

    for variant_name, config in ABLATION_VARIANTS.items():
        print(f"\n[{variant_name}] Running {n_runs} simulations...")

        we_ratios = []
        resources = []

        for run in range(n_runs):
            if run % 10 == 0:
                print(f"  Progress: {run}/{n_runs}", end='\r')

            result = run_single_simulation(config, initial_we_ratio=0.3, seed=run)
            we_ratios.append(result["final_we_ratio"])
            resources.append(result["final_resource"])

        # 基础指标
        variant_result = {
            "variant": variant_name,
            "theta": config["theta"],
            "asymmetry_mode": config["asymmetry_mode"],
            "temporal_mode": config["temporal_mode"],
            "final_we_ratio_mean": np.mean(we_ratios),
            "final_we_ratio_std": np.std(we_ratios),
            "final_resource_mean": np.mean(resources),
            "final_resource_std": np.std(resources),
            "critical_mass": None,
            "hysteresis_area": None,
            "intervention_success_t0": None,
            "intervention_success_t5": None,
            "intervention_success_t10": None,
            "intervention_success_t20": None,
            "intervention_success_t50": None,
        }

        # 计算 critical_mass (所有变体)
        print(f"  Calculating critical mass...")
        _, _, critical_mass = calculate_critical_mass(config, n_runs=15)
        variant_result["critical_mass"] = critical_mass

        # 计算 hysteresis (仅对 M2, M3, Full)
        if variant_name in ["M2", "M3", "Full"]:
            print(f"  Calculating hysteresis area...")
            _, _, _, area = calculate_hysteresis_area(config, n_runs=3)
            variant_result["hysteresis_area"] = area

        # 计算干预成功率 (仅对 M4a, M4b, Full) - 更早的时间点
        if variant_name in ["M4a", "M4b", "Full"]:
            print(f"  Calculating intervention success rates...")
            variant_result["intervention_success_t0"] = calculate_intervention_success(config, 0)
            variant_result["intervention_success_t5"] = calculate_intervention_success(config, 5)
            variant_result["intervention_success_t10"] = calculate_intervention_success(config, 10)
            variant_result["intervention_success_t20"] = calculate_intervention_success(config, 20)
            variant_result["intervention_success_t50"] = calculate_intervention_success(config, 50)

        results.append(variant_result)
        print(f"  Done: We-ratio={variant_result['final_we_ratio_mean']:.3f}±{variant_result['final_we_ratio_std']:.3f}, Critical Mass={variant_result['critical_mass']:.3f}")

    # 转换为 DataFrame 并保存
    df_results = pd.DataFrame(results)
    df_results.to_csv("ablation_results.csv", index=False)
    print(f"\n[OK] Results saved to ablation_results.csv")

    return df_results


def plot_ablation_comparison(df_results):
    """
    生成 fig10: 7个变体的柱状图比较 (包含critical_mass)
    """
    print("\n[Plotting] fig10_ablation_comparison.png...")

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    variants = df_results["variant"].tolist()
    x = np.arange(len(variants))
    width = 0.6

    # 左图: Final We-ratio
    ax1 = axes[0]
    bars1 = ax1.bar(x, df_results["final_we_ratio_mean"], width,
                    yerr=df_results["final_we_ratio_std"],
                    capsize=4, color='#3498db', edgecolor='black', alpha=0.8)
    ax1.set_xlabel('Model Variant', fontsize=12)
    ax1.set_ylabel('Final We-frame Ratio', fontsize=12)
    ax1.set_title('(a) Cooperation Level\n(init_we=0.3)', fontsize=13, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(variants, rotation=45, ha='right')
    ax1.set_ylim([0, 1])
    ax1.axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='50% threshold')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')

    # 中图: Critical Mass (越低越好)
    ax2 = axes[1]
    critical_masses = df_results["critical_mass"].tolist()
    colors = ['#e74c3c' if cm >= 0.4 else '#f39c12' if cm >= 0.25 else '#27ae60' for cm in critical_masses]
    bars2 = ax2.bar(x, critical_masses, width, color=colors, edgecolor='black', alpha=0.8)
    ax2.set_xlabel('Model Variant', fontsize=12)
    ax2.set_ylabel('Critical Mass (Lower = Better)', fontsize=12)
    ax2.set_title('(b) Min Initial We-Ratio for Cooperation', fontsize=13, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(variants, rotation=45, ha='right')
    ax2.set_ylim([0, 0.55])
    ax2.axhline(y=0.3, color='blue', linestyle='--', alpha=0.5, label='Default init_we=0.3')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')

    # 右图: Final Resource
    ax3 = axes[2]
    bars3 = ax3.bar(x, df_results["final_resource_mean"], width,
                    yerr=df_results["final_resource_std"],
                    capsize=4, color='#27ae60', edgecolor='black', alpha=0.8)
    ax3.set_xlabel('Model Variant', fontsize=12)
    ax3.set_ylabel('Final Resource Level', fontsize=12)
    ax3.set_title('(c) Sustainability', fontsize=13, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(variants, rotation=45, ha='right')
    ax3.axhline(y=1000, color='red', linestyle='--', alpha=0.5, label='Max capacity')
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig("fig10_ablation_comparison.png", dpi=150)
    plt.close()
    print("[OK] fig10_ablation_comparison.png saved")


def plot_hysteresis_comparison():
    """
    生成 fig11: M2 vs M3 vs Full 的 hysteresis 曲线比较
    使用initial_we_ratio扫描（固定theta）
    """
    print("\n[Plotting] fig11_hysteresis_comparison.png...")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    variants_to_plot = ["M2", "M3", "Full"]
    colors_asc = ['#27ae60', '#2980b9', '#8e44ad']
    colors_desc = ['#c0392b', '#e67e22', '#c0392b']

    for idx, variant_name in enumerate(variants_to_plot):
        print(f"  [{variant_name}] Calculating hysteresis...")
        config = ABLATION_VARIANTS[variant_name]
        init_ratios, asc, desc, area = calculate_hysteresis_area(config, n_runs=3)

        ax = axes[idx]
        ax.plot(init_ratios, asc, 'o-', color=colors_asc[idx], linewidth=2,
                markersize=5, label='Low→High Scan', alpha=0.8)
        ax.plot(init_ratios, desc, 's--', color=colors_desc[idx], linewidth=2,
                markersize=5, label='High→Low Scan', alpha=0.8)
        ax.fill_between(init_ratios, asc, desc,
                        where=(np.array(asc) != np.array(desc)),
                        alpha=0.2, color='orange', label='Path Difference')

        ax.set_xlabel('Initial We-Ratio', fontsize=11)
        ax.set_ylabel('Final We-Agent Count', fontsize=11)
        ax.set_title(f'{variant_name} ({config["asymmetry_mode"]})\nArea = {area:.1f}',
                     fontsize=12, fontweight='bold')
        ax.legend(loc='upper left', fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_ylim([-5, 105])
        ax.set_xlim([0, 1])

    plt.suptitle('Path Dependency: Initial Condition Sensitivity',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig("fig11_hysteresis_comparison.png", dpi=150)
    plt.close()
    print("[OK] fig11_hysteresis_comparison.png saved")


def plot_intervention_window_comparison():
    """
    生成 fig12: M4a vs M4b vs Full 的干预成功率曲线
    使用40%干预强度，0.6成功阈值，更早的时间点
    """
    print("\n[Plotting] fig12_window_comparison.png...")

    variants_to_plot = ["M4a", "M4b", "Full"]
    intervention_times = [0, 2, 5, 10, 15, 20, 30, 50]

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#e74c3c', '#3498db', '#2ecc71']
    markers = ['o', 's', '^']
    linestyles = ['-', '--', '-']

    for idx, variant_name in enumerate(variants_to_plot):
        config = ABLATION_VARIANTS[variant_name]
        success_rates = []

        print(f"  [{variant_name}] Calculating intervention success rates...")
        for t in intervention_times:
            rate = calculate_intervention_success(config, t, n_runs=30,
                                                   intervention_strength=0.4,
                                                   success_threshold=0.6)
            success_rates.append(rate)

        ax.plot(intervention_times, success_rates, f'{markers[idx]}{linestyles[idx]}',
                color=colors[idx], linewidth=2.5, markersize=8,
                label=f'{variant_name} ({config["temporal_mode"]})', alpha=0.85)

    ax.set_xlabel('Intervention Time (steps)', fontsize=12)
    ax.set_ylabel('Intervention Success Rate', fontsize=12)
    ax.set_title('Critical Window for Early Intervention\n(40% conversion, Success = Final We-ratio > 60%)',
                 fontsize=13, fontweight='bold')
    ax.legend(loc='upper right', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.05])
    ax.set_xlim([-2, 55])

    # 标注关键区域
    ax.axvspan(0, 15, alpha=0.1, color='green')
    ax.annotate('Critical Window', xy=(5, 0.95), fontsize=10,
                color='darkgreen', fontweight='bold')

    # 添加说明
    ax.axhline(y=0.5, color='gray', linestyle=':', alpha=0.5)
    ax.text(45, 0.52, '50% success', fontsize=9, color='gray')

    plt.tight_layout()
    plt.savefig("fig12_window_comparison.png", dpi=150)
    plt.close()
    print("[OK] fig12_window_comparison.png saved")


def plot_trajectory_comparison():
    """
    生成 fig13: 动态轨迹对比图
    对每个变体绘制10条随机轨迹，展示We-count随时间的变化
    """
    print("\n[Plotting] fig13_trajectory_comparison.png...")

    n_trajectories = 10
    steps = 200

    # 选择关键变体进行对比
    variants_to_plot = ["Baseline", "M1", "M3", "M4b", "Full"]

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    colors = plt.cm.viridis(np.linspace(0.2, 0.8, n_trajectories))

    for idx, variant_name in enumerate(variants_to_plot):
        if idx >= len(axes):
            break

        print(f"  [{variant_name}] Generating trajectories...")
        config = ABLATION_VARIANTS[variant_name]
        ax = axes[idx]

        for traj in range(n_trajectories):
            result = run_single_simulation(config, initial_we_ratio=0.3,
                                           steps=steps, seed=traj)
            trajectory = result["trajectory"]
            we_counts = trajectory["We_Count"].values

            ax.plot(range(len(we_counts)), we_counts, color=colors[traj],
                    alpha=0.6, linewidth=1.5)

        # 添加均值线
        mean_trajectory = []
        for t in range(steps):
            we_at_t = []
            for traj in range(n_trajectories):
                result = run_single_simulation(config, initial_we_ratio=0.3,
                                               steps=t+1, seed=traj)
                we_at_t.append(result["trajectory"].iloc[-1]["We_Count"])
            mean_trajectory.append(np.mean(we_at_t))

        ax.plot(range(len(mean_trajectory)), mean_trajectory, 'k-',
                linewidth=3, alpha=0.8, label='Mean')

        ax.set_xlabel('Time Step', fontsize=11)
        ax.set_ylabel('We-Agent Count', fontsize=11)
        ax.set_title(f'{variant_name}\n(θ={config["theta"]}, asym={config["asymmetry_mode"]}, temp={config["temporal_mode"]})',
                     fontsize=11, fontweight='bold')
        ax.set_ylim([0, 100])
        ax.set_xlim([0, steps])
        ax.axhline(y=50, color='red', linestyle='--', alpha=0.3)
        ax.axhline(y=30, color='blue', linestyle=':', alpha=0.3, label='Initial (30)')
        ax.grid(True, alpha=0.2)
        ax.legend(loc='upper right', fontsize=8)

    # 隐藏多余的子图
    if len(variants_to_plot) < len(axes):
        for idx in range(len(variants_to_plot), len(axes)):
            axes[idx].axis('off')

    plt.suptitle('Dynamic Trajectories: We-Agent Count Over Time (10 runs each, init_we=0.3)',
                 fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig("fig13_trajectory_comparison.png", dpi=150)
    plt.close()
    print("[OK] fig13_trajectory_comparison.png saved")


def plot_trajectory_comparison_fast():
    """
    生成 fig13: 动态轨迹对比图 (优化版本，直接存储完整轨迹)
    """
    print("\n[Plotting] fig13_trajectory_comparison.png...")

    n_trajectories = 10
    steps = 200

    variants_to_plot = ["Baseline", "M1", "M3", "M4b", "Full"]

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    colors = plt.cm.tab10(np.linspace(0, 1, n_trajectories))

    for idx, variant_name in enumerate(variants_to_plot):
        if idx >= len(axes):
            break

        print(f"  [{variant_name}] Generating trajectories...")
        config = ABLATION_VARIANTS[variant_name]
        ax = axes[idx]

        all_trajectories = []

        for traj in range(n_trajectories):
            model = CollectiveActionModel(N=100, initial_we_ratio=0.3, **config)
            model.random.seed(traj)

            we_counts = []
            for t in range(steps):
                model.step()
                df = model.datacollector.get_model_vars_dataframe()
                we_counts.append(df.iloc[-1]["We_Count"])

            all_trajectories.append(we_counts)
            ax.plot(range(steps), we_counts, color=colors[traj],
                    alpha=0.5, linewidth=1.2)

        # 计算并绘制均值和标准差
        all_trajectories = np.array(all_trajectories)
        mean_traj = np.mean(all_trajectories, axis=0)
        std_traj = np.std(all_trajectories, axis=0)

        ax.plot(range(steps), mean_traj, 'k-', linewidth=2.5, label='Mean')
        ax.fill_between(range(steps), mean_traj - std_traj, mean_traj + std_traj,
                        color='gray', alpha=0.2, label='±1 SD')

        ax.set_xlabel('Time Step', fontsize=11)
        ax.set_ylabel('We-Agent Count', fontsize=11)
        ax.set_title(f'{variant_name}\n(asym={config["asymmetry_mode"]}, temp={config["temporal_mode"]})',
                     fontsize=11, fontweight='bold')
        ax.set_ylim([0, 100])
        ax.set_xlim([0, steps])
        ax.axhline(y=50, color='red', linestyle='--', alpha=0.4, label='50%')
        ax.axhline(y=30, color='blue', linestyle=':', alpha=0.4, label='Initial')
        ax.grid(True, alpha=0.2)
        ax.legend(loc='best', fontsize=8)

    # 隐藏多余的子图
    for idx in range(len(variants_to_plot), len(axes)):
        axes[idx].axis('off')

    plt.suptitle('Dynamic Trajectories: We-Agent Count Over Time\n(10 runs each, init_we=0.3)',
                 fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig("fig13_trajectory_comparison.png", dpi=150)
    plt.close()
    print("[OK] fig13_trajectory_comparison.png saved")


def run_full_ablation_analysis():
    """运行完整的消融分析流程"""
    # 1. 运行消融实验
    df_results = run_ablation_study(n_runs=50)

    # 2. 生成图表
    plot_ablation_comparison(df_results)
    plot_hysteresis_comparison()
    plot_intervention_window_comparison()
    plot_trajectory_comparison_fast()  # 使用优化版本

    print("\n" + "=" * 60)
    print("[ABLATION STUDY COMPLETE]")
    print("=" * 60)
    print("\nGenerated Files:")
    print("  - ablation_results.csv")
    print("  - fig10_ablation_comparison.png")
    print("  - fig11_hysteresis_comparison.png")
    print("  - fig12_window_comparison.png")
    print("  - fig13_trajectory_comparison.png")
    print("=" * 60)

    return df_results


if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("TRIPLE BARRIER MODEL - COMPREHENSIVE ANALYSIS")
    print("=" * 60)

    # 检查命令行参数
    run_ablation_only = "--ablation" in sys.argv
    skip_ablation = "--no-ablation" in sys.argv

    if not run_ablation_only:
        # Part 1: 基础理论图 (原有的)
        print("\n[Part 1] Generating Theoretical Foundation Figures...")
        run_threshold_experiment()
        run_asymmetry_experiment()
        run_temporal_experiment()

        # Part 2: 敏感性分析 (新增)
        print("\n[Part 2] Running Sensitivity Analysis...")
        run_sensitivity_heatmap()
        run_hysteresis_analysis()
        run_early_intervention_analysis()
        run_lambda_sensitivity()
        run_gamma_sensitivity()

        # Part 3: 基准模拟 (原有的)
        print("\n[Part 3] Running Baseline ABM Simulation...")
        model = CollectiveActionModel(N=100, initial_we_ratio=0.5)
        for i in range(200):
            model.step()

        df = model.datacollector.get_model_vars_dataframe()
        final_we = df.iloc[-1]["We_Count"]
        final_res = df.iloc[-1]["Resource"]
        print(f"Simulation Complete. Final We-Agents: {final_we}%, Final Resource: {final_res:.2f}")

        # 绘制资源随时间变化
        plt.figure(figsize=(10, 4))
        plt.plot(df["Resource"], label="Resource Level", linewidth=2)
        plt.axhline(y=1000, color='r', linestyle='--', alpha=0.5, label="Max Capacity")
        plt.title("Resource Dynamics over Time (Baseline)", fontsize=14)
        plt.xlabel("Time Step", fontsize=12)
        plt.ylabel("Resource Level", fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig("fig4_resource_dynamics.png", dpi=150)
        plt.close()

    # Part 4: 消融实验
    if not skip_ablation:
        print("\n[Part 4] Running Ablation Study...")
        run_full_ablation_analysis()

    print("\n" + "=" * 60)
    print("[SUCCESS] ALL FIGURES GENERATED SUCCESSFULLY!")
    print("=" * 60)
    print("\nGenerated Files:")
    if not run_ablation_only:
        print("  [Theory]")
        print("    - fig1_threshold.png")
        print("    - fig2_asymmetry.png")
        print("    - fig3_temporal.png")
        print("  [Sensitivity Analysis]")
        print("    - fig5_sensitivity_heatmap.png")
        print("    - fig6_hysteresis_loop.png")
        print("    - fig7_early_intervention.png")
        print("    - fig8_lambda_sensitivity.png")
        print("    - fig9_gamma_sensitivity.png")
        print("  [Baseline]")
        print("    - fig4_resource_dynamics.png")
    if not skip_ablation:
        print("  [Ablation Study]")
        print("    - ablation_results.csv")
        print("    - fig10_ablation_comparison.png")
        print("    - fig11_hysteresis_comparison.png")
        print("    - fig12_window_comparison.png")
        print("    - fig13_trajectory_comparison.png")
    print("=" * 60)
    print("\nUsage:")
    print("  python simulation.py              # Run everything")
    print("  python simulation.py --ablation   # Run ablation study only")
    print("  python simulation.py --no-ablation # Skip ablation study")
    print("=" * 60)