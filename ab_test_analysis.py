# -*- coding: utf-8 -*-
"""
A/B测试分析：优惠券策略效果评估
===========================================
场景：
  公司做了两种优惠券策略，想对比哪个效果更好：
  - A组（对照组）：满减券（如满150减20）
  - B组（实验组）：折扣券（如直接打85折）

问题：
  1. B组的核销率是否比A组高？
  2. 这个差异是不是偶然的？（统计检验）
  3. 多核销带来的收入，能不能覆盖多发的券成本？（业务决策）

你不需要懂统计公式，我会用"比喻+代码"解释每一步。
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import warnings
warnings.filterwarnings('ignore')

matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

DATA_DIR = r'C:\Users\Administrator\Desktop\O2O优惠券使用预测'

print("=" * 60)
print("A/B测试分析：满减券 vs 折扣券")
print("=" * 60)

# ============ 第1步：加载数据，模拟A/B分组 ============
print("\n【第1步】加载数据并模拟A/B分组")
print("-" * 40)

# 加载你的数据
offline_train = pd.read_csv(f'{DATA_DIR}/offline_train.csv')

# 只保留有券的记录
df = offline_train[offline_train['Coupon_id'].notna()].copy()

# 构造标签：有消费日期 = 核销了（1），没有 = 没核销（0）
df['label'] = np.where(df['Date'].notna(), 1, 0)

# 判断券类型：有冒号 = 满减券，纯数字 = 折扣券
df['coupon_type'] = df['Discount_rate'].apply(
    lambda x: '满减券' if ':' in str(x) else '折扣券'
)

# 这就是我们的 A/B 分组
# A组 = 满减券，B组 = 折扣券
group_a = df[df['coupon_type'] == '满减券']
group_b = df[df['coupon_type'] == '折扣券']

a_total = len(group_a)
b_total = len(group_b)
a_used = group_a['label'].sum()
b_used = group_b['label'].sum()
a_rate = a_used / a_total * 100
b_rate = b_used / b_total * 100

print(f"A组（满减券）: {a_total:,} 条记录, 核销 {a_used:,} 张, 核销率 {a_rate:.2f}%")
print(f"B组（折扣券）: {b_total:,} 条记录, 核销 {b_used:,} 张, 核销率 {b_rate:.2f}%")
print(f"B组核销率比A组高: {b_rate - a_rate:.2f} 个百分点")

# ============ 第2步：画图——用你会的方式看差异 ============
print("\n【第2步】画图对比")
print("-" * 40)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 图1：两组核销率柱状图
ax = axes[0]
groups = ['A组\n（满减券）', 'B组\n（折扣券）']
rates = [a_rate, b_rate]
colors = ['steelblue', 'coral']
bars = ax.bar(groups, rates, color=colors, width=0.5)
ax.set_title('A组 vs B组 核销率对比', fontsize=14)
ax.set_ylabel('核销率 (%)')
# 在柱子上标数值
for bar, rate in zip(bars, rates):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
            f'{rate:.2f}%', ha='center', fontsize=13, fontweight='bold')
ax.set_ylim(0, max(rates) * 1.3)

# 图2：两组核销率按月份对比（像你 analysis.py 里那样分组）
ax = axes[1]
# 先加月份列
df['month'] = pd.to_datetime(df['Date_received'], format='%Y%m%d', errors='coerce').dt.month
monthly = df.groupby(['month', 'coupon_type'])['label'].agg(['count', 'sum']).reset_index()
monthly['rate'] = (monthly['sum'] / monthly['count'] * 100).round(2)

# 画折线图
for ctype, color, marker in [('满减券', 'steelblue', 'o'), ('折扣券', 'coral', 's')]:
    data = monthly[monthly['coupon_type'] == ctype]
    ax.plot(data['month'], data['rate'], color=color, marker=marker,
            linewidth=2, markersize=8, label=ctype)

ax.set_title('各月核销率趋势对比', fontsize=14)
ax.set_xlabel('月份')
ax.set_ylabel('核销率 (%)')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{DATA_DIR}/ab_test_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("已保存: ab_test_comparison.png")

# ============ 第3步：卡方检验（判断差异是不是偶然的）============
print("\n【第3步】卡方检验 —— 判断差异是否显著")
print("-" * 40)
print("""
>>> 卡方检验是什么？（用你能理解的比喻）

想象你抛硬币 100 次，结果 60 次正面、40 次反面。
这能说明硬币不公平吗？不一定，可能是运气。

卡方检验就是计算：
  "如果两组本质上没区别（零假设），
   我们看到这么大差异的概率有多小？"

这个概率叫 p 值：
  p < 0.05  -> 差异显著，不是运气（95%把握）
  p < 0.01  -> 差异非常显著（99%把握）
  p > 0.05  -> 可能是运气，不能下结论
""")

from scipy.stats import chi2_contingency

# 构建列联表（就是分组数数，和 pandas groupby 一样）
# 列联表长这样：
#              核销了    没核销
#   A组满减券     XX       XX
#   B组折扣券     XX       XX

contingency_table = pd.DataFrame({
    '核销了': [a_used, b_used],
    '没核销': [a_total - a_used, b_total - b_used]
}, index=['A组（满减券）', 'B组（折扣券）'])

print("列联表（就是分组统计）：")
print(contingency_table)
print()

# 卡方检验（一行代码！）
chi2, p_value, dof, expected = chi2_contingency(contingency_table)

print(f"卡方值: {chi2:.2f}")
print(f"p 值:   {p_value:.6f}")

# 判断结果
if p_value < 0.01:
    verdict = "***** 差异非常显著（99%+把握），不是偶然！"
elif p_value < 0.05:
    verdict = "**** 差异显著（95%把握），大概率不是偶然"
else:
    verdict = "差异不显著，可能是随机波动，不能下结论"

print(f"\n结论: {verdict}")
print(f"解释: p值={p_value:.6f}，意味着如果两组本来没区别，")
print(f"      我们看到这么大差异的概率只有 {p_value*100:.4f}%")

# ============ 第4步：Z检验（另一种验证方式）============
print("\n【第4步】Z检验 —— 另一种验证方式")
print("-" * 40)
print("""
>>> Z检验是什么？

和卡方检验目的相同，但 Z检验更适合"比较两个比例"。
其实就是把两组核销率相减，看这个差值是否显著大于 0。
""")

from statsmodels.stats.proportion import proportions_ztest

# Z检验（也是一行代码！）
z_stat, z_pvalue = proportions_ztest(
    count=[b_used, a_used],    # 两组核销数
    nobs=[b_total, a_total],   # 两组总数
    alternative='larger'        # 检验 B组是否 > A组
)

print(f"Z统计量: {z_stat:.2f}")
print(f"p 值:     {z_pvalue:.6f}")
print(f"结论: {'B组显著高于A组' if z_pvalue < 0.05 else '差异不显著'}")

# ============ 第5步：置信区间（核销率的误差范围）============
print("\n【第5步】计算置信区间")
print("-" * 40)
print("""
>>> 置信区间是什么？

你算出来的核销率只是一个"点估计"。
置信区间告诉你：我有95%的把握，真实核销率在 [X%, Y%] 之间。

比如：B组核销率 10%，95%置信区间是 [9.2%, 10.8%]
意思是：即使重做100次实验，大概95次的结果都在这个范围内。
""")

from statsmodels.stats.proportion import proportion_confint

# 计算两组的95%置信区间
a_ci = proportion_confint(a_used, a_total, alpha=0.05, method='normal')
b_ci = proportion_confint(b_used, b_total, alpha=0.05, method='normal')

print(f"A组（满减券）核销率: {a_rate:.2f}%，95%置信区间: [{a_ci[0]*100:.2f}%, {a_ci[1]*100:.2f}%]")
print(f"B组（折扣券）核销率: {b_rate:.2f}%，95%置信区间: [{b_ci[0]*100:.2f}%, {b_ci[1]*100:.2f}%]")

# 两组区间如果不重叠，说明差异非常可靠
if b_ci[0] > a_ci[1]:
    print("\n[OK] 两组置信区间不重叠，差异非常可靠！")
elif b_ci[0] > a_ci[0]:
    print("\n△ 两组置信区间有重叠但B组下限高于A组下限，趋势明显")
else:
    print("\n△ 两组置信区间大量重叠，差异不够可靠")

# ============ 第6步：业务决策（最关键的一步）============
print("\n" + "=" * 60)
print("【第6步】业务决策 —— 数据最终要为业务服务")
print("=" * 60)
print("""
统计显著 ≠ 业务值得。

即使折扣券核销率确实更高，但如果：
  - 折扣券的成本（多减的钱） > 多核销带来的收入
  - 那这个策略就是亏本的

注意：这里两组样本量差距很大（满减券100万 vs 折扣券3万），
所以应该比较"每张券的平均效益"，而不是总效益。
""")

# 假设数据（你可以替换成真实数据）
avg_order_value = 80  # 假设用户到店平均消费80元

# 满减券平均成本（满150减20，按平均消费估算）
avg_cost_a = 15

# 折扣券平均成本（打85折，80元消费 → 折扣12元）
avg_cost_b = 12

# === 关键：算"每发一张券"的平均效益 ===
# A组每张券
a_revenue_per_coupon = a_rate / 100 * avg_order_value   # 每张券带来的期望收入
a_cost_per_coupon = avg_cost_a                           # 每张券的成本
a_profit_per_coupon = a_revenue_per_coupon - a_cost_per_coupon

# B组每张券
b_revenue_per_coupon = b_rate / 100 * avg_order_value
b_cost_per_coupon = avg_cost_b
b_profit_per_coupon = b_revenue_per_coupon - b_cost_per_coupon

print(f"\n{'':25} {'A组（满减券）':>15} {'B组（折扣券）':>15}")
print("-" * 58)
print(f"{'核销率':25} {a_rate:>13.2f}% {b_rate:>13.2f}%")
print(f"{'平均客单价':25} {avg_order_value:>11} 元 {avg_order_value:>11} 元")
print(f"{'每张券期望收入':25} {a_revenue_per_coupon:>11.2f} 元 {b_revenue_per_coupon:>11.2f} 元")
print(f"{'每张券成本':25} {a_cost_per_coupon:>11.2f} 元 {b_cost_per_coupon:>11.2f} 元")
print(f"{'每张券净利润':25} {a_profit_per_coupon:>11.2f} 元 {b_profit_per_coupon:>11.2f} 元")

print(f"\n每张券效益对比:")
if b_profit_per_coupon > a_profit_per_coupon:
    diff = b_profit_per_coupon - a_profit_per_coupon
    print(f"  B组（折扣券）每张多赚 {diff:.2f} 元")
    print(f"  如果发10万张折扣券，预计多赚 {diff * 100000:,.0f} 元")
    print(f"\n  >>> 结论：推荐使用折扣券策略！")
else:
    diff = a_profit_per_coupon - b_profit_per_coupon
    print(f"  A组（满减券）每张多赚 {diff:.2f} 元")
    print(f"\n  >>> 结论：虽然折扣券核销率更高，但满减券整体更划算")

# 敏感性分析：什么情况下折扣券更划算？
print(f"\n敏感性分析（折扣券成本在什么范围内比满减券划算）：")
# 满减券每张利润 = 折扣券每张利润 的临界点
# a_rate * price - cost_a = b_rate * price - cost_b_critical
# cost_b_critical = b_rate * price - (a_rate * price - cost_a)
critical_cost_b = (b_rate / 100) * avg_order_value - a_profit_per_coupon
print(f"  只要折扣券平均成本 < {critical_cost_b:.2f} 元，折扣券就更划算")
print(f"  当前折扣券平均成本 = {avg_cost_b:.2f} 元")
if avg_cost_b < critical_cost_b:
    print(f"  [OK] 当前折扣券成本在划算范围内")
else:
    print(f"  [X] 当前折扣券成本超出临界值，需要降低折扣力度")

# ============ 第7步：样本量计算（做实验前要算的）============
print("\n【附赠】样本量计算 —— 做实验前需要多少人？")
print("-" * 40)
print("""
做A/B实验之前，要先算"需要多少样本"。
样本太少 → 差异测不出来
样本太多 → 浪费资源

计算公式只需要4个参数：
  1. 基准核销率（A组的）
  2. 期望提升幅度（想检测到的最小差异）
  3. 显著性水平（通常 0.05）
  4. 统计功效（通常 0.8，即 80% 概率检测到真实差异）
""")

from statsmodels.stats.power import zt_ind_solve_power

# 基准核销率（A组的）
baseline_rate = a_rate / 100

# 期望提升到多少（你想检测到的最小差异）
# 比如从 6% 提升到 8%，就是提升 2 个百分点
expected_lift = 0.02  # 2个百分点
target_rate = baseline_rate + expected_lift

# 计算效应量（effect size）
# 这是统计里的标准公式，不用深究原理
from statsmodels.stats.proportion import proportion_effectsize
effect_size = proportion_effectsize(target_rate, baseline_rate)

# 计算所需样本量
required_n = zt_ind_solve_power(
    effect_size=effect_size,
    alpha=0.05,      # 显著性水平
    power=0.8,       # 统计功效 80%
    alternative='larger'
)

print(f"基准核销率: {baseline_rate*100:.1f}%")
print(f"期望提升到: {target_rate*100:.1f}%（+{expected_lift*100:.0f}个百分点）")
print(f"每组所需样本量: {int(required_n):,} 人")
print(f"两组共需: {int(required_n * 2):,} 人")

if max(a_total, b_total) > required_n:
    print(f"\n[OK] 你的数据量充足（每组有 {max(a_total, b_total):,} 条），可以做A/B测试")
else:
    print(f"\n⚠ 你的数据量可能不够，需要更多样本")

# ============ 汇总输出 ============
print("\n" + "=" * 60)
print("分析完成！汇总")
print("=" * 60)

verdict_chi2 = "[OK] 显著" if p_value < 0.05 else "[X] 不显著"
verdict_z = "[OK] 显著" if z_pvalue < 0.05 else "[X] 不显著"
decision = "-> 推荐折扣券（核销率更高+每张更赚钱）" if b_profit_per_coupon > a_profit_per_coupon else "-> 推荐满减券（综合效益更好）"

summary = f"""
+-------------------------------------------------------------+
|                A/B测试分析报告                                |
+-------------------------------------------------------------+
|  对比项          | A组（满减券）    | B组（折扣券）           |
+-------------------------------------------------------------+
|  样本量          | {a_total:>10,}     | {b_total:>10,}          |
|  核销数          | {a_used:>10,}     | {b_used:>10,}          |
|  核销率          | {a_rate:>9.2f}%    | {b_rate:>9.2f}%         |
|  95%置信区间     | [{a_ci[0]*100:.2f}%, {a_ci[1]*100:.2f}%] | [{b_ci[0]*100:.2f}%, {b_ci[1]*100:.2f}%] |
|  每张券净利润     | {a_profit_per_coupon:>9.2f} 元     | {b_profit_per_coupon:>9.2f} 元          |
+-------------------------------------------------------------+
|  卡方检验 p值: {p_value:.6f}  {verdict_chi2}                              |
|  Z检验 p值:   {z_pvalue:.6f}  {verdict_z}                              |
+-------------------------------------------------------------+
|  决策建议:                                                    |
|  {decision}                                |
+-------------------------------------------------------------+
"""

print(summary)

# 保存报告
with open(f'{DATA_DIR}/ab_test_report.txt', 'w', encoding='utf-8') as f:
    f.write(summary)

print(f"\n报告已保存: ab_test_report.txt")
print(f"图表已保存: ab_test_comparison.png")
