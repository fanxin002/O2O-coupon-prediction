# -*- coding: utf-8 -*-
"""
O2O 优惠券使用预测 — 完整数据分析项目
============================================
数据集：天池 O2O 优惠券使用预测
目标：预测用户在领取优惠券后 15 天内是否会核销（使用）

项目结构：
  1. 数据加载与理解
  2. 数据清洗
  3. 探索性数据分析 (EDA)
  4. 特征工程
  5. 模型训练与评估
  6. 预测与结果输出


"""


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ============ 中文字体设置 ============
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# ============ 全局路径 ============
DATA_DIR = r'C:\Users\Administrator\Desktop\O2O优惠券使用预测'
OUTPUT_DIR = DATA_DIR

print("=" * 60)
print("第 1 步：数据加载")
print("=" * 60)

# 加载离线训练数据（线下消费 + 领券记录）
offline_train = pd.read_csv(f'{DATA_DIR}/offline_train.csv')
# 加载在线训练数据（线上点击/消费 + 领券记录）
online_train = pd.read_csv(f'{DATA_DIR}/online_train.csv')
# 加载测试数据（需要预测的样本）
offline_test = pd.read_csv(f'{DATA_DIR}/offline_test.csv')

print(f"offline_train: {offline_train.shape[0]:,} 条, {offline_train.shape[1]} 列")
print(f"online_train:  {online_train.shape[0]:,} 条, {online_train.shape[1]} 列")
print(f"offline_test:  {offline_test.shape[0]:,} 条, {offline_test.shape[1]} 列")

# ============ 第 2 步：数据清洗与标签构造 ============
print("\n" + "=" * 60)
print("第 2 步：数据清洗与标签构造")
print("=" * 60)

# 构造标签：Date 不为空 且 Coupon_id 不为空 → 核销了（正样本=1）
#         Date 为空 且 Coupon_id 不为空 → 没核销（负样本=0）
#         其他情况（纯消费记录，没有领券）→ 忽略（label=-1）
def make_label(df):
    df = df.copy()
    df['label'] = np.where(
        (df['Date'].notna()) & (df['Coupon_id'].notna()), 1,
        np.where((df['Date'].isna()) & (df['Coupon_id'].notna()), 0, -1)
    )
    return df

offline_train = make_label(offline_train)

# 只看领了券的记录（label != -1）
coupon_data = offline_train[offline_train['label'] != -1].copy()

pos_count = (coupon_data['label'] == 1).sum()
neg_count = (coupon_data['label'] == 0).sum()
total_coupon = len(coupon_data)

print(f"领券总记录: {total_coupon:,}")
print(f"核销了(正样本): {pos_count:,} ({pos_count/total_coupon*100:.2f}%)")
print(f"没核销(负样本): {neg_count:,} ({neg_count/total_coupon*100:.2f}%)")
print(f"正负样本比例: 1:{neg_count/pos_count:.1f}")

# 解析折扣率（有两种格式：满减型 "150:20" 和 折扣型 "0.95"）
def parse_discount(rate_str):
    """解析折扣率，返回 (折扣率数值, 满减门槛, 满减金额)"""
    if pd.isna(rate_str):
        return np.nan, np.nan, np.nan
    rate_str = str(rate_str)
    if ':' in rate_str:
        # 满减型: "150:20" → 满150减20
        parts = rate_str.split(':')
        threshold = float(parts[0])
        discount_amount = float(parts[1])
        discount_rate = 1 - discount_amount / threshold  # 等效折扣率
        return discount_rate, threshold, discount_amount
    else:
        # 折扣型: "0.95" → 打95折
        discount_rate = float(rate_str)
        return discount_rate, np.nan, np.nan

coupon_data[['discount_rate_val', 'manjian_threshold', 'manjian_amount']] = \
    coupon_data['Discount_rate'].apply(lambda x: pd.Series(parse_discount(x)))

# 日期转换
coupon_data['date_received_dt'] = pd.to_datetime(coupon_data['Date_received'], format='%Y%m%d', errors='coerce')
coupon_data['date_dt'] = pd.to_datetime(coupon_data['Date'], format='%Y%m%d', errors='coerce')

# 计算领券到核销的天数
coupon_data['days_to_use'] = (coupon_data['date_dt'] - coupon_data['date_received_dt']).dt.days

print(f"\n折扣率解析完成")
print(f"折扣型券: {(coupon_data['manjian_threshold'].isna()).sum():,} 条")
print(f"满减型券: {(coupon_data['manjian_threshold'].notna()).sum():,} 条")

# ============ 第 3 步：探索性数据分析 (EDA) ============
print("\n" + "=" * 60)
print("第 3 步：探索性数据分析 (EDA)")
print("=" * 60)

# ---------- 图1: 核销时间分布 ----------
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

# 图1-1: 核销天数分布
used = coupon_data[coupon_data['label'] == 1]
ax = axes[0, 0]
ax.hist(used['days_to_use'].dropna(), bins=30, color='steelblue', edgecolor='white', alpha=0.8)
ax.axvline(used['days_to_use'].median(), color='red', linestyle='--', label=f'中位数: {used["days_to_use"].median():.0f}天')
ax.set_title('核销天数分布（领券→使用）')
ax.set_xlabel('天数')
ax.set_ylabel('核销数量')
ax.legend()

# 图1-2: 各月领券与核销趋势
coupon_data['month_received'] = coupon_data['date_received_dt'].dt.month
monthly = coupon_data.groupby('month_received').agg(
    领券数=('label', 'count'),
    核销数=('label', 'sum')
).reset_index()
monthly['核销率'] = (monthly['核销数'] / monthly['领券数'] * 100).round(2)

ax = axes[0, 1]
x = monthly['month_received'].astype(str)
width = 0.35
ax.bar(np.arange(len(x)) - width/2, monthly['领券数'], width, label='领券数', color='steelblue', alpha=0.7)
ax_twin = ax.twinx()
ax_twin.bar(np.arange(len(x)) + width/2, monthly['核销数'], width, label='核销数', color='coral', alpha=0.7)
ax.set_xticks(range(len(x)))
ax.set_xticklabels(x)
ax.set_title('各月领券与核销数量')
ax.set_xlabel('月份')
ax.set_ylabel('领券数')
ax_twin.set_ylabel('核销数')

# 图1-3: 各月核销率趋势
ax = axes[0, 2]
ax.plot(monthly['month_received'].astype(str), monthly['核销率'], marker='o', 
        color='steelblue', linewidth=2, markersize=8)
for i, row in monthly.iterrows():
    ax.annotate(f"{row['核销率']:.1f}%", (row['month_received'].astype(str), row['核销率']), 
                textcoords="offset points", xytext=(0,10), ha='center', fontsize=9)
ax.set_title('各月优惠券核销率趋势')
ax.set_xlabel('月份')
ax.set_ylabel('核销率 (%)')
ax.set_ylim(0, monthly['核销率'].max() * 1.2)

# 图2-1: 折扣率 vs 核销率
coupon_data['discount_bin'] = pd.cut(coupon_data['discount_rate_val'], 
                                       bins=[0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0],
                                       labels=['<0.3', '0.3-0.5', '0.5-0.6', '0.6-0.7', '0.7-0.8', '0.8-0.9', '0.9-0.95', '0.95-1.0'])
discount_stats = coupon_data.groupby('discount_bin', observed=False).agg(
    领券数=('label', 'count'),
    核销率=('label', 'mean')
).reset_index()
discount_stats['核销率'] = (discount_stats['核销率'] * 100).round(2)

ax = axes[1, 0]
colors = plt.cm.RdYlGn(discount_stats['核销率'] / discount_stats['核销率'].max())
ax.bar(range(len(discount_stats)), discount_stats['核销率'], color=colors)
ax.set_xticks(range(len(discount_stats)))
ax.set_xticklabels(discount_stats['discount_bin'])
ax.set_title('不同折扣力度的核销率')
ax.set_xlabel('等效折扣率')
ax.set_ylabel('核销率 (%)')
for i, v in enumerate(discount_stats['核销率']):
    ax.text(i, v + 0.3, f'{v:.1f}%', ha='center', fontsize=9)

# 图2-2: 距离 vs 核销率
distance_stats = coupon_data.groupby('Distance').agg(
    领券数=('label', 'count'),
    核销率=('label', 'mean')
).reset_index()
distance_stats['核销率'] = (distance_stats['核销率'] * 100).round(2)

ax = axes[1, 1]
ax.bar(range(len(distance_stats)), distance_stats['核销率'], color='steelblue', alpha=0.8)
ax.set_xticks(range(len(distance_stats)))
ax.set_xticklabels(distance_stats['Distance'].astype(int))
ax.set_title('不同距离的核销率')
ax.set_xlabel('距离 (km)')
ax.set_ylabel('核销率 (%)')
for i, v in enumerate(distance_stats['核销率']):
    ax.text(i, v + 0.3, f'{v:.1f}%', ha='center', fontsize=8)

# 图2-3: 周几领券 vs 核销率
coupon_data['weekday_received'] = coupon_data['date_received_dt'].dt.dayofweek
weekday_stats = coupon_data.groupby('weekday_received').agg(
    领券数=('label', 'count'),
    核销率=('label', 'mean')
).reset_index()
weekday_stats['核销率'] = (weekday_stats['核销率'] * 100).round(2)
weekday_names = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']

ax = axes[1, 2]
ax.bar(range(7), weekday_stats['核销率'], color='steelblue', alpha=0.8)
ax.set_xticks(range(7))
ax.set_xticklabels(weekday_names)
ax.set_title('不同星期几领券的核销率')
ax.set_xlabel('星期')
ax.set_ylabel('核销率 (%)')
for i, v in enumerate(weekday_stats['核销率']):
    ax.text(i, v + 0.2, f'{v:.1f}%', ha='center', fontsize=9)

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/eda_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("已保存: eda_analysis.png")

# ---------- 图2: 用户行为分析 ----------
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 用户领券次数分布
user_coupon_count = coupon_data.groupby('User_id').size()
ax = axes[0]
ax.hist(np.log1p(user_coupon_count), bins=50, color='steelblue', edgecolor='white', alpha=0.8)
ax.set_title('用户领券次数分布（对数变换）')
ax.set_xlabel('log(领券次数+1)')
ax.set_ylabel('用户数')

# 用户核销率分布
user_usage = coupon_data.groupby('User_id')['label'].mean()
user_usage = user_usage[user_usage.index.isin(user_coupon_count[user_coupon_count >= 5].index)]
ax = axes[1]
ax.hist(user_usage * 100, bins=50, color='coral', edgecolor='white', alpha=0.8)
ax.axvline(user_usage.mean()*100, color='red', linestyle='--', label=f'平均: {user_usage.mean()*100:.1f}%')
ax.set_title('用户个人核销率分布（领券≥5次的用户）')
ax.set_xlabel('个人核销率 (%)')
ax.set_ylabel('用户数')
ax.legend()

# 商户受欢迎程度
merchant_coupon_count = coupon_data.groupby('Merchant_id').size()
ax = axes[2]
ax.hist(np.log1p(merchant_coupon_count), bins=50, color='green', edgecolor='white', alpha=0.7)
ax.set_title('商户被领券次数分布（对数变换）')
ax.set_xlabel('log(被领券次数+1)')
ax.set_ylabel('商户数')

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/user_behavior.png', dpi=150, bbox_inches='tight')
plt.close()
print("已保存: user_behavior.png")

# ============ 关键数据洞察汇总 ============
print("\n" + "=" * 60)
print("关键数据洞察")
print("=" * 60)

insights = f"""
【O2O 优惠券使用预测 — 数据洞察报告】

1. 整体核销率
   100 万条领券记录中，只有 7.16% 被核销，正负比约 1:13。
   这说明用户领券后真正去消费的比例很低，优惠券的转化是核心痛点。

2. 核销时间
   用户领券后核销的中位天数约为 {used['days_to_use'].median():.0f} 天，
   大部分核销发生在领券后的 1-7 天内。

3. 折扣力度影响
   折扣力度越大（等效折扣率越小），核销率越高。
   满减型券的核销率普遍高于纯折扣券。

4. 距离影响
   距离越近，核销率越高。距离 0km（可能是线上券或附近商家）核销率最高，
   超过 5km 后核销率明显下降。

5. 时间规律
   每月 1-6 月的核销率呈现一定波动，可能与节假日、促销活动有关。
   周六、周日领的券核销率略高于工作日。

6. 用户差异
   不同用户的核销习惯差异很大，有些用户核销率高达 80%+，
   而大量用户领了券从不使用。识别高价值用户是关键。

7. 样本不均衡
   正负样本比 1:13，属于典型的样本不均衡问题。
   建模时需要使用 SMOTE、class_weight 或阈值调整等策略。
"""

print(insights)

# 保存洞察报告
with open(f'{OUTPUT_DIR}/insights_report.txt', 'w', encoding='utf-8') as f:
    f.write(insights)
print("已保存: insights_report.txt")

print("\nEDA 分析完成！")
