# -*- coding: utf-8 -*-
"""
O2O 优惠券使用预测 — 特征工程 + 建模
======================================
这个脚本构建特征、训练模型、评估效果。

注意：由于数据集较大（100万+条），这里使用采样策略
      确保在普通电脑上可以运行。


"""


import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (roc_auc_score, classification_report, 
                              confusion_matrix, roc_curve, precision_recall_curve)
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

DATA_DIR = r'C:\Users\Administrator\Desktop\O2O优惠券使用预测'
OUTPUT_DIR = DATA_DIR

print("=" * 60)
print("特征工程 + 建模")
print("=" * 60)

# ============ 1. 加载数据 ============
print("\n加载数据...")
offline_train = pd.read_csv(f'{DATA_DIR}/offline_train.csv')
offline_test = pd.read_csv(f'{DATA_DIR}/offline_test.csv')

# 构造标签
offline_train['label'] = np.where(
    (offline_train['Date'].notna()) & (offline_train['Coupon_id'].notna()), 1,
    np.where((offline_train['Date'].isna()) & (offline_train['Coupon_id'].notna()), 0, -1)
)
train = offline_train[offline_train['label'] != -1].copy()
test = offline_test.copy()

print(f"训练集(领券记录): {train.shape[0]:,} 条")
print(f"测试集(待预测):   {test.shape[0]:,} 条")

# ============ 2. 特征工程 ============
print("\n" + "=" * 60)
print("特征工程")
print("=" * 60)

def parse_discount(rate_str):
    """解析折扣率"""
    if pd.isna(rate_str):
        return np.nan, np.nan, np.nan, 'unknown'
    rate_str = str(rate_str)
    if ':' in rate_str:
        parts = rate_str.split(':')
        threshold = float(parts[0])
        discount_amount = float(parts[1])
        discount_rate = 1 - discount_amount / max(threshold, 1)
        return discount_rate, threshold, discount_amount, 'manjian'
    else:
        discount_rate = float(rate_str)
        return discount_rate, np.nan, np.nan, 'zhekou'

def build_features(df, user_stats=None, merchant_stats=None):
    """构建特征"""
    df = df.copy()
    
    # --- 日期特征 ---
    df['date_received_dt'] = pd.to_datetime(df['Date_received'], format='%Y%m%d', errors='coerce')
    df['day_of_week'] = df['date_received_dt'].dt.dayofweek         # 周几(0=周一)
    df['day_of_month'] = df['date_received_dt'].dt.day              # 几号
    df['month'] = df['date_received_dt'].dt.month                   # 几月
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)        # 是否周末
    
    # --- 折扣特征 ---
    discount_info = df['Discount_rate'].apply(lambda x: pd.Series(parse_discount(x)))
    discount_info.columns = ['discount_rate', 'manjian_threshold', 'manjian_amount', 'coupon_type']
    df = pd.concat([df, discount_info], axis=1)
    df['is_manjian'] = (df['coupon_type'] == 'manjian').astype(int)  # 是否满减券
    df['discount_rate'].fillna(df['discount_rate'].median(), inplace=True)
    
    # --- 距离特征 ---
    df['Distance'].fillna(-1, inplace=True)
    df['has_distance'] = (df['Distance'] >= 0).astype(int)          # 是否有距离信息
    df['distance_bin'] = pd.cut(df['Distance'], 
                                 bins=[-2, 0, 1, 3, 5, 10, 100],
                                 labels=[-1, 0, 1, 3, 5, 10])
    
    # --- 用户历史统计特征 ---
    if user_stats is not None:
        # 合并用户级别特征
        df = df.merge(user_stats, on='User_id', how='left')
        # 填充缺失值（新用户没有历史数据）
        for col in user_stats.columns:
            if col != 'User_id' and col in df.columns:
                df[col].fillna(0, inplace=True)
    
    # --- 商户历史统计特征 ---
    if merchant_stats is not None:
        df = df.merge(merchant_stats, on='Merchant_id', how='left')
        for col in merchant_stats.columns:
            if col != 'Merchant_id' and col in df.columns:
                df[col].fillna(0, inplace=True)
    
    # --- 交叉特征 ---
    # 用户对该商户的熟悉程度（简化版：用户在该商户领过多少次券）
    
    return df

# ============ 2.1 构建用户级别统计特征 ============
print("构建用户统计特征...")
user_stats = train.groupby('User_id').agg(
    user_coupon_count=('Coupon_id', 'count'),       # 用户领券总数
    user_usage_rate=('label', 'mean'),               # 用户核销率
    user_coupon_used=('label', 'sum'),               # 用户核销总数
).reset_index()

# 用户活跃天数
user_active_days = train.groupby('User_id')['Date_received'].nunique().reset_index()
user_active_days.columns = ['User_id', 'user_active_days']
user_stats = user_stats.merge(user_active_days, on='User_id', how='left')

# ============ 2.2 构建商户级别统计特征 ============
print("构建商户统计特征...")
merchant_stats = train.groupby('Merchant_id').agg(
    merchant_coupon_count=('Coupon_id', 'count'),    # 商户被领券次数
    merchant_usage_rate=('label', 'mean'),            # 商户核销率
    merchant_unique_users=('User_id', 'nunique'),     # 商户服务了多少不同用户
).reset_index()

# ============ 2.3 构建用户-商户交叉特征 ============
print("构建用户-商户交叉特征...")
user_merchant = train.groupby(['User_id', 'Merchant_id']).agg(
    um_coupon_count=('Coupon_id', 'count'),           # 用户在该商户领券次数
    um_usage_rate=('label', 'mean'),                   # 用户在该商户的核销率
).reset_index()

# ============ 2.4 构建特征矩阵 ============
print("构建训练集特征...")
train_feat = build_features(train, user_stats, merchant_stats)
train_feat = train_feat.merge(user_merchant, on=['User_id', 'Merchant_id'], how='left')
train_feat['um_coupon_count'].fillna(0, inplace=True)
train_feat['um_usage_rate'].fillna(0, inplace=True)

print("构建测试集特征...")
test_feat = build_features(test, user_stats, merchant_stats)
test_feat = test_feat.merge(user_merchant, on=['User_id', 'Merchant_id'], how='left')
test_feat['um_coupon_count'].fillna(0, inplace=True)
test_feat['um_usage_rate'].fillna(0, inplace=True)

# ============ 3. 选择特征列 ============
feature_cols = [
    # 折扣相关
    'discount_rate', 'is_manjian', 'manjian_threshold', 'manjian_amount',
    # 距离相关
    'Distance', 'has_distance',
    # 时间相关
    'day_of_week', 'day_of_month', 'month', 'is_weekend',
    # 用户统计
    'user_coupon_count', 'user_usage_rate', 'user_coupon_used', 'user_active_days',
    # 商户统计
    'merchant_coupon_count', 'merchant_usage_rate', 'merchant_unique_users',
    # 用户-商户交叉
    'um_coupon_count', 'um_usage_rate',
]

# 确保所有特征列存在
feature_cols = [c for c in feature_cols if c in train_feat.columns]

# 填充缺失值
for col in feature_cols:
    if train_feat[col].isna().any():
        train_feat[col].fillna(train_feat[col].median(), inplace=True)
    if col in test_feat.columns and test_feat[col].isna().any():
        test_feat[col].fillna(test_feat[col].median(), inplace=True)

X = train_feat[feature_cols].values
y = train_feat['label'].values

# 测试集
X_test = test_feat[feature_cols].values

print(f"\n训练特征矩阵: {X.shape}")
print(f"测试特征矩阵: {X_test.shape}")
print(f"特征列表 ({len(feature_cols)}个):")
for i, col in enumerate(feature_cols):
    print(f"  {i+1:2d}. {col}")

# ============ 4. 处理样本不均衡 & 划分数据 ============
print("\n" + "=" * 60)
print("处理样本不均衡")
print("=" * 60)

# 策略：对负样本进行欠采样，保持正负比约 1:5
# （你也可以尝试 SMOTE，但在大样本下速度较慢）
from sklearn.utils import resample

pos_idx = np.where(y == 1)[0]
neg_idx = np.where(y == 0)[0]

# 欠采样负样本
n_neg_sample = min(len(pos_idx) * 5, len(neg_idx))
neg_sampled = resample(neg_idx, n_samples=n_neg_sample, random_state=42, replace=False)

sample_idx = np.concatenate([pos_idx, neg_sampled])
np.random.shuffle(sample_idx)

X_sample = X[sample_idx]
y_sample = y[sample_idx]

print(f"原始正负比: 1:{len(neg_idx)/len(pos_idx):.1f}")
print(f"采样后正负比: 1:{len(neg_sampled)/len(pos_idx):.1f}")
print(f"采样后样本量: {len(X_sample):,}")

# 划分训练集和验证集
X_train, X_val, y_train, y_val = train_test_split(
    X_sample, y_sample, test_size=0.2, random_state=42, stratify=y_sample
)
print(f"训练集: {X_train.shape[0]:,} 条, 验证集: {X_val.shape[0]:,} 条")

# ============ 5. 模型训练 ============
print("\n" + "=" * 60)
print("模型训练")
print("=" * 60)

models = {}
results = {}

# ----- 模型1: 逻辑回归（基线模型）-----
print("\n[1/3] 训练逻辑回归...")
lr = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
lr.fit(X_train, y_train)
lr_pred = lr.predict_proba(X_val)[:, 1]
lr_auc = roc_auc_score(y_val, lr_pred)
models['逻辑回归'] = lr
results['逻辑回归'] = lr_auc
print(f"  逻辑回归 AUC: {lr_auc:.4f}")

# ----- 模型2: 随机森林 -----
print("\n[2/3] 训练随机森林...")
rf = RandomForestClassifier(
    n_estimators=100, max_depth=10, min_samples_leaf=50,
    random_state=42, n_jobs=-1, class_weight='balanced'
)
rf.fit(X_train, y_train)
rf_pred = rf.predict_proba(X_val)[:, 1]
rf_auc = roc_auc_score(y_val, rf_pred)
models['随机森林'] = rf
results['随机森林'] = rf_auc
print(f"  随机森林 AUC: {rf_auc:.4f}")

# ----- 模型3: Gradient Boosting -----
print("\n[3/3] 训练 Gradient Boosting...")
gb = GradientBoostingClassifier(
    n_estimators=100, max_depth=5, learning_rate=0.1,
    min_samples_leaf=50, random_state=42
)
gb.fit(X_train, y_train)
gb_pred = gb.predict_proba(X_val)[:, 1]
gb_auc = roc_auc_score(y_val, gb_pred)
models['GBDT'] = gb
results['GBDT'] = gb_auc
print(f"  GBDT AUC: {gb_auc:.4f}")

# ============ 6. 模型评估 ============
print("\n" + "=" * 60)
print("模型评估")
print("=" * 60)

print("\n模型 AUC 对比:")
print("-" * 30)
for name, auc in sorted(results.items(), key=lambda x: x[1], reverse=True):
    print(f"  {name:12s}: {auc:.4f}")

# 找最佳模型
best_model_name = max(results, key=results.get)
best_model = models[best_model_name]
best_pred = locals()[f"{['lr', 'rf', 'gb'][list(models.keys()).index(best_model_name)]}_pred"]

print(f"\n最佳模型: {best_model_name} (AUC={results[best_model_name]:.4f})")

# 分类报告
best_pred_label = (best_pred > 0.5).astype(int)
print(f"\n分类报告 ({best_model_name}):")
print(classification_report(y_val, best_pred_label, target_names=['未核销', '核销']))

# 混淆矩阵
cm = confusion_matrix(y_val, best_pred_label)
print(f"\n混淆矩阵:")
print(f"             预测未核销  预测核销")
print(f"实际未核销:    {cm[0,0]:>6}    {cm[0,1]:>6}")
print(f"实际核销:      {cm[1,0]:>6}    {cm[1,1]:>6}")

# ============ 7. 可视化评估结果 ============
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 图1: ROC 曲线对比
ax = axes[0]
colors = ['steelblue', 'coral', 'green']
for i, (name, model) in enumerate(models.items()):
    pred = locals()[f"{['lr', 'rf', 'gb'][i]}_pred"]
    fpr, tpr, _ = roc_curve(y_val, pred)
    ax.plot(fpr, tpr, color=colors[i], linewidth=2, label=f'{name} (AUC={results[name]:.4f})')
ax.plot([0, 1], [0, 1], 'k--', alpha=0.3)
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC 曲线对比')
ax.legend()
ax.grid(True, alpha=0.3)

# 图2: 特征重要性（GBDT）
ax = axes[1]
if hasattr(best_model, 'feature_importances_'):
    importances = best_model.feature_importances_
    indices = np.argsort(importances)[::-1][:15]
    ax.barh(range(len(indices)), importances[indices][::-1], color='steelblue')
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_cols[i] for i in indices[::-1]], fontsize=9)
    ax.set_title(f'特征重要性 Top15 ({best_model_name})')
    ax.set_xlabel('Importance')

# 图3: AUC 柱状图对比
ax = axes[2]
names = list(results.keys())
values = list(results.values())
bar_colors = ['steelblue', 'coral', 'green']
bars = ax.bar(names, values, color=bar_colors)
ax.set_ylim(min(values) * 0.95, max(values) * 1.02)
ax.set_title('模型 AUC 对比')
ax.set_ylabel('AUC')
for bar, val in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002, 
            f'{val:.4f}', ha='center', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/model_evaluation.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"\n已保存: model_evaluation.png")

# ============ 8. 预测测试集 ============
print("\n" + "=" * 60)
print("预测测试集")
print("=" * 60)

# 用最佳模型预测
test_prob = best_model.predict_proba(X_test)[:, 1]

# 保存结果
submission = pd.DataFrame({
    'User_id': test['User_id'],
    'Coupon_id': test['Coupon_id'],
    'Date_received': test['Date_received'],
    'Probability': test_prob
})

# 根据历史核销率（约7%）设定阈值，预测约 7% 为正样本
threshold = np.percentile(test_prob, 93)  # 取概率前7%的样本
submission['Prediction'] = (test_prob >= threshold).astype(int)

submission.to_csv(f'{OUTPUT_DIR}/submission.csv', index=False)
print(f"预测结果已保存: submission.csv")
print(f"预测为正样本的数量: {submission['Prediction'].sum():,} ({submission['Prediction'].sum()/len(submission)*100:.2f}%)")
print(f"预测为正样本的平均概率: {test_prob[test_prob >= threshold].mean():.4f}")
print(f"概率分布: min={test_prob.min():.4f}, median={np.median(test_prob):.4f}, max={test_prob.max():.4f}")

print("\n" + "=" * 60)
print("建模完成！")
print(f"最佳模型: {best_model_name}, AUC: {results[best_model_name]:.4f}")
print("=" * 60)
