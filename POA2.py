# -*- coding: utf-8 -*-
"""
绘制 PoA 论文所需图形的独立脚本
需在当前目录存在 MAPE_beta.csv, MAPE_alpha.csv, MAPE_sigma1.csv, MAPE_sigma2.csv
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

# 设置中文字体和负号显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def plot_poa_curves(save_path='figure4_1.png'):
    """
    绘制不同比例偏倚 β 下 PoA 随真实值 s = S_i * ρ_k 变化的曲线
    固定参数：α=0, σ1=σ2=0.001, δ=0.005
    """
    alpha = 0
    sigma1 = 0.001
    sigma2 = 0.001
    delta = 0.005
    beta_list = [0.8, 0.9, 1.0, 1.1, 1.2]      # 不同的比例偏倚取值
    s_range = np.linspace(0, 0.03, 200)        # 真实值范围 0~0.03 g/km

    plt.figure(figsize=(8, 5))
    for beta in beta_list:
        poa = []
        for s in s_range:
            denom = np.sqrt(sigma1**2 + sigma2**2)                     # 差异的标准差
            z1 = (delta - alpha - (beta - 1) * s) / denom             # 上界标准化值
            z2 = (-delta - alpha - (beta - 1) * s) / denom            # 下界标准化值
            poa.append(norm.cdf(z1) - norm.cdf(z2))
        plt.plot(s_range, poa, label=f'beta = {beta}', linewidth=2)

    plt.xlabel('真实值 $S_i \\rho_k$ (g/km)')
    plt.ylabel('概率一致性 $\\theta$')
    plt.title('不同比例偏倚下 PoA 随真实值的变化曲线')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"PoA 曲线图已保存至 {save_path}")


def plot_coverage_vs_n(save_path='figure4_2.png'):
    """
    绘制 PoA 估计的偏差、标准差和置信区间覆盖率随样本量 n 的变化
    数据为仿真结果示例，用户可根据实际结果修改下方列表
    """
    # 请根据实际仿真结果修改以下数据
    n_list = [5, 10, 30]          # 车辆数（样本量）
    bias = [0.008, 0.002, 0.001]  # 估计偏差
    sd = [0.052, 0.031, 0.024]    # 估计标准差
    coverage = [0.91, 0.94, 0.95] # 95% 置信区间覆盖率

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # 左子图：偏差和标准差随 n 的变化
    ax1.plot(n_list, bias, 'o-', label='偏差', linewidth=2, markersize=8)
    ax1.plot(n_list, sd, 's-', label='标准差', linewidth=2, markersize=8)
    ax1.set_xlabel('车辆数 n')
    ax1.set_ylabel('估计误差')
    ax1.set_title('PoA 估计的偏差与标准差随样本量变化')
    ax1.legend()
    ax1.grid(alpha=0.3)

    # 右子图：覆盖率随 n 的变化，并添加名义水平 0.95 参考线
    ax2.bar(n_list, coverage, width=2, tick_label=n_list, color='skyblue')
    ax2.axhline(y=0.95, color='r', linestyle='--', label='95% 名义水平')
    ax2.set_xlabel('车辆数 n')
    ax2.set_ylabel('95% 置信区间覆盖率')
    ax2.set_title('置信区间覆盖率随样本量变化')
    ax2.legend()
    ax2.grid(alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"置信区间与样本量关系图已保存至 {save_path}")


def plot_mape_heatmaps(save_path_prefix='figure4_3'):
    """
    读取各参数的 MAPE 矩阵（CSV 格式），绘制 2x2 热力图
    要求 CSV 文件格式：行索引为 sigma1 取值，列索引为 sigma2/sigma1 比例
    """
    # 读取四个 MAPE 表格
    df_beta = pd.read_csv('MAPE_beta.csv', index_col=0)
    df_alpha = pd.read_csv('MAPE_alpha.csv', index_col=0)
    df_sigma1 = pd.read_csv('MAPE_sigma1.csv', index_col=0)
    df_sigma2 = pd.read_csv('MAPE_sigma2.csv', index_col=0)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    titles = [
        '(a) 比例偏倚 beta 的 MAPE',
        '(b) 固定偏倚 alpha 的 MAPE',
        '(c) PEMS1 重复性 sigma1 的 MAPE',
        '(d) PEMS2 重复性 sigma2 的 MAPE'
    ]
    data_list = [df_beta, df_alpha, df_sigma1, df_sigma2]

    for ax, data, title in zip(axes.flat, data_list, titles):
        # 绘制热力图
        im = ax.imshow(data.values, cmap='YlOrRd', aspect='auto')
        ax.set_xticks(np.arange(len(data.columns)))
        ax.set_yticks(np.arange(len(data.index)))
        ax.set_xticklabels(data.columns)
        ax.set_yticklabels(data.index)
        ax.set_xlabel('sigma2 / sigma1 比例')
        ax.set_ylabel('sigma1 (g/km)')
        ax.set_title(title)
        # 在每个单元格中显示数值
        for i in range(len(data.index)):
            for j in range(len(data.columns)):
                val = data.values[i, j]
                text = f'{val:.3f}' if not np.isnan(val) else 'NaN'
                ax.text(j, i, text, ha="center", va="center", color="black", fontsize=8)
        plt.colorbar(im, ax=ax)

    plt.tight_layout()
    plt.savefig(f"{save_path_prefix}.png", dpi=300)
    plt.close()
    print(f"MAPE 热力图已保存至 {save_path_prefix}.png")


if __name__ == "__main__":
    plot_poa_curves()
    plot_coverage_vs_n()
    plot_mape_heatmaps()
    print("所有图形已生成完成！")