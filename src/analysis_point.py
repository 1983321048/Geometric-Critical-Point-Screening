"""
本文档实现功能
cheat_find_nerual_point(point):
检测给定点集合points中每个关键点对应的神经元层序号和神经元序号
需要真实网络参数

count_neuron_activation(neurals):
配合cheat_find_nerual_point(point)使用
统计每个神经元收集到的关键点的数量

visualize_neuron_critical_points(neuron_count, title_suffix="")
配合count_neuron_activation(neurals)使用
可视化每个神经元对应的关键点数量

show_neuron_critical_counts(num = 1000)
调用以下三个函数
cheat_find_nerual_point(point)
count_neuron_activation(neurals)
visualize_neuron_critical_points(neuron_count, title_suffix="")
用于观察num个关键点对应的神经元的分布

observe_activated_neurons(points):
观察点集points中各神经元的激活次数
结合visualize_neuron_critical_points(neuron_count, title_suffix="")实现可视化

"""
import sys
import random
import traceback
import time
import numpy.linalg
import pickle
import multiprocessing as mp
import os
import signal
import threading
import platform
import numpy as np
import matplotlib.pyplot as plt  # 新增可视化库
from src.utils import matmul, KnownT, check_quality, SAVED_QUERIES, run
from src.find_witnesses import sweep_for_critical_points
import src.refine_precision as refine_precision
import src.layer_recovery as layer_recovery
import src.sign_recovery as sign_recovery
from src.global_vars import *
from src.global_vars import __cheat_A, __cheat_B
import jax
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable  # 导入官方布局工具

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'DejaVu Sans']  # 微软雅黑
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
plt.rcParams['font.family'] = 'sans-serif'

def get_normalized_orthogonal(p0):
    """
    给定归一化向量 p0，返回 归一化 + 正交 的向量 p2
    满足：
    1. p2 范数 = 1
    2. p0 · p2 = 0
    3. 构造自 ±1 向量，和你项目风格一致
    """
    DIM = len(p0)
    # 先生成随机 ±1 向量
    vec = np.random.randint(0, 2, size=DIM, dtype=np.int32)
    vec = 2 * vec - 1

    # 正交化（Gram-Schmidt）
    vec_orth = vec - np.dot(p0, vec) * p0
    # 归一化
    vec_orth = vec_orth / np.linalg.norm(vec_orth)
    return vec_orth

def deduplicate_points(points, tol=1e-5):
    """
    对 points 列表去重：相同点只保留一个
    """
    unique_points = []
    points = np.array(points)
    for p in points:
        # 判断是否已经存在
        exists = False
        for q in unique_points:
            if check_same_points(p, q, tol):
                exists = True
                break
        if not exists:
            unique_points.append(p)
    return unique_points

def project_onto_hyperplane(k, n):
    """
    计算向量 k 在以 n 为法向量的超平面 M 上的投影
    """
    # 点积 k·n
    dot_kn = np.dot(k, n)
    # 法向量模长平方 n·n
    dot_nn = np.dot(n, n)
    # 投影公式
    k_proj = k - (dot_kn / dot_nn) * n
    return k_proj

def vector_projection(a, b):
    """
    计算向量a在向量b上的投影
    :param a: 待投影向量 (np.ndarray)
    :param b: 投影目标向量 (np.ndarray)
    :return: 向量投影结果
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    dot_ab = np.dot(a, b)
    dot_bb = np.dot(b, b)
    # 避免除零
    if dot_bb < 1e-12:
        return np.zeros_like(b)
    return (dot_ab / dot_bb) * b


def scale_similarity(a, b):
    """
    计算两个数组的「k倍关系相似度」
    返回：score (0~1)，越接近1越成比例
    """
    # a = np.array(a, dtype=float)
    # b = np.array(b, dtype=float)
    
    # 避免除0
    if a is None or b is None:
        return 0
    mask = np.abs(a) > 1e-9
    if not np.any(mask):
        return 0.0
    
    a_valid = a[mask]
    b_valid = b[mask]
    
    # 计算每个位置的比例 k_i = b/a
    k = b_valid / a_valid
    
    # 用中位数作为标准 k（抗干扰）
    k_med = np.median(k)
    
    # 计算所有 k 与中位数的偏差
    rel_error = np.abs(k - k_med) / (np.abs(k_med) + 1e-9)
    
    # 转换成相似度：误差越小 → 得分越高
    score = np.exp(-np.mean(rel_error))
    return score



def check_same_points(point1, point2, tol = 1e-5):
    # 用于检查两个点是否相同
    return np.all(np.abs(point1 - point2) < 1e-5)


def cheat_find_nerual_point(points, tol = CHEAT_CHECK_ZERO_TOL):
    """
    输入：检测到point
    输出：point对应的神经元层和序号
    经实验发现，使用非作弊方法得到的关键点，因为阈值的关系，可能无法使用本函数求出有效的神经元层和需要
    """
    points = np.array(points)
    res = []
    for point in points:
        turn = []
        x = point
        for i, (a, b) in enumerate(zip(__cheat_A, __cheat_B)):
            x = matmul(x, a, b)
            mask = (x < tol) & (x > - tol) 
            if np.any(mask):
                turn.append([i, np.where(mask)[0][0]])
            if i < len(sizes) - 2:
                x = x * (x > 0)

        res.extend(turn)
    return res

def count_neuron_activation(neurals):
    """
    根据sizes生成全0数组，依据neurals在对应位置+1
    :param sizes: 神经网络各层神经元数量列表，如[784, 128, 64, 10]
    :param neurals: 神经元激活列表，每个元素为[层索引, 神经元序号]，如[[0,5], [1,10], [0,5]]
    :return: 各层神经元激活计数的多维数组，数组索引对应层索引，元素为对应层神经元的激活次数
    """
    # 初始化多层全0计数数组，每层的长度为对应层的神经元数量
    neuron_count = [np.zeros(s, dtype=np.int32) for s in sizes[1:-1]]
    
    # 遍历所有激活的神经元，逐位置计数
    for layer_idx, neuron_idx in neurals:
        # 边界校验：层索引不超过sizes长度，神经元序号不超过对应层的神经元数量
        if 0 <= layer_idx < len(neuron_count) and 0 <= neuron_idx < len(neuron_count[layer_idx]):
            neuron_count[layer_idx][neuron_idx] += 1
        else:
            # 越界时打印警告，不中断程序
            print(f"警告：神经元定位[{layer_idx}, {neuron_idx}]越界，sizes为{sizes}，已跳过")
    
    return neuron_count

def observe_activated_neurons(points):
    """
    给定点集points，返回各层神经元激活次数
    """
    cheat = KnownT(__cheat_A, __cheat_B)
    neuron_count = [np.zeros(s, dtype=np.int32) for s in sizes[1:-1]]
    for point in points:
        mask_vectors = [layer > 0 for layer in cheat.get_hidden_layers(point)]
        for i in range(len(neuron_count)):
            for j in range(len(neuron_count[i])):
                if mask_vectors[i][j]:
                    neuron_count[i][j] += 1
    return neuron_count

def visualize_neuron_critical_points(neuron_count, max_num, title_suffix=""):
    """
    最终完美版：激活次数热力图 + 数字标注 + 色条不遮挡
    """
    n_layers = len(neuron_count)
    fig, axes = plt.subplots(n_layers, 1, figsize=(16, 2.8 * n_layers))
    fig.suptitle(f'Neuron Activation Count Heatmap {title_suffix}', fontsize=14, fontweight='bold', y=0.98)

    if n_layers == 1:
        axes = [axes]

    im_list = []
    for idx, (ax, counts) in enumerate(zip(axes, neuron_count)):
        count_matrix = counts.reshape(1, -1)
        im = ax.imshow(count_matrix, cmap='viridis', aspect='auto')
        im_list.append(im)

        ax.set_title(f'Hidden Layer {idx} | Neurons: {len(counts)}', fontsize=12)
        ax.set_xlabel('Neuron Index', fontsize=10)
        ax.set_yticks([])
        step = max(1, len(counts) // 30)
        ax.set_xticks(np.arange(0, len(counts), step))

        # ====================== 核心：在每个位置显示数字 ======================
        for i, val in enumerate(counts):
            # 数字颜色自动适配背景（深色白字，浅色黑字）
            color = 'white' if val < (counts.max() / 2) else 'black'
            # 如果为0，则用红色标记
            if val == 0 or val == max_num:
                color = 'red'
            if val.is_integer():
                text_val = f"{int(val)}"
            else:
                text_val = f"{val:.3f}"
            ax.text(i, 0, text_val, ha='center', va='center', fontsize=9, color=color, fontweight='bold')

    # ====================== 统一色条放在最右侧，绝不遮挡 ======================
    fig.subplots_adjust(right=0.88)
    cbar_ax = fig.add_axes([0.90, 0.15, 0.015, 0.7])
    cbar = fig.colorbar(im_list[-1], cax=cbar_ax)
    cbar.set_label('Activation Count', fontsize=11)

    plt.tight_layout(rect=[0, 0, 0.88, 0.96])
    plt.show(block=False)
    plt.pause(0.1)

def show_neuron_critical_counts(offer_critical_points = None, num = 1000):
    """
    后期优化：添加可选的关键点收集方法
    收集num个关键点，展示神经元关键点的分布
    """
    # step 0:参数配置
    extracted_normals = []
    extracted_biases = []
    known_T = KnownT(extracted_normals, extracted_biases) 
    
    # step 1:收集若干关键点
    points = []
    if offer_critical_points is None:
        critical_points = sweep_for_critical_points(PARAM_SEARCH_AT_LOCATION, known_T)
        for _ in range(num):
            points.append(next(critical_points))
    else:
        points = offer_critical_points
    # step 2:作弊式分析这些关键点对应的神经元
    neurals = cheat_find_nerual_point(points)
    # step 3:统计每个神经元的数量
    neuron_count = count_neuron_activation(neurals)
    # step 4:可视化数据
    visualize_neuron_critical_points(neuron_count, len(points), title_suffix="- Critical Points")

def show_neuron_activation_counts(offer_critical_points = None, num = 1000):
    """
    随机生成num个点，观察这些点下各神经元的激活情况
    """
    # step 1:生成num个点
    if offer_critical_points is None:
        points = np.random.normal(0, np.random.uniform(1/10, 1), size=(num, DIM))
    else:
        points = offer_critical_points
    # print(points[0:10])
    activation_count = observe_activated_neurons(points)
    visualize_neuron_critical_points(activation_count, len(points), title_suffix="- Random Points")

def show_neuron_value(offer_critical_points):
    """
    给定一个神经元，观察它在各个神经元处的值

    """
    cheat = KnownT(__cheat_A, __cheat_B)
    visualize_neuron_critical_points(cheat.get_hidden_layers(offer_critical_points), 1000)


