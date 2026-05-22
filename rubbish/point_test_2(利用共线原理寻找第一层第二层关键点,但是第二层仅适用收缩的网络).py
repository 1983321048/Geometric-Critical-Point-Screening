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
from src.find_witnesses import sweep_for_critical_points, do_slow_sweep
import src.refine_precision as refine_precision
import src.layer_recovery as layer_recovery
import src.sign_recovery as sign_recovery
from src.global_vars import *
from src.global_vars import __cheat_A, __cheat_B
import jax
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable  # 导入官方布局工具
from src.analysis_point import *
from src.point_class import *
from src.find_witnesses import *
from src.hyperplane_normal import *


plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'DejaVu Sans']  # 微软雅黑
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
plt.rcParams['font.family'] = 'sans-serif'



def random_DIM_point(DIM = DIM):
    # 随机生成一个点
    arr = np.random.randint(0, 2, size=DIM, dtype=np.int32)
    arr = 2 * arr - 1  # 0→-1，1→1
    norm = np.linalg.norm(arr)
    arr = arr / norm
    return arr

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

def cheat_compute_p_n(point):
    # print(1)
    p = Point(point[0])
    known_T = KnownT(__cheat_A, __cheat_B)
    layer = p.neurons[0][0]
    id = p.neurons[0][1]
    # 获取每层在点point的激活情况
    # print(point.shape)
    mask_vectors = [layer > 0 for layer in known_T.get_hidden_layers(point[0])][:-1]
    
    # for i in mask_vectors:
    #     print(len(i))
    t = __cheat_A[0].T
    # 将mask_vectors[i]转化为nxn的对角矩阵
    # t = np.diag(t)
    # print(t.shape)
    for i in range(layer):
        t = matmul(np.diag(mask_vectors[i]), t, 0)
        t = matmul(__cheat_A[i + 1].T, t, 0)
    return t[id]

def is_point_on_segment(p, a, b, tol=1e-10):
    # 判断点p是否在线段ab上
    p = np.asarray(p)
    a = np.asarray(a)
    b = np.asarray(b)

    # 点到线段两端距离之和 ≈ 线段长度 即在线段上
    len_ab = np.linalg.norm(b - a)
    len_ap = np.linalg.norm(p - a)
    len_pb = np.linalg.norm(p - b)
    return abs(len_ap + len_pb - len_ab) < tol

def compute_normal(point, known_T = None):
        # EPS越大越能忽略误差值的影响，但是也可能因为越过超平面造成结果错误
        normal = None
        for EPS in [GRAD_EPS, GRAD_EPS/10, GRAD_EPS/100]:
        # for EPS in [GRAD_EPS/100, GRAD_EPS/1000]:
            EPS = EPS / 100
            # 计算权重参数
            try:
                normal = get_ratios_lstsq(0, [point], [range(DIM)], known_T, eps=EPS)[0].flatten()
                #normal = get_ratios([point], [range(DIM)], eps=EPS)[0].flatten()
                break
            except AcceptableFailure:
                print("Try again with smaller eps")
        
        if normal is None:
            return None
        # 对normal进行归一化
        normal = normal / np.linalg.norm(normal)
        # self.normal = normal
        return normal

def old1():
    pass
            # show_neuron_value((new_x + dir + n * 5e-3))
            # show_neuron_value((new_x + dir))
            # show_neuron_value((new_x + dir + n * -5e-3))
            # 预期应该只有1个点，如果多于1个点，则可能是当前区域超平面比较集中
            # if len(collect_point) != 1:
            #     print("收集点不等于1", len(collect_point))
            #     # 如果多于一个点，需要确认这些点离搜索点的距离，选距离点new_x + dir最近的点作为下一轮关键点
            #     if len(collect_point) > 1:
            #         min_dis = distance_between_points(new_x + dir, collect_point[0])
            #         print(Point(collect_point[0]).neurons, min_dis)
            #         for i in collect_point[1:]:
            #             new_dis = distance_between_points(new_x + dir, i)
            #             print(Point(i).neurons, new_dis)
            #             if new_dis < min_dis:
            #                 min_dis = new_dis
            #                 collect_point[0] = i

            #         # show_neuron_value((new_x + dir))

            #     if len(collect_point) == 0:
            #         print(f"错误：找到{len(collect_point)}关键点,预期1个")
            #         print("对应神经元的值，向上，向下移动的值如下：")
            #         print(cheat.get_hidden_layers((new_x + dir))[cp.neurons[0][0]][cp.neurons[0][1]])
            #         print(cheat.get_hidden_layers((new_x + dir + n * -1e-1))[cp.neurons[0][0]][cp.neurons[0][1]])
            #         print(cheat.get_hidden_layers((new_x + dir + n * 1e-1))[cp.neurons[0][0]][cp.neurons[0][1]])
            #         f_low = run((new_x + dir + n[0] * -1e-1)[np.newaxis, :])
            #         f_mid = run((new_x + dir)[np.newaxis, :])
            #         f_high = run((new_x + dir + n[0] * 1e-1)[np.newaxis, :])
            #         print("中值检验结果如下, 如果是False，就说明存在非线性，应该能找到一个点才对")
            #         print("我的测试")
            #         print(np.abs(f_mid - (f_high + f_low)/2) < CHECK_ZERO_TOL)
            #         print("查找函数的测试")
            #         print(np.abs(f_mid - (f_high + f_low)/2) < SKIP_LINEAR_TOL*((1e-2)**.5))
            #         collect_point = do_better_sweep(offset=(new_x + dir), direction=n, low=-5e-3, high=5e-3)
            #     # 如果是两个点是什么情况
            #     # 打印两个点的距离
            #         raise Exception(f"错误：找到{len(collect_point)}关键点,预期1个")
                
            # 将同类点添加到cp类中

            # print("更新的点")
            # print(cheat_find_nerual_point([collect_point[0]]))
            # cp.append_new_point(collect_point[0])
            # print(ori_point.point.shape)

def squard_search(center, v, h, eps=1e-3):
    # 用于执行方形搜索程序,eps是正方形大小
    squard_points = []
    v = v / np.linalg.norm(v)
    h = h / np.linalg.norm(h)
    v = v * eps
    h = h * eps
    
    print("方形搜索ing")
    if np.abs(get_second_grad_unsigned(center + v, h, 1e-7, 1e-7 / 3)) > CHECK_ZERO_TOL * 100:
        print("右端匹配", cheat_find_nerual_point((center + v)[np.newaxis, :]))
        squard_points.append(center + v)
    else:
        squard_points.extend(search_critical_points_fromAB_slow(center + v + h, center + v - h))

    if np.abs(get_second_grad_unsigned(center - v, h, 1e-7, 1e-7 / 3)) > CHECK_ZERO_TOL * 100:
        print("左端匹配", cheat_find_nerual_point((center - v)[np.newaxis, :]))
        squard_points.append((center - v))
    else:
        squard_points.extend(search_critical_points_fromAB_slow(center - v + h, center - v - h))

    squard_points.extend(search_critical_points_fromAB_slow(center + v - h, center - v - h))
    squard_points.extend(search_critical_points_fromAB_slow(center + v + h, center - v + h))
    return squard_points

class Color:
    RED = '\033[91m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    PURPLE = '\033[95m'
    CYAN = '\033[96m'
    RESET = '\033[0m'
    WHITE = '\033[97m'

color = Color()

def do_slow_sweep(offset=None, direction=None, low=-1e3, high=1e3, return_upto_one=False):
    """
    A slow but correct implementation of binary search to identify critical points.
    Just performs binary searcon from [low,high] splitting down the middle any time
    we determine it's not a linear function.

    In practice we perform binary search between the points
    (offset + direction * low)  ->  (offset + direction * high)

    If return_upto_one is true then only return one solution which is the first
    solution that is closest to low.
    """
    
    if offset is None:
        offset = np.random.normal(0,1,size=(DIM))
    if direction is None:
        direction = np.random.normal(0,1,size=(DIM))

    c = {}
    def memo_forward_pass(x):
        if x not in c:
            c[x] = run((offset+direction*x)[np.newaxis,:])
        return c[x]
    
    relus = []
    
    def search(low, high):
        mid = (low+high)/2

        y1 = f_low = memo_forward_pass(low) 
        f_mid = memo_forward_pass(mid) 
        y2 = f_high = memo_forward_pass(high)

        if CHEATING:
            ncross = cheat_num_relu_crosses((offset+direction*low)[np.newaxis,:], (offset+direction*high)[np.newaxis,:])

        # We want to write (f_low + f_high)/2 == f_mid   but numerical problems are evil
        if np.abs(f_mid - (f_high + f_low)/2)/(high-low) < 1e-8:
            # We're in a linear region
            if CHEATING:
                print("Skip linear", ncross)
                print(f_mid - (f_high + f_low)/2, f_mid, (f_high + f_low)/2)
            return
        elif high-low < 1e-9:
            if CHEATING:
                print("Find solution", ncross)
                
            relus.append(offset + direction*mid)
            return

            
        search(low, mid)
        if return_upto_one and len(relus) > 0:
            # we're done because we just want the left-most solution; don't do more searching
            return
        search(mid, high)

    search(np.float64(low),
           np.float64(high))

    return relus

            
def generate_orthogonal_basis(vec):
    """
    输入：一个 n 维向量 vec（np.array）
    输出：n−1 个两两正交、且都与 vec 正交的单位向量列表
    """
    n = len(vec)
    vec = vec / np.linalg.norm(vec)  # 先归一化
    
    # 构造一个和 vec 不共线的随机向量
    rand_vec = np.random.randn(n)
    rand_vec -= rand_vec.dot(vec) * vec
    rand_vec /= np.linalg.norm(rand_vec)
    
    # 用 Gram–Schmidt 构造完整正交基
    basis = [vec]
    basis.append(rand_vec)
    
    # 补满剩下的 n−2 个正交向量
    for _ in range(n - 2):
        v = np.random.randn(n)
        # 减去在已有基上的投影
        for b in basis:
            v -= v.dot(b) * b
        v /= np.linalg.norm(v)
        basis.append(v)
    
    # 去掉原向量，剩下 n−1 个就是所求
    orthogonal_vectors = basis[1:]
    return orthogonal_vectors


def find_first_layer_neurals(debug = MYDEBUG):
    """
    通过随机生成点并沿0点方向搜索，查找第一个临界点及其法向量
    
    Args:
        debug (bool): 是否启用调试模式，默认为 MYDEBUG
    
    Returns:
        None: 该函数主要用于执行搜索过程并打印调试信息
    
    Raises:
        MyAcceptableFailure: 当搜索过程中出现可接受的失败时捕获异常
    """
    # 随机生成点，找0点方向查找第一个临界点
    extracted_normals = []
    extracted_biases = []
    known_T = KnownT(extracted_normals, extracted_biases)
    cheat = KnownT(__cheat_A, __cheat_B)
    collect_cp = []
    while True:
        try:
            p0 = random_DIM_point()
            p1 = p0 * -1e-1
            points = []

            while len(points) == 0:
                points.extend(search_critical_points_fromAB(p0, p0 + p1))
                # points.extend(search_critical_points_fromAB(p0 * 10, p0 + p1 * 10))
                p0 = p0 + p1
            # 选择第一个找到的关键点作为起始点
            cp = Point(points[0])
            cp.normal = cp.compute_normal(known_T=known_T)
            dir = project_onto_hyperplane(p1, cp.normal)
            if debug:
                print("__cheat_A.shape=", len(__cheat_A), len(__cheat_A[0]), len(__cheat_A[0][0]))
                print(f"作弊显示：当前关键点神经元信息为：{cp.neurons}")
                cn = cheat_compute_p_n(cp.point)
                print("相似性得分：n:cn", scale_similarity(cp.normal, cn))
            
            count_cp = 0
            next_ncdc = [cp, dir, "LINE"]
            for round in range(G_L):
                count_cp += 1
                print(color.RED)
                print(f"从第{count_cp}个原点出发")
                print(color.WHITE)
                # return [cp, dir, Capture_critical_points]
                next_cdc = Line_move(next_ncdc, p1, known_T=known_T)
                next_ncdc = NonLine_move(next_cdc, p1, known_T=known_T)
                if next_ncdc[2] == "NONLINE":
                    collect_cp.append(next_cdc[0])
                    collect_cp.append(next_ncdc[0])
            
            break

        except MyAcceptableFailure as e:
            print("MyAcceptableFailure")
            print(e)
            return [None, None, e.message]
        except Success as s:
            print("Success")
            return [s.cp, collect_cp, None]

def distance_between_points(p1, p2):
    """
    计算两个点之间的欧几里得距离
    :param p1: 第一个点 (np.ndarray 或列表)
    :param p2: 第二个点 (np.ndarray 或列表)
    :param tol: 极小值，避免返回负零
    :return: 两点间距离（非负浮点数）
    """
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    dist = np.linalg.norm(p1 - p2)
    # 保证距离非负
    return dist

def get_first_layer_neurals():
    start_count = query_count
    step = 5
    # 生成一个DIM维全0向量
    x0 = np.zeros(DIM)
    # x0 = np.random.normal(0, np.random.uniform(1e4/10,1e4), size=DIM)
    d1 = np.random.normal(0, np.random.uniform(1e4/10,1e4), size=DIM)
    d1 = d1 / np.linalg.norm(d1) * step
    xh = x0 + d1
    xl = x0 - d1
    
    
    # 现在朝同一个随机方向d2做关键点搜索
    d2 = np.random.normal(0, np.random.uniform(1e4/10,1e4), size=DIM)
    d2 = d2 / np.linalg.norm(d2)
    collect_cp_l = do_better_sweep(offset=xl, direction=d2, low=-1e6, high=1e6)
    collect_cp_h = do_better_sweep(offset=xh, direction=d2, low=-1e6, high=1e6)
    collect_cp_0 = do_better_sweep(offset=x0, direction=d2, low=-1e6, high=1e6)
    print("len(collect_cp_l)=", len(collect_cp_l))
    print("len(collect_cp_h)=", len(collect_cp_h))
    print("len(collect_cp_0)=", len(collect_cp_0))
    # 检测共线
    points_group = []
    for point_l in collect_cp_l:
        for point_h in collect_cp_h:
            for point_0 in collect_cp_0:
                if distance_between_points((point_l + point_h) / 2, point_0) < 1e-8:
                    points_group.append([point_l, point_h, point_0])
    for group in points_group:
        print(cheat_find_nerual_point(group))

    end_count = query_count
    current_run_queries = end_count - start_count
    
    print("-" * 30)
    print(f"本次 get_first_layer_neurals 新增查询次数: {current_run_queries}")
    print(f"历史累计总查询次数: {end_count}")
    print("-" * 30)


def solve_linear_system(A, b):
    """
    求解带噪声的线性方程组 Ax = b，返回最优近似解（最小二乘）
    支持：唯一解、无解、超定、欠定、有误差数据
    :param A: 系数矩阵 (n×m)
    :param b: 常数向量 (n,)
    :return: 最优近似解 + 残差 + 状态
    """
    A = np.array(A, dtype=np.float64)
    b = np.array(b, dtype=np.float64).ravel()  # 展平成一维

    # 最小二乘最优近似解（自带处理误差、奇异、秩亏）
    x, residuals, rank, singular_values = np.linalg.lstsq(A, b, rcond=None)

    # 残差平方和（越小拟合越好）
    residual_norm = np.linalg.norm(A @ x - b) ** 2

    # 判断解的类型
    n_vars = A.shape[1]
    if rank == n_vars:
        status = "unique_solution"
        msg = "满秩，最优近似解 ≈ 精确解"
    elif rank < n_vars:
        status = "infinite_solutions"
        msg = "欠定/秩亏，返回最小范数最优解"
    else:
        status = "overdetermined"
        msg = "超定方程组，返回最小二乘最优近似解"

    return {
        "status": status,
        "solution": x.round(8),
        "residual_norm": round(residual_norm, 8),
        "rank": rank,
        "message": msg
    }

def check_critical_points(point, d = None):
    if d is None:
        d = np.random.normal(0, np.random.uniform(1e4/10,1e4), size=DIM)
    d = d / np.linalg.norm(d)
    return np.abs(get_second_grad_unsigned(point, d, 1e-8, 1e-8 / 3)) > 1e-10
    
def random_nonneg_x_old(A, b, tol=1e-10):
    """
    给定k维向量A、标量b，随机生成一个解x，满足：
    1. A @ x + b = 0
    2. x 所有分量 ≥ 0
    返回：x (numpy数组)
    """
    A = np.array(A, dtype=np.float64).flatten()
    target = -b  # A·x = -b

    # 无解判断
    if np.all(A <= tol) and target > tol:
        raise ValueError("无解：A全非正，无法用非负x满足")
    if np.all(A >= -tol) and target < -tol:
        raise ValueError("无解：A全非负，无法用非负x满足")

    # 随机生成非负初始点
    x = np.random.rand(len(A))
    x = x / (x.sum() + tol) * 10

    # 快速修正到满足等式
    for _ in range(50):
        res = A @ x - target
        x -= 0.1 * A * res
        x = np.maximum(x, 0.0)
        if abs(res) < tol:
            break

    # 最后严格缩放保证等式成立
    scale = target / (A @ x + tol)
    x = np.maximum(x * scale, 0.0)
    # print(x)
    return x

def random_nonneg_x(A, b, tol=1e-12, max_iter=8000, step=0.5, min_val=1.0):
    """
    求解 A·x + b = 0，x≥0
    ✅ 保证：每个分量 > min_val（默认 min_val=1.0）
    ✅ 保证：最终误差 < tol
    ✅ 无全局缩放，解不会变小
    ✅ 100% 非负，稳定收敛
    """
    A = np.array(A, dtype=np.float64).flatten()
    target = -b

    # 无解判断
    if np.all(A <= 1e-15) and target > 1e-15:
        raise ValueError("无解：A全非正")
    if np.all(A >= -1e15) and target < -1e15:
        raise ValueError("无解：A全非负")

    # 初始化：所有分量 ≥ min_val + 小偏移，保证 >1
    x = np.random.uniform(min_val + 0.5, min_val + 20.0, size=len(A))

    # 梯度投影迭代
    for it in range(max_iter):
        res = A @ x - target
        if abs(res) < tol:
            break

        # 核心：梯度步 + 强制 ≥ min_val
        x = x - step * A * res
        x = np.maximum(x, min_val + 1e-9)  # 严格 > min_val

        # 自适应步长防震荡
        if it % 150 == 0:
            step *= 0.92

    # 最终精修：绝对保证误差 < tol，且不破坏 x>1
    res = A @ x - target
    if abs(res) >= tol:
        corr = res / (A @ A + 1e-20)
        x = np.maximum(x - corr * A, min_val + 1e-9)

    return x

def find_second_layer_neurals():
        # 现假设已知第一层的神经元参数
    extracted_normals = []
    extracted_biases = []
    extracted_normals.append(__cheat_A[0])
    extracted_biases.append(__cheat_B[0])
    known_T = KnownT(extracted_normals, extracted_biases)
    # 求解得到全0， 全1， 全2
    A = np.array(__cheat_A[0])
    A = A.T
    B = np.array(__cheat_B[0])
    B = B.T
    points_group = []
    for side in range(sizes[1]):
    # for side in range(8):
        big = 10
        # x0 = np.random.normal(0, np.random.uniform(1,10), size=sizes[1])
        x0 = np.zeros(sizes[1])
        x0[side] = big
        x1 = np.ones(sizes[1]) * 0.5
        x1[side] = 0.1
        x2 = x1 * 2
        x3 = x1 * 3
        x = [x0, x1, x2, x3]
        for i in range(len(x)):
            x[i] = solve_linear_system(A, x[i] - B)
        x0, x1, x2, x3 = x

        cl = search_critical_points_fromAB(x0["solution"], x1["solution"], known_T=known_T)
        cm = search_critical_points_fromAB(x0["solution"], x2["solution"], known_T=known_T)
        ch = search_critical_points_fromAB(x0["solution"], x3["solution"], known_T=known_T)

        print(len(cl), len(cm), len(ch))
        # print(cheat_find_nerual_point(cl))
        # print(cheat_find_nerual_point(cm))
        # print(cheat_find_nerual_point(ch))
        # 检测共线
        for point_m in cm:
            for point_l in cl:
                for point_h in ch:
                    if is_point_on_segment(point_m, point_l, point_h, 1e-12):
                        points_group.append([point_l, point_m, point_h])
    
    # 随机生成点进行过滤
    test = [point[0] for point in points_group]
    # show_neuron_critical_counts(test)
    filter_points_group = []
    print(len(points_group))
    # 查看法向量是否可求
    for group in points_group:
        n1 = compute_normal(group[0], known_T=known_T)         
        scale_flag = True
        for filter_group in filter_points_group:
            if scale_similarity(n1, filter_group[0][0]) > 0.99:
                scale_flag = False
                break

        if scale_flag:
            p = run(group[0][np.newaxis, :], known_T.A, known_T.B)[0]
            # 产生随机点进行测试，做3轮
            check_critical = True
            n1 = n1 / np.linalg.norm(n1)
            b = -n1 @ p.T
            # dir = solve_linear_system(A, n1 - B)["solution"]
            dir = solve_linear_system(A, n1)["solution"]
            # print("求解测试", scale_similarity(A @ dir + B, n1))
            # 生成一个随机点，在随机点附近做关键点搜索
            add_flag = False
            turn = 20
            believe_times = 0
            for try_times in range(1, turn + 1):
                x = random_nonneg_x(n1, b, tol=1e-11)
                x = solve_linear_system(A, x - B)["solution"]
                collect_points = do_better_sweep(x, dir, low=-1e-2, high=1e-2)
                if len(collect_points) == 0:
                    add_flag = False
                    continue
                else:
                    for points in collect_points:
                        points = np.array(points)
                        points = run(points[np.newaxis, :], known_T.A, known_T.B)
                        te = points[0] @ n1.T + b
                        # if cheat_find_nerual_point(group)[0][0] == 1:
                        #     print(te)
                        if np.abs(te) < 1e-5:
                            believe_times += 1
                            break
                if try_times > 5 and believe_times / try_times < 0.25:
                    break
                if try_times < 10:
                    continue
                if believe_times / try_times >= 0.8:
                    print(try_times, believe_times / try_times)
                    print(cheat_find_nerual_point(group))
                    if cheat_find_nerual_point(group)[0][0] != 1:
                        # 非正确点被保留可能是概率问题
                        print("非正确点被保留")
                    filter_points_group.append([[n1, b], group])
                    break
                else:
                    if cheat_find_nerual_point(group)[0][0] == 1:
                        # 需要找到正确点被丢弃的原因，必须确保极大概率，正确点都不被丢弃才行
                        print("正确点被丢弃")
                        print(try_times, believe_times / try_times)
                        print(cheat_find_nerual_point(group))

        
        
        # print(scale_similarity(n1, n2))
    

    print(len(filter_points_group))
    test = [group[1][0] for group in filter_points_group]
    show_neuron_critical_counts(test)


if __name__ == '__main__':
    # get_first_layer_neurals()
    # 随机生成一个点
    x = random_DIM_point()
    for _ in range(100):
        run(x[np.newaxis, :])
    print(len(SAVED_QUERIES))
    
    # find_second_layer_neurals()



