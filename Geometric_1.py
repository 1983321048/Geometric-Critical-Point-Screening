"""
本文档实现功能
快速查找第一层和第二层的神经元，并计算出对应的权重和偏置
"""
import multiprocessing as mp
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
import src.soe as soe
from src.utils import *
import itertools
from src.analysis_point import *
plt.ion()  # 开启交互模式，全局非阻塞
plt.rcParams['figure.max_open_warning'] = 4
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'DejaVu Sans']  # 微软雅黑
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
plt.rcParams['font.family'] = 'sans-serif'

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
            EPS = EPS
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

def compute_normal_64(point, known_T = None):
        # EPS越大越能忽略误差值的影响，但是也可能因为越过超平面造成结果错误
        normal = None
        for EPS in [GRAD_EPS, GRAD_EPS/10, GRAD_EPS/100]:
        # for EPS in [GRAD_EPS/100, GRAD_EPS/1000]:
            EPS = EPS
            # 计算权重参数
            try:
                normal = get_ratios_lstsq_x64(0, [point], [range(DIM)], known_T, eps=EPS)[0].flatten()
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

def compute_normal_test(point, known_T = None):
        # EPS越大越能忽略误差值的影响，但是也可能因为越过超平面造成结果错误
        normal = None
        for EPS in [GRAD_EPS, GRAD_EPS/10, GRAD_EPS/100]:
        # for EPS in [GRAD_EPS/100, GRAD_EPS/1000]:
            EPS = EPS
            # 计算权重参数
            try:
                normal = get_ratios_lstsq_test(0, [point], [range(DIM)], known_T, eps=EPS)[0].flatten()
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

def compute_first_layer_neurals(debug = MYDEBUG):
    # 计算第一层神经元权重和偏置信息
    # 考虑到搜索可能无法发现全部的第一层神经元，即使神经元正确，也可能发生计算错误，并且有极低概率引入错误神经元，因此我们处理多轮
    turn = 0
    collect_n = []
    collect_b = []
    collect_p = []
    start_len = len(SAVED_QUERIES)
    while True:
        turn += 1
        # print(f"查找第一层神经元关键点，第{turn}轮")

        # 还需要对相似的n进行计数
        step = 10
        # 生成一个DIM维全0向量，并且生成两个共线的点xh,xl
        # x0 = np.zeros(DIM)
        x0 = np.random.normal(0, np.random.uniform(1e4/10,1e4), size=DIM)
        x0 = x0 / np.linalg.norm(x0)
        d1 = np.random.normal(0, np.random.uniform(1e4/10,1e4), size=DIM)
        d1 = d1 / np.linalg.norm(d1) * step
        xh = x0 + d1
        xl = x0 - d1
        # print(x0)
        # 现在朝同一个随机方向d2做关键点搜索
        d2 = np.random.normal(0, np.random.uniform(1e4/10,1e4), size=DIM)
        d2 = d2 / np.linalg.norm(d2)
        search_len = 1e6
        collect_cp_l = do_better_sweep(offset=xl, direction=d2, low=-search_len, high=search_len)
        collect_cp_h = do_better_sweep(offset=xh, direction=d2, low=-search_len, high=search_len)
        collect_cp_0 = do_better_sweep(offset=x0, direction=d2, low=-search_len, high=search_len)
        if debug == True:
            print("调试信息")
            print("高线收集到的关键点数量 len(collect_cp_l)=", len(collect_cp_l))
            print("中线收集到的关键点数量 len(collect_cp_h)=", len(collect_cp_h))
            print("低线收集到的关键点数量 len(collect_cp_0)=", len(collect_cp_0))
        # 检测共线
        points_group = []
        
        for point_l in collect_cp_l:
            for point_h in collect_cp_h:
                # for point_0 in collect_cp_0:
                close_p = find_closest_point_on_ordered_line((point_l + point_h) / 2, collect_cp_0)
                if distance_between_points((point_l + point_h) / 2, close_p) < 1e-8:
                    points_group.append([point_l, close_p, point_h])
        
        if debug:
            print("共计发现共线点对:", len(points_group))
            for group in points_group:
                print(cheat_find_nerual_point(group))

        # 计算每个点权重
        knownT = KnownT([],[])
        # 收集计算出的法向量
        for group in points_group:
            x = group[0]
            com_n = compute_normal(x, known_T=knownT)
            com_n = np.array(com_n)
            com_b = -(x @ com_n.T)
            # 三个点理应是同一个神经元，但是因为交点的位置可能存在其他神经元，导致计算错误，因此可以检验一下
            # 如果剩余两个点都不验证正确性，抛掉这个答案
            if np.abs(group[1] @ com_n.T + com_b) > 1e-4 and np.abs(group[2] @ com_n.T + com_b) > 1e-4:
                print("该神经元权重计算可能有误：抛掉该答案，使用group[1]计算权重和偏置")
                x = group[1]
                com_n = compute_normal(x, known_T=knownT)
                com_n = np.array(com_n)
                com_b = -(x @ com_n.T)
                if np.abs(group[2] @ com_n.T + com_b) > 1e-4:
                    print("该神经元权重计算可能有误：抛掉该组点")
                    continue

            # 逐个n与已经存储的n进行相似度比较，只添加不相同的，并统计技术
            is_new_one = True
            for i, (n, count) in enumerate(collect_n):
                if scale_similarity(com_n, n) > 0.999:
                    is_new_one = False
                    collect_n[i][1] += 1
                    collect_p[i].extend(group)
                    break
            
            if is_new_one:
                collect_n.append([com_n, 1])
                collect_b.append(com_b)
                collect_p.append(group)
        
        if len(collect_n) < sizes[1]:
            # 神经元收集不够，继续
            continue
        else:
            # 神经收集足够，甚至含有错误神经元
            count = 0
            # 一组n收集到2个以上，就认为是正确的
            for n, believe_count in collect_n:
                if believe_count >= 2:
                    count += 1

            # 正确的权重已经收集足够，可以结束程序
            if count == sizes[1]:
                # 全部收集完毕
                filter_n = []
                filter_b = []
                filter_p = []
                for i, (n, believe_count) in enumerate(collect_n):
                    if believe_count >= 2:
                        filter_n.append(n)
                        filter_b.append(collect_b[i])
                        filter_p.append(collect_p[i])

                
                end_len = len(SAVED_QUERIES)
                current_run_queries = end_len - start_len
                # 如果不等于第一层神经元，则有问题
                assert len(filter_n) == sizes[1]

                # print("-" * 30)
                # print("第一层神经元权重计算完毕")
                # print(f"本次 compute_first_layer_neurals 新增查询次数: {current_run_queries}")
                # print(f"历史累计总查询次数 (SAVED_QUERIES长度): {end_len}")
                # print("-" * 30)
                return filter_n, filter_b, filter_p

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

def sort_points_along_line(points, direction=None):
    """
    对共线点按直线方向排序
    :param points: 共线点列表，每个点是 np.array / list
    :param direction: 可选，指定方向向量；不填则自动用首尾向量作为方向
    :return: 按方向排好序的点列表
    """
    if len(points) <= 1:
        return points.copy()

    points = np.array(points)
    # 自动取方向：首尾点连线
    if direction is None:
        start_point = points[0]
        end_point = points[-1]
        direction = end_point - start_point

    direction = direction / np.linalg.norm(direction)  # 归一化

    # 计算每个点在方向上的投影（标量），按投影从小到大排序
    projections = np.dot(points, direction)
    sorted_indices = np.argsort(projections)
    sorted_points = points[sorted_indices]

    return sorted_points

def line_intersection(p1, p2, p3, p4, tol=1e-8):
    """
    计算两条直线的交点（支持任意维度，无 np.cross，不报错）
    :param p1: 直线1上点1
    :param p2: 直线1上点2
    :param p3: 直线2上点1
    :param p4: 直线2上点2
    :return: 交点 或 None
    """
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    p3 = np.asarray(p3, dtype=np.float64)
    p4 = np.asarray(p4, dtype=np.float64)

    dir1 = p2 - p1
    dir2 = p4 - p3

    A = np.vstack([dir1, -dir2]).T
    b = p3 - p1

    try:
        t, s = np.linalg.lstsq(A, b, rcond=tol)[0]
    except np.linalg.LinAlgError:
        return None

    intersect = p1 + t * dir1

    # -------------- 修复：不用 cross，用点到直线距离 --------------
    def dist_pt_line(pt, a, vec):
        if np.linalg.norm(vec) < tol:
            return np.linalg.norm(pt - a)
        t_proj = np.dot(pt - a, vec) / np.dot(vec, vec)
        proj = a + t_proj * vec
        return np.linalg.norm(pt - proj)

    err1 = dist_pt_line(intersect, p1, dir1)
    err2 = dist_pt_line(intersect, p3, dir2)

    if err1 > tol or err2 > tol:
        return None

    return intersect

def find_closest_point_on_ordered_line(x, point_m):
            """
            在有序共线点列表 point_m 中，找到与点 x 最近的点
            :param x: 目标点 (np.array / list)
            :param point_m: 已按直线方向排序的点列表
            :param tol: 数值精度
            :return: 最近点 (np.array)
            """
            x = np.asarray(x, dtype=np.float64)
            point_m = np.asarray(point_m, dtype=np.float64)
            
            # 计算所有点到 x 的欧氏距离
            distances = np.linalg.norm(point_m - x, axis=1)
            # 找距离最小的索引
            min_idx = np.argmin(distances)
            
            return point_m[min_idx]

def compute_second_layer_neurals(Aready = KnownT([__cheat_A[0]], [__cheat_B[0]]), debug=MYDEBUG):
        # 现假设已知第一层的神经元参数
    extracted_normals = []
    extracted_biases = []
    extracted_normals.append(Aready.A[0])
    extracted_biases.append(Aready.B[0])
    known_T = Aready
    test_known_T = KnownT([__cheat_A[0]], [__cheat_B[0]])
    # 求解得到全0， 全1， 全2
    A = np.array(Aready.A[0])
    A = A.T
    B = np.array(Aready.B[0])
    B = B.T
    points_group = []
    for side in range(sizes[1]):
    # for side in range(8):
        scale = 1
        big = 1e2 * scale
        # x0 = np.random.normal(0, np.random.uniform(1,10), size=sizes[1])
        x0 = np.ones(sizes[1])
        x0 = x0 * 0.5 * scale
        x0[side] = big
        x1 = np.ones(sizes[1]) * 0.5 * scale
        x1[side] = 0.5  * scale
        x2 = x1 * 2
        x3 = x1 * 3
        x = [x0, x1, x2, x3]
        for i in range(len(x)):
            x[i] = solve_linear_system(A, x[i] - B)
        x0, x1, x2, x3 = x
        # show_neuron_value(x0["solution"])
        cl = search_critical_points_fromAB(x0["solution"], x1["solution"], known_T=known_T)
        cm = search_critical_points_fromAB(x0["solution"], x2["solution"], known_T=known_T)
        ch = search_critical_points_fromAB(x0["solution"], x3["solution"], known_T=known_T)
        print("三条射线分别收集到关键点", len(cl), len(cm), len(ch))


        cm = sort_points_along_line(cm, direction=x2["solution"] - x0["solution"])
        cl = sort_points_along_line(cl, direction=x1["solution"] - x0["solution"])
        ch = sort_points_along_line(ch, direction=x3["solution"] - x0["solution"])
        # 检测共线
        
        
        for point_l in cl:
            for point_h in ch:
                x = line_intersection(point_l, point_h, x0["solution"], x2["solution"], tol = 1e-6)
                # print(x)
                if x is None or len(cm) == 0:
                    continue
                close_p = find_closest_point_on_ordered_line(x, cm)
                if is_point_on_segment(close_p, point_l, point_h, 1e-10):
                    points_group.append([point_l, close_p, point_h])

        if debug:
            print("三条射线分别收集到关键点", len(cl), len(cm), len(ch))
            print(cheat_find_nerual_point(cl))
            print(cheat_find_nerual_point(cm))
            print(cheat_find_nerual_point(ch))
            print("检测到共线的点对:", len(points_group))
                # for point_m in cm:
                #     if is_point_on_segment(point_m, point_l, point_h, 1e-12):
                #         points_group.append([point_l, point_m, point_h])
                #     # 二分法找最快
        # 老版穷举，出错的时候启用
        # for point_l in cl:
        #     for point_h in ch:
        #         for point_m in cm:
                #     if is_point_on_segment(point_m, point_l, point_h, 1e-12):
                #         points_group.append([point_l, point_m, point_h])

    
    # 随机生成点进行过滤
    # test = [point[0] for point in points_group]
    # show_neuron_critical_counts(test)
    
    filter_points_group = []

    # 查看法向量是否可求
    for group in points_group:
        n1 = compute_normal(group[0], known_T=known_T)
        # n1存在求解不出的问题
        if n1 is None:
            print("group[0]无法求解权重，使用group[1]尝试")
            n1 = compute_normal(group[1], known_T=known_T)
            if n1 is None:
                print("group[1]无法求解权重，跳过这组点")
                continue
            
            #利用group[2]检测权重是否正确
            p = group[1] @ known_T.A[0] + known_T.B[0]
            b = -n1 @ p.T
            p = group[2] @ known_T.A[0] + known_T.B[0]
            if np.abs(p @ n1.T + b) > 1e-4:
                print("group[1]点处权重计算有误，抛弃该组点", np.abs(p @ n1.T + b))
                continue
        
        p = group[0] @ known_T.A[0] + known_T.B[0]
        b = -n1 @ p.T
        # 利用group[1],group[2]检测权重是否正确
        p1 = group[1] @ known_T.A[0] + known_T.B[0]
        p2 = group[2] @ known_T.A[0] + known_T.B[0]
        if np.abs(p1 @ n1.T + b) > 1e-4 and np.abs(p2 @ n1.T + b) > 1e-4:
            print("group[0]点处权重计算有误，使用group[1]点代替计算", np.abs(p1 @ n1.T + b), np.abs(p2 @ n1.T + b))
            n1 = compute_normal(group[1], known_T=known_T)
            if n1 is None:
                print("group[1]无法求解权重，跳过这组点")
                continue
            #利用group[2]检测权重是否正确
            p = group[1] @ known_T.A[0] + known_T.B[0]
            b = -n1 @ p.T
            p = group[2] @ known_T.A[0] + known_T.B[0]
            if np.abs(p @ n1.T + b) > 1e-4:
                print("group[1]点处权重计算有误，抛弃该组点", np.abs(p @ n1.T + b))
                continue
        
        if debug:
            print("当前点", cheat_find_nerual_point(group))
            debug_A = __cheat_A[1]
            debug_A = np.array(debug_A).T
            score = scale_similarity(n1, debug_A[cheat_find_nerual_point(group)[0][1]])
            print("当前法向量相似度", score)
            print(n1)
            print(debug_A[cheat_find_nerual_point(group)[0][1]])
            if score < 0.9 and cheat_find_nerual_point(group)[0][0] == 1:
                print("为什么点正确，却求不出正确的法向量呢")
                print("如果用真的去算")
                n1 = compute_normal_test(group[0], known_T=known_T)
                d = np.sign(np.random.normal(0,1,DIM))
                print(scale_similarity(n1, debug_A[cheat_find_nerual_point(group)[0][1]]))
                true_n = compute_normal(group[0], known_T=KnownT([__cheat_A[0]], [__cheat_B[0]]))
                print(scale_similarity(true_n, debug_A[cheat_find_nerual_point(group)[0][1]]))
                show_neuron_value(group[0])
                show_neuron_value(group[0] + d)
                visualize_neuron_critical_points(known_T.get_hidden_layers(group[0]), 1000)
                visualize_neuron_critical_points(known_T.get_hidden_layers(group[0] + d), 1000)
                input("按回车关闭本组图片...")

                plt.close('all')

        # show_neuron_value(group[0])
        # 如果该点之前已经添加，则可以跳过
        scale_flag = True
        for filter_group in filter_points_group:
            if scale_similarity(n1, filter_group[0][0]) > 0.99:
                scale_flag = False
                break

        if scale_flag:
            # p = run(group[0][np.newaxis, :], known_T.A, known_T.B)[0]
            p = group[0] @ known_T.A[0] + known_T.B[0]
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
                x = random_nonneg_x(n1, b, tol=1e-12, min_val=0.15)
                x = solve_linear_system(A, x - B)["solution"]
                collect_points = do_better_sweep(x, dir, low=-1e-2, high=1e-2)
                if len(collect_points) == 0:
                    add_flag = False
                    continue
                if np.abs(get_second_grad_unsigned(x + dir, x, 1e-7, 1e-7 / 3)) > 1e-5:
                    # x可能也是一个关键点，所以尝试检测一下
                    believe_times += 1
                    continue
                else:
                    for points in collect_points:
                        points = np.array(points)
                        # points = run(points[np.newaxis, :], known_T.A, known_T.B)
                        points = points @ known_T.A[0] + known_T.B[0]
                        te = points @ n1.T + b
                        # if cheat_find_nerual_point(group)[0][0] == 1:
                        #     print(te)
                        if np.abs(te) > 1e-2:
                            print("误差较大，可以直接排除")
                            break
                        if np.abs(te) < 1e-5:
                            believe_times += 1
                            break
                if try_times > 5 and believe_times / try_times < 0.25:
                    break
                if try_times < 18:
                    continue
                if believe_times / try_times >= 0.8:
                    if debug:
                        print("测试数，置信度")
                        print(try_times, believe_times / try_times)
                        if cheat_find_nerual_point(group)[0][0] != 1:
                        # 非正确点被保留可能是概率问题
                            print("非正确点被保留")
                        print(cheat_find_nerual_point(group))
                    
                    filter_points_group.append([[n1, b], group])
                    break
                else:
                    if cheat_find_nerual_point(group)[0][0] == 1 and debug:
                        # 需要找到正确点被丢弃的原因，必须确保极大概率，正确点都不被丢弃才行
                        print("正确点被丢弃")
                        print(scale_similarity(n1, __cheat_A[1].T[cheat_find_nerual_point(group)[0][1]]))
                        print(try_times, believe_times / try_times)
                        print(cheat_find_nerual_point(group))

        
        
        # print(scale_similarity(n1, n2))
    

    print("第二层神经元权重计算运行完毕，过滤后剩余权重数：", len(filter_points_group))
    if debug:
        test = [group[1][0] for group in filter_points_group]
        show_neuron_critical_counts(test)
    # [[n1, b], group]
    return filter_points_group


def test1():
    # 用于测量第一层神经元恢复的时间和查询量
    extracted_normals = []
    extracted_biases = []
    knownt = KnownT(extracted_normals, extracted_biases)
    # 搜索足够数量的第一层神经元，并计算法向量和权重
    start_n_time = time.time()
    start_n_queries = len(SAVED_QUERIES)
    # print("现在开始对第一层神经元的权重进行恢复")
    n, b, p = compute_first_layer_neurals()
    n = np.array(n)
    b = np.array(b)
    # 对第一层收集到的权重进行简单测验
    # print("共计收集权重：", len(n))
    # for i in range(len(n)):
    #     print("该权重属于", cheat_find_nerual_point([p[i][0]])[0])
        
    #     print("计算权重与真实值比较：", 
    #           scale_similarity(n[i], __cheat_A[0].T[cheat_find_nerual_point([p[i][0]])[0][1]]))
    
    end_n_time = time.time()
    end_n_queries = len(SAVED_QUERIES)
    n = n.T
    b = b.T

    start_i_time = time.time()
    start_i_queries = len(SAVED_QUERIES)
    check_quality(0, n, b)
    print("Signature Extraction Time：", end_n_time - start_n_time)
    print("Signature Extraction Query：", end_n_queries - start_n_queries, np.log2(end_n_queries - start_n_queries))
    exit()
    # # 精度提升
    # n, b = refine_precision.improve_layer_precision(0, knownt, n, b)
    # end_i_time = time.time()
    # end_i_queries = len(SAVED_QUERIES)
    # check_quality(0, n, b)
    # print(b)
    # print("第一轮神经元权重精校共计用时：", end_i_time - start_i_time)
    # print("第一轮神经元权重精校共计查询：", end_i_queries-start_i_queries)
    # print("现在使用SOE方法开始对第一层神经元的权重进行恢复")

    # start_s_time = time.time()
    # start_s_queries = len(SAVED_QUERIES)
    # extracted_normals.append(n)
    # extracted_biases.append(b)
    # # correct_sign = soe.findSign_soe(func = run, shape = DIM, weights = extracted_normals, biases = extracted_biases, eps=1e-6, tol=1e-6)
    # correct_sign = sign_recovery.solve_contractive_sign(KnownT([], []), n, b, 0)
    
    # end_s_time = time.time()
    # end_s_queries = len(SAVED_QUERIES)
    # print("第一轮神经元权重恢复共计用时：", end_n_time - start_n_time)
    # print("第一轮神经元权重恢复共计查询：", end_n_queries - start_n_queries, np.log2(end_n_queries - start_n_queries))
    # print("第一轮神经元权重精校共计用时：", end_i_time - start_i_time)
    # print("第一轮神经元权重精校共计查询：", end_i_queries-start_i_queries, np.log2(end_i_queries-start_i_queries))
    # print("第一轮神经元符号恢复共计用时：", end_s_time - start_s_time)
    # print("第一轮神经元符号恢复共计查询：", end_s_queries-start_s_queries, np.log2(end_s_queries-start_s_queries))
    # print("第一层神经元权重和符号恢复共计用时：", end_s_time - start_n_time)
    # print("第一层神经元权重和符号恢复共计查询：", end_s_queries - start_n_queries, np.log2(end_s_queries - start_n_queries))
    
    

    # extracted_normals[-1] = extracted_normals[-1] * correct_sign
    # extracted_biases[-1] = extracted_biases[-1] * correct_sign
    


    # # 检测符号恢复的正确性
    # print(correct_sign)
    # # print(extracted_sign)
    # # for i in range(sizes[1]):
    # #     test_n1 = extracted_normals[-1].T
    # #     test_n2 = __cheat_A[0].T
    # #     for test in test_n1:
    # #         if scale_similarity(test, test_n2[i]) > 0.99:
    # #             print(scale_similarity(test, test_n2[i]))
    # #             print(np.sign(test[0]) == np.sign(test_n2[i][0]))
    # #             assert np.sign(test[0]) == np.sign(test_n2[i][0])
    # #             break

    # return extracted_normals[0], extracted_biases[0], p


def test2(knownT = KnownT([__cheat_A[0]], [__cheat_B[0]])):
    # test2()
    # 用于测量第一层神经元恢复的时间和查询量
    # 不引入参数就用真实参数进行测试
    start_n_time = time.time()
    start_n_queries = len(SAVED_QUERIES)
    print("现在开始对第二层神经元的权重进行恢复")
    data = compute_second_layer_neurals(knownT)
    weights = [n_b[0] for n_b, points in data]
    basiss = [n_b[1] for n_b, points in data]
    points = [points for n_b, points in data]
    weights = np.array(weights)
    basiss = np.array(basiss)

    # assert len(weights) == sizes[1]
    # if len(weights) > sizes[1]:
    #     print("还存在少量错误点，需要进一步排除")
    #     indices = del_error_points(weights, basiss)
    #     weights = [weights[i] for i in indices]
    #     basiss = [basiss[i] for i in indices]
    #     points = [points[i] for i in indices]
    
    for i in range(len(points)):
        print("该权重属于", cheat_find_nerual_point(points[i])[0])
        print("计算权重与真实值比较：", 
              scale_similarity(weights[i], __cheat_A[1].T[cheat_find_nerual_point(points[i])[0][1]]))
        # print("该权重的符号属于：", cheat_find_nerual_point(points[i])[1])

    end_n_time = time.time()
    end_n_queries = len(SAVED_QUERIES)
    print("第二轮神经元权重恢复共计用时：", end_n_time - start_n_time)
    print("第二轮神经元权重恢复共计查询：", end_n_queries - start_n_queries)
    

    weights = weights.T
    basiss = basiss.T
    check_quality(1, weights, basiss)
    start_i_time = time.time()
    start_i_queries = len(SAVED_QUERIES)
    weights, basiss = refine_precision.improve_layer_precision(1, knownT, weights, basiss)
    end_i_time = time.time()
    end_i_queries = len(SAVED_QUERIES)
    check_quality(1, weights, basiss)
    print("第二轮神经元权重精校共计用时：", end_i_time - start_i_time)
    print("第二轮神经元权重精校共计查询：", end_i_queries-start_i_queries)
    print("现在使用SOE方法开始对第二层神经元的权重进行恢复")


    start_s_time = time.time()
    start_s_queries = len(SAVED_QUERIES)

    sign_normals = [knownT.A[0]]
    sign_biases = [knownT.B[0]]
    sign_normals.append(weights)
    sign_biases.append(basiss)
    correct_sign = soe.findSign_soe(func = run, shape = DIM, weights = sign_normals, biases = sign_biases, tol=1e-9)
    # correct_sign = sign_recovery.solve_contractive_sign(KnownT([knownT.A[0]], [knownT.B[0]]), weights, basiss, 1)
    # correct_sign = correct_sign
    end_s_time = time.time()
    end_s_queries = len(SAVED_QUERIES)

    print("第二轮神经元权重恢复共计用时：", end_n_time - start_n_time)
    print("第二轮神经元权重恢复共计查询：", end_n_queries - start_n_queries, np.log2(end_n_queries - start_n_queries))
    print("第二轮神经元权重精校共计用时：", end_i_time - start_i_time)
    print("第二轮神经元权重精校共计查询：", end_i_queries-start_i_queries, np.log2(end_i_queries-start_i_queries))
    print("第二轮神经元符号恢复共计用时：", end_s_time - start_s_time)
    print("第二轮神经元符号恢复共计查询：", end_s_queries-start_s_queries, np.log2(end_s_queries - start_s_queries))
    print("第二层神经元权重和符号恢复共计用时：", end_s_time - start_n_time)
    print("第二层神经元权重和符号恢复共计查询：", end_s_queries - start_n_queries, np.log2(end_s_queries - start_n_queries))
    weights = weights * correct_sign
    basiss = basiss * correct_sign
        # 检测符号恢复的正确性
    # print(extracted_sign)

    # 作弊强制恢复符号吧
    # for i in range(sizes[2]):
    #     for j in range(sizes[2]):
    #         if scale_similarity(weights.T[i], __cheat_A[1].T[j]) > 0.99:
    #             print(scale_similarity(weights.T[i], __cheat_A[1].T[j]))

    #             if np.sign(basiss[i]) != np.sign(__cheat_B[1][j]):
    #                 print("符号恢复有误，后续再处理")
    #                 basiss[i] = basiss[i] * -1
    #                 weights[:,i] = weights[:, i] * -1
    #             break
    return weights, basiss, points

def save_layer1(n, b, p, path="layer1_weights.npz"):
    np.savez(path, n=n, b=b, p=p)
    print(f"已保存第一层参数到 {path}")

# 从文件加载 n, b
def load_layer1(path="layer1_weights.npz"):
    data = np.load(path, allow_pickle=True)
    n = data["n"]
    b = data["b"]
    print(f"已加载第一层参数 from {path}")
    return n, b

def solve_final_layer(known_T, inputs, outputs):
    """
    最后一层的恢复比较简单，使用最小二乘法完成，因为没有激活层，也不需要考虑符号方向的问题
    """
    if CHEATING:
        for i,(normal,bias) in enumerate(zip(known_T.A, known_T.B)):
            print()
            print("LAYER", i)
            check_quality(i, normal, bias)
    
    outputs = run(inputs)
    hidden = known_T.forward(inputs, with_relu=True)

    hidden = np.concatenate([hidden, np.ones((hidden.shape[0], 1))], axis=1)

    solution = np.linalg.lstsq(hidden, outputs)

    vector = solution[0]

    At = known_T.A+[vector[:-1]]
    Bt = known_T.B+[vector[-1]]

    # Use temporary directory for cross-platform compatibility
    tmp_dir = "models"
    extracted_file = os.path.join(tmp_dir, "extracted-%s.p"%"-".join(map(str,sizes)))
    real_file = os.path.join(tmp_dir, "real-%s.p"%"-".join(map(str,sizes)))

    print("SAVING", extracted_file)

    pickle.dump([At,
                 Bt],
                open(extracted_file,"wb"))

    from src.global_vars import __cheat_A, __cheat_B
    pickle.dump([__cheat_A, __cheat_B],
                open(real_file,"wb"))


    def loss(x):
        return (run(x, inner_A=At, inner_B=Bt)-run(x, inner_A=__cheat_A, inner_B=__cheat_B))
    ls = []
    for _ in range(1):
        print(_)
        inp = np.random.normal(0, 1, (100000, A[0].shape[0]))
        ls.extend(loss(inp).flatten())

    print("\n\n")

    print("Finally we are done.\n")
    
    print('Maximum logit loss on the unit sphere',np.max(np.abs(ls)))
    print("\nfin")


def full_attack(stop_layer = len(sizes) - 1):
    # 打印一些摘要信息
    print("全轮攻击开始")
    print("模型架构", sizes)
    print("输入维度", DIM)

    extracted_normals = []
    extracted_biases = []
    aleady_collect_critical_points = []
    known_T = KnownT(extracted_normals, extracted_biases)
    for layer_num in range(0, stop_layer):
        print("开始对第", layer_num + 1, "层进行恢复")
        
        if layer_num == 0:
            # 使用test1()计算
            normal, basis, points = test1()
            print("这里将权重顺序更改，方便对比参数恢复效果，不影响实际攻击")
            sort_n = []
            sort_b = []
            sort_p = []
            for i in range(sizes[1]):
                for j in range(sizes[1]):
                    if cheat_find_nerual_point([points[j][0]])[0][1] == i:
                        sort_n.append(normal[:,j])
                        sort_b.append(basis[j])
                        sort_p.append(points[j])
                        break

            normal = np.array(sort_n).T
            basis = np.array(sort_b)
            points = sort_p

            # 缩放参数
            scale = []
            for dir_id in range(sizes[1]):
                # 选择一个临界点，计算其原点的距离
                # 计算dir1在n[dir_id]上的投影的模
                distance = np.linalg.norm(vector_projection(points[dir_id][0], normal[:, dir_id]))
                # print(distance)
                scale.append(np.abs(basis[dir_id] / distance))
            
            normal = normal / scale
            basis = basis / scale
            

            # 检查参数质量
            check_quality(0, normal, basis)
            # 利用真实函数，检测符号恢复情况
            # print(basis)
            # print(__cheat_B[0])
            # for i in range(len(basis)):
            #     if np.sign(basis[i]) != np.sign(__cheat_B[0][i]):
            #         print("符号恢复有误，后续再处理")
            #         basis[i] = basis[i] * -1
            #         normal[:,i] = normal[:,i] * -1
            #     assert np.sign(basis[i]) == np.sign(__cheat_B[0][i])
            print("恢复的偏置")
            print(basis)
            print("真实偏置")
            print(__cheat_B[0])
            print("ratio")
            for i in range(len(basis)):
                print(basis[i] / __cheat_B[0][i], end=" ")
            # 保存参数供测试
            # save_layer1(normal, basis, points, "layer1_weights.npz")
            extracted_normals.append(normal)
            extracted_biases.append(basis)
            known_T = KnownT(extracted_normals, extracted_biases)
            aleady_collect_critical_points.extend(points)
        elif layer_num == len(sizes)-2:
            print("恢复最后一层")
            N = int(len(SAVED_QUERIES)/1000) or 1
            ins, outs = zip(*SAVED_QUERIES[::N])
            solve_final_layer(known_T, np.array(ins), np.array(outs))
        elif layer_num == 1:
            normal, basis, points = test2(known_T)
            extracted_normals.append(normal)
            extracted_biases.append(basis)
            known_T = KnownT(extracted_normals, extracted_biases)
        





if __name__ == '__main__':
    # seed = None
    test1()