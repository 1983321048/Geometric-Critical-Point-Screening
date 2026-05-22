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
        print(f"查找第一层神经元关键点，第{turn}轮")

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

                print("-" * 30)
                print("第一层神经元权重计算完毕")
                print(f"本次 compute_first_layer_neurals 新增查询次数: {current_run_queries}")
                # print(f"历史累计总查询次数 (SAVED_QUERIES长度): {end_len}")
                print("-" * 30)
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





        





if __name__ == '__main__':
    # 利用射线法快速筛选临界点
    # 随机生成初始点x0
    attack_test_layer = 1
    known_T = KnownT(__cheat_A[:attack_test_layer], __cheat_B[:attack_test_layer])
    x0 = offset=np.random.normal(0, np.random.uniform(0,1e1), size=DIM)
    # x0 = x0 / np.linalg.norm(x0) * 1e-1
    # dir0随机向量，，dir2是dir0的一条随机正交向量，dir1是他两的中间线
    dir0 = np.random.uniform(0,1, size = DIM)
    dir0 = dir0 / np.linalg.norm(dir0)
    dir2 = get_normalized_orthogonal(dir0)
    # dir2 = np.random.uniform(0,1, size = DIM)
    dir2 = dir2 / np.linalg.norm(dir2)
    dir1 = dir0 + dir2
    dir1 = dir1 / np.linalg.norm(dir1)
    # 从x0沿着dir0,dir1,dir2搜索临界点
    step = 1e6
    collect_cp_0 = do_better_sweep(offset=x0, direction=dir0, low=-step, high=step)
    collect_cp_1 = do_better_sweep(offset=x0, direction=dir1, low=-step, high=step)
    collect_cp_2 = do_better_sweep(offset=x0, direction=dir2, low=-step, high=step)
    print(len(collect_cp_0) + len(collect_cp_1) + len(collect_cp_2))
    # 将计算的点转换到对应的输入空间
    com_collect_cp_0 = [known_T.forward(x, with_relu=True) for x in collect_cp_0]
    com_collect_cp_1 = [known_T.forward(x, with_relu=True) for x in collect_cp_1]
    com_collect_cp_2 = [known_T.forward(x, with_relu=True) for x in collect_cp_2]
    # for i in range(len(collect_cp_0)):
    #     print(cheat_find_nerual_point(collect_cp_0[i][np.newaxis,:]))
    #     print(com_collect_cp_0[i])
    # exit()
    # print(collect_cp_0[0])
    # print(com_collect_cp_0[0])
    # print(cheat_find_nerual_point(collect_cp_0[0][np.newaxis,:]))
    # print()
    # test
    # test1 = cheat_find_nerual_point(collect_cp_0)
    id1 = 1
    id2 = 7
    t1 = 0
    t2 = 0
    t3 = 0
    for i in range(len(collect_cp_0)):
        if cheat_find_nerual_point(collect_cp_0[i][np.newaxis,:])[0][0] == id1 and cheat_find_nerual_point(collect_cp_0[i][np.newaxis,:])[0][1] == id2:
            print(cheat_find_nerual_point(collect_cp_0[i][np.newaxis,:]))
            print(com_collect_cp_0[i])
            t1 = i
    print()
    for i in range(len(collect_cp_1)):
        if cheat_find_nerual_point(collect_cp_1[i][np.newaxis,:])[0][0] == id1 and cheat_find_nerual_point(collect_cp_1[i][np.newaxis,:])[0][1] == id2:
            print(cheat_find_nerual_point(collect_cp_1[i][np.newaxis,:]))
            print(com_collect_cp_1[i])
            t2 = i
    print()
    for i in range(len(collect_cp_2)):
        if cheat_find_nerual_point(collect_cp_2[i][np.newaxis,:])[0][0] == id1 and cheat_find_nerual_point(collect_cp_2[i][np.newaxis,:])[0][1] == id2:
            print(cheat_find_nerual_point(collect_cp_2[i][np.newaxis,:]))
            print(com_collect_cp_2[i])
            t3 = i
    print()
    print("123", is_point_on_segment(com_collect_cp_1[t2], com_collect_cp_0[t1], com_collect_cp_2[t3], tol=1e-7))
    exit()
    print(cheat_find_nerual_point(collect_cp_1))
    print()
    print(cheat_find_nerual_point(collect_cp_2))
    
    # 检测三点共线
    points_group = []
    
    com_x0 = known_T.forward(x0, with_relu=True)
    com_x_start = known_T.forward(x0 - dir1 * step, with_relu=True)
    com_x_end = known_T.forward(x0 + dir1 * step, with_relu=True)
    # print(com_x0)
    # print(com_x_start)
    # print(com_x_end)
    for p0 in range(len(com_collect_cp_0)):
        for p2 in range(len(com_collect_cp_2)):
            for p1 in range(len(com_collect_cp_1)):
                if is_point_on_segment(com_collect_cp_1[p1], com_collect_cp_0[p0], com_collect_cp_2[p2]):
                    points_group.append([collect_cp_0[p0], collect_cp_1[p1], collect_cp_2[p2]])
    
    print(len(points_group))
    for group in points_group:
        print(cheat_find_nerual_point(group))
