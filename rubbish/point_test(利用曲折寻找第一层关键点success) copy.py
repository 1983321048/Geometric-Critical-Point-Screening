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


def Line_move_old(message, known_T = None, debug = MYDEBUG):
    """
    线性移动部分, 这是原始版，我想做下修改，这个作为原版备份
    """
    cp, dir, word= message
    print(word)
    if word == "NON_LINE":
        cp.normal = cp.compute_normal(known_T=known_T)
    if debug:
        print("当前原点涉及神经元:", cheat_find_nerual_point(cp.point[-1][np.newaxis, :]))
        if cp.normal is not None:
            cn = cheat_compute_p_n(cp.point)
            print("相似性得分：n:cn", scale_similarity(cp.normal, cn))
    
    if cp.normal is not None:
        dir = project_onto_hyperplane(dir, cp.normal)
    else:
        # 能不能沿着dir方向左右移动一点点
        dir = dir / np.linalg.norm(dir)
        test_l = cp.point[0] + dir * 0.05
        test_m = cp.point[0]
        test_h = cp.point[0] + dir * -0.05
        print(cheat_find_nerual_point(test_l[np.newaxis, :]))
        print(cheat_find_nerual_point(test_m[np.newaxis, :]))
        print(cheat_find_nerual_point(test_h[np.newaxis, :]))
        t = search_critical_points_fromAB_slow(test_l, test_h)
        print("此处神经元数量：", len(t))
        print(distance_between_points(t[0], t[1]))
        # show_neuron_activation_counts(t)
        a = compute_normal(test_l, known_T=known_T)
        b = compute_normal(test_h, known_T=known_T)
        if a is not None and b is not None:
            print(scale_similarity(a, b))
        raise Exception("起始轮点无法计算法向量")
    
    # 每次前层STEP_SIZE
    dir = dir / np.linalg.norm(dir) * STEP_SIZE

    count_forword = 0
    Capture_critical_points = []
    while True:
        count_forword += 1
        # 先检测cp的法向量是否存在
        if cp.normal is not None and np.abs(get_second_grad_unsigned(cp.point[-1] + dir, cp.normal, 1e-7, 1e-7 / 3)) > CHECK_ZERO_TOL:
            print("认为这仍是一个关键点，应该继续前进, 保持方向不变", get_second_grad_unsigned(cp.point[-1] + dir, cp.normal, 1e-7, 1e-7 / 3))
            cp.append_new_point(cp.point[-1] + dir)
            print(cheat_find_nerual_point((cp.point[-1])[np.newaxis, :]))
        else:
            Capture_critical_points = search_critical_points_fromAB_slow(cp.point[-1], (cp.point[-1] + dir))
            if Capture_critical_points == []:
                collect_point = do_better_sweep(offset=(cp.point[-1] + dir), direction=cp.normal, low=-1e-5, high=1e-5)
                print("发生明显偏移，偏移值大于1e-7, 此时神经元信息:" ,
                    cheat_find_nerual_point((cp.point[-1] + dir)[np.newaxis,: ]))
                if len(collect_point) > 0:
                    score = [0, 0]
                    for i in collect_point:
                        temp_n = compute_normal(i, known_T=known_T)
                        if scale_similarity(temp_n, cp.normal) >= score[0]:
                            score[0] = scale_similarity(temp_n, cp.normal)
                            score[1] = i
                        print(cheat_find_nerual_point(i[np.newaxis, :]), )
                    cp.append_new_point(score[1])
                    print("最终选择的关键点：", cheat_find_nerual_point(cp.point[-1][np.newaxis, :]))
                    # 修正前进方向
                    dir = cp.point[-1] - cp.point[0]
                    # print("cp首尾距离", distance_between_points(cp.point[-1], cp.point[0]))
                    # temp_n = cp.compute_normal(point = cp.point[-1], known_T=known_T)
                    # if temp_n is not None:
                    #     cp.normal = temp_n
                else:
                    print("尝试搜索附近未能回到原来超平面, 尝试方形搜索")
                    temp = squard_search(cp.point[-1] + dir, dir, cp.normal, 1e-2)
                    print("方形搜索找到点的数量：", len(temp))
                    for i in temp:
                        print(cheat_find_nerual_point(i[np.newaxis, :]))
                    raise Exception("方形搜索未找到合适点")
            else:
                break

        if distance_between_points(cp.point[0], cp.point[-1]) > 100:
            print("实验最后找到的关键点：",
                cheat_find_nerual_point(cp.point[-1][np.newaxis, :]))
            raise Success("已经持续位移超过1000,认为已经发现第一层神经元", cp = cp)

    return [cp, dir, Capture_critical_points]

def Line_move_old2(message, known_T = None, debug = MYDEBUG):
    cp, dir, word= message
    print(word)
    if word == "NON_LINE":
        cp.normal = cp.compute_normal(known_T=known_T)
    if debug:
        print("当前原点涉及神经元:", cheat_find_nerual_point(cp.point[-1][np.newaxis, :]))
        if cp.normal is not None:
            cn = cheat_compute_p_n(cp.point)
            print("相似性得分：n:cn", scale_similarity(cp.normal, cn))
    
    if cp.normal is not None:
        dir = project_onto_hyperplane(dir, cp.normal)
    else:
        # 能不能沿着dir方向左右移动一点点
        # dir = dir / np.linalg.norm(dir)
        # test_l = cp.point[0] + dir * 0.05
        # test_m = cp.point[0]
        # test_h = cp.point[0] + dir * -0.05
        # print(cheat_find_nerual_point(test_l[np.newaxis, :]))
        # print(cheat_find_nerual_point(test_m[np.newaxis, :]))
        # print(cheat_find_nerual_point(test_h[np.newaxis, :]))
        # t = search_critical_points_fromAB_slow(test_l, test_h)
        # print("此处神经元数量：", len(t))
        # # print(distance_between_points(t[0], t[1]))
        # # show_neuron_activation_counts(t)
        # a = compute_normal(test_l, known_T=known_T)
        # b = compute_normal(test_h, known_T=known_T)
        # if a is not None and b is not None:
        #     print(scale_similarity(a, b))
        # raise MyAcceptableFailure("起始轮点无法计算法向量")
        pass
    
    # 每次前层STEP_SIZE
    dir = dir / np.linalg.norm(dir) * STEP_SIZE
    # dir = dir / np.linalg.norm(dir)
    count_forword = 0
    Capture_critical_points = []
    while True:
        count_forword += 1
        # 先检测cp的法向量是否存在
        if cp.normal is not None and np.abs(get_second_grad_unsigned(cp.point[-1] + dir, cp.normal, 1e-7, 1e-7 / 3)) > CHECK_ZERO_TOL:
            cp.append_new_point(cp.point[-1] + dir)
            if debug:
                print("认为这仍是一个关键点，应该继续前进, 保持方向不变", get_second_grad_unsigned(cp.point[-1] + dir, cp.normal, 1e-7, 1e-7 / 3))
                print(cheat_find_nerual_point((cp.point[-1])[np.newaxis, :]))
        else:
            # 检测是否是因为误差导致的偏移
            collect_point = do_better_sweep(offset=(cp.point[-1] + dir), direction=cp.normal, low=-1e-5, high=1e-5)
            print("发生明显偏移，偏移值大于1e-7, 此时神经元信息:" ,
                cheat_find_nerual_point((cp.point[-1] + dir)[np.newaxis,: ]))
            if len(collect_point) > 0:
                score = [0, 0]
                for i in collect_point:
                    temp_n = compute_normal(i, known_T=known_T)
                    if scale_similarity(temp_n, cp.normal) >= score[0]:
                        score[0] = scale_similarity(temp_n, cp.normal)
                        score[1] = i
                    print(cheat_find_nerual_point(i[np.newaxis, :]), )
                cp.append_new_point(score[1])
                print("最终选择的关键点：", cheat_find_nerual_point(cp.point[-1][np.newaxis, :]))
                # 修正前进方向
                dir = cp.point[-1] - cp.point[0]
                dir = dir / np.linalg.norm(dir) * STEP_SIZE
                continue
                # print("cp首尾距离", distance_between_points(cp.point[-1], cp.point[0]))
                # temp_n = cp.compute_normal(point = cp.point[-1], known_T=known_T)
                # if temp_n is not None:
                #     cp.normal = temp_n
            else:
                Capture_critical_points = search_critical_points_fromAB_slow(cp.point[-1], (cp.point[-1] + dir))
            if Capture_critical_points == []:
                print("尝试搜索附近未能回到原来超平面, 尝试方形搜索")
                temp = squard_search(cp.point[-1] + dir, dir, cp.normal, 1e-2)
                print("方形搜索找到点的数量：", len(temp))
                for i in temp:
                    print(cheat_find_nerual_point(i[np.newaxis, :]))
                raise Exception("方形搜索未找到合适点")
            else:
                # 判断进入非线性区域
                break
                

        if distance_between_points(cp.point[0], cp.point[-1]) > 100:
            print("实验最后找到的关键点：",
                cheat_find_nerual_point(cp.point[-1][np.newaxis, :]))
            raise Success("已经持续位移超过1000,认为已经发现第一层神经元", cp = cp)

    return [cp, dir, Capture_critical_points]


def Line_move(message, move_dir, known_T = None, debug = MYDEBUG):
    # 能不能不依赖法向量，减少计算量
    cp, dir, word= message
    print(word)
    if word == "NON_LINE":
        cp.normal = cp.compute_normal(known_T=known_T)
    if cp.normal is None:
        cp.normal = project_onto_hyperplane(move_dir, dir)
    if debug:
        print("当前原点涉及神经元:", cheat_find_nerual_point(cp.point[-1][np.newaxis, :]))
        if cp.normal is not None:
            cn = cheat_compute_p_n(cp.point)
            print("相似性得分：n:cn", scale_similarity(cp.normal, cn))
    
    if cp.normal is not None:
        dir = project_onto_hyperplane(dir, cp.normal)
    else:
        # 能不能沿着dir方向左右移动一点点
        dir = dir / np.linalg.norm(dir)
        test_l = cp.point[0] + dir * 0.05
        test_m = cp.point[0]
        test_h = cp.point[0] + dir * -0.05
        print(cheat_find_nerual_point(test_l[np.newaxis, :]))
        print(cheat_find_nerual_point(test_m[np.newaxis, :]))
        print(cheat_find_nerual_point(test_h[np.newaxis, :]))
        t = search_critical_points_fromAB_slow(test_l, test_h)
        print("此处神经元数量：", len(t))
        # print(distance_between_points(t[0], t[1]))
        # show_neuron_activation_counts(t)
        a = compute_normal(test_l, known_T=known_T)
        b = compute_normal(test_h, known_T=known_T)
        if a is not None and b is not None:
            print(scale_similarity(a, b))
        raise MyAcceptableFailure("起始轮点无法计算法向量")
    
    # 每次前层STEP_SIZE
    dir = dir / np.linalg.norm(dir) * STEP_SIZE
    # dir = dir / np.linalg.norm(dir)
    count_forword = 0
    Capture_critical_points = []
    while True:
        count_forword += 1
        # 先检测cp的法向量是否存在
        if cp.normal is not None and np.abs(get_second_grad_unsigned(cp.point[-1] + dir, cp.normal, 1e-8, 1e-8 / 3)) > CHECK_ZERO_TOL * 10:
            cp.append_new_point(cp.point[-1] + dir)
            if debug:
                print("认为这仍是一个关键点，应该继续前进, 保持方向不变", get_second_grad_unsigned(cp.point[-1] + dir, cp.normal, 1e-8, 1e-8 / 3))
                print(cheat_find_nerual_point((cp.point[-1])[np.newaxis, :]))
        else:
            # 检测是否是因为误差导致的偏移
            collect_point = do_slow_sweep(offset=(cp.point[-1] + dir), direction=cp.normal, low=-1e-5, high=1e-5)
            print("发生明显偏移，偏移值大于1e-7, 此时神经元信息:" ,
                cheat_find_nerual_point((cp.point[-1] + dir)[np.newaxis,: ]))
            if len(collect_point) > 0:
                # score = [0, 0]
                # for i in collect_point:
                #     temp_n = compute_normal(i, known_T=known_T)
                #     if scale_similarity(temp_n, cp.normal) >= score[0]:
                #         score[0] = scale_similarity(temp_n, cp.normal)
                #         score[1] = i
                #     print(cheat_find_nerual_point(i[np.newaxis, :]), )
                # cp.append_new_point(score[1])
                cp.append_new_point(collect_point[0])
                print("最终选择的关键点：", cheat_find_nerual_point(cp.point[-1][np.newaxis, :]))
                # 修正前进方向
                dir = cp.point[-1] - cp.point[0]
                dir = dir / np.linalg.norm(dir) * STEP_SIZE
                continue
                # print("cp首尾距离", distance_between_points(cp.point[-1], cp.point[0]))
                # temp_n = cp.compute_normal(point = cp.point[-1], known_T=known_T)
                # if temp_n is not None:
                #     cp.normal = temp_n
            else:
                Capture_critical_points = search_critical_points_fromAB(cp.point[-1], (cp.point[-1] + dir), return_upto_one=True)
            if Capture_critical_points == []:
                print("尝试搜索附近未能回到原来超平面, 尝试方形搜索")
                temp = squard_search(cp.point[-1] + dir, dir, cp.normal, 1e-2)
                print("方形搜索找到点的数量：", len(temp))
                for i in temp:
                    print(cheat_find_nerual_point(i[np.newaxis, :]))
                raise MyAcceptableFailure("方形搜索未找到合适点")
            else:
                # 判断进入非线性区域
                break
                

        if distance_between_points(cp.point[0], cp.point[-1]) > 300:
            print("实验最后找到的关键点：",
                cheat_find_nerual_point(cp.point[-1][np.newaxis, :]))
            raise Success("已经持续位移超过100,认为已经发现第一层神经元", cp = cp)

    return [cp, dir, Capture_critical_points]

    


def NonLine_move(message, move_dir, known_T = None, debug = MYDEBUG):
    """
    非线性移动部分
    """
    cp, dir, capture = message
    if debug:
        print("进入非线性移动部分")

        print("线性部分末点关联神经元：", 
              cheat_find_nerual_point(cp.point[-1][np.newaxis, :]))
        
        print("捕获关键点数量：", len(capture), "最优值：1")
        print("捕获关键点，利用作弊信息查询可知关联神经元：")
        for point in capture:
            print(cheat_find_nerual_point(point[np.newaxis, :]))
    
    # 取捕获的第一个点
        print("我们选择第一个点做方形查询", cheat_find_nerual_point(capture[0][np.newaxis, :]))
    
    x = capture[0][np.newaxis, :]

    cross_center = []
    for eps in [1e-3]:
        try:
            squard_points = squard_search(x[0], dir, cp.normal, eps)
            if debug:
                print("方形捕获的关键点的数目：", len(squard_points), "下面是作弊获得的关键点所属的神经元")
                for i in squard_points:
                    print(cheat_find_nerual_point(i[np.newaxis, :]))
            
            # 查找过中心的点对
            for i in range(len(squard_points)):
                for j in range(i, len(squard_points)):
                    if is_point_on_segment(x[0], squard_points[i], squard_points[j]):
                        cross_center.append({"dir": squard_points[i] - squard_points[j], "id1": i, "id2": j})
            if len(cross_center) == 0:
                raise MyAcceptableFailure(f"错误：eps={eps}，未找到过中心的点对") 
        except MyAcceptableFailure as e:
            if eps == 1e-3:
                raise MyAcceptableFailure(f"错误：eps={eps},仍未找到过中心的点对")

    if debug:
        print(f"共计有{len(cross_center)}对连线经过中心点")
        for i in cross_center:
            print("过中心点：", 
                  cheat_find_nerual_point(squard_points[i["id1"]][np.newaxis, :]),
                    cheat_find_nerual_point(squard_points[i["id2"]][np.newaxis, :]),
                    "\n序号：", i["id1"], i["id2"])
    
    # 查找与当前方向一致的点对（实际上依然是线性的，只不过因为误差发生了偏移，进入了非线性搜索）
    # 因为可能存在点极为接近的情况，所以需要记录分数
    high_score = 0
    for i in range(len(cross_center)):
        id1 = cross_center[i]["id1"]
        id2 = cross_center[i]["id2"]
        score = scale_similarity(dir, squard_points[id2] - squard_points[id1])
        if score > 0.99 and score > high_score:
            high_score = score
            print("保持方向一致性", id1, id2, scale_similarity(dir, squard_points[id2] - squard_points[id1]))
            if np.dot(move_dir, squard_points[id2] - squard_points[id1]) > 0:
                cp.append_new_point(squard_points[id2])
                # dir = squard_points[t2] - squard_points[t1]
            else:
                cp.append_new_point(squard_points[id1])
                # dir = -(squard_points[t2] - squard_points[t1])
            print("非线性程序判定：当前依旧为线性", cheat_find_nerual_point(cp.point[-1][np.newaxis, :]))
    if high_score != 0:
        return [cp, dir,"LINE"]
    # 现在我们认为与前层神经元超平面碰撞，产生偏移
    # 前侧收集到的其他点对
    # 一旦小空间内关键点足够多，会导致法向量无法计算，因此我们只在小于5个点对时才计算法向量
    if len(cross_center) < 5:
        N = []
        for i in cross_center:
            n1 = compute_normal(squard_points[i["id1"]], known_T)
            n2 = compute_normal(squard_points[i["id2"]], known_T)
            if n1 is not None and n2 is not None:
                score = scale_similarity(n1, n2)
            else:
                score = 0
            N.append([n1, n2, score])
    else:
        N = [[0]*3 for _ in range(len(cross_center))]
        

    # 我们选取过中心点中，法向量相似分数最高的点对
    # 不过可能因为无法计算所有法向量都为空，相似分数均为0
    top = -1
    for i in range(len(cross_center)):
        if N[i][2] >= top:
            top = N[i][2]
            # 判断选择哪个点作为下一轮起始方向
            # 判断i,j哪个点更偏向p1
            print("随机选择一对过中点的方向, 选择分数最高的")
            t1 = cross_center[i]["id1"]
            t2 = cross_center[i]["id2"]

            # print(squard_points[t2] - squard_points[t1])
            if np.dot(move_dir, squard_points[t2] - squard_points[t1]) > 0:
                cp = Point(squard_points[t2])
                dir = squard_points[t2] - squard_points[t1]
            else:
                cp = Point(squard_points[t1])
                dir = -(squard_points[t2] - squard_points[t1])
    
    if top != -1:
        return [cp, dir, "NON_LINE"]

        
            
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

if __name__ == '__main__':
    
    print(color.WHITE)
    # 随机生成一个点
    seed = G_SEED
    np.random.seed(seed)
    random.seed(seed)
    # 循环直到，获取一个第一层神经元的关键点
    count = 0
    zero_point = None
    knownT = KnownT([], [])
    while zero_point is None:
        zero_point, other_point, message = find_first_layer_neurals()
        count += 1

    print("共计运行", count, "次，获得第一层神经元的关键点")
    print("作弊显示")
    # 因为神经元一直在移动存在误差，所以第一个关键点的位置误差最小，后续误差会因为法向量误差而持续增大
    print("神经元信息：", cheat_find_nerual_point(zero_point.point[0][np.newaxis, :]))
    # 沿神经元超平面横向移动，收集第一层和后层神经元
    # 先挑选一个方向
    collect_first_layer_neurals = [[zero_point.point[0], zero_point.normal]]
    collect_other_layer_neurals = []
    n = zero_point.normal
    # 作弊检查一下
    print("法向量与正确法向量相似度计算：", scale_similarity(n, cheat_compute_p_n(zero_point.point)))
    assert scale_similarity(n, cheat_compute_p_n(zero_point.point)) > 0.99
    zjn = generate_orthogonal_basis(n)
    num = []
    count = 0
    while len(collect_first_layer_neurals) < sizes[1]:
        if count < DIM:
            dir = zjn[count]
        else:
            dir = project_onto_hyperplane(random_DIM_point(), n)
        count += 1
        dir = dir / np.linalg.norm(dir)
        # 从zero_point.point[0]开始出发，沿dir移动搜索关键点
        collect_critical_points = do_better_sweep(zero_point.point[0], dir, low=-1e4, high=1e4)
        print("len(collect_first_layer_neurals) = ", len(collect_first_layer_neurals))
        for point in collect_critical_points:
            # 对每个点做方形搜索，检测过中点的一对点
            squard_points = squard_search(point, dir, n)
            for i in range(len(squard_points)):
                for j in range(i + 1, len(squard_points)):
                    if is_point_on_segment(point, squard_points[i], squard_points[j]) and scale_similarity(squard_points[j] - squard_points[i], dir) < 0.9:
                        print("检测到中点的一对点, 并且不与当前方形共线")
                        n1 = compute_normal(squard_points[i], known_T=knownT)
                        n2 = compute_normal(squard_points[j], known_T=knownT)
                        if scale_similarity(n1, n2) > 0.99:
                            print("作弊检验:", cheat_find_nerual_point(squard_points[i][np.newaxis, :]))
                            if np.all([scale_similarity(n1, cp[1]) < 0.9 for cp in collect_first_layer_neurals]):
                                collect_first_layer_neurals.append([squard_points[i], n1])
                                if len(collect_first_layer_neurals) >= sizes[1]:  # 收集到DIM个关键点，则停止
                                    break
                if len(collect_first_layer_neurals) >= sizes[1]:  # 收集到DIM个关键点，则停止
                    break
            if len(collect_first_layer_neurals) >= sizes[1]:  # 收集到DIM个关键点，则停止
                break

        # neural_list = cheat_find_nerual_point(collect_critical_points)
        # 只保留第一层（层号=0）的点
        print("本次收集到关键点", len(collect_critical_points))  
    
    print("共计运行", count)
    for p, n in collect_first_layer_neurals:
        print("作弊显示：", cheat_find_nerual_point(p[np.newaxis, :]))
        # first_layer_points = [
        #     point 
        #     for i, point in enumerate(collect_critical_points)
        #     if neural_list[i][0] == 0
        # ]
    #     collect_first_layer_neurals.extend(first_layer_points)
    # print(cheat_find_nerual_point(collect_first_layer_neurals))


    # # 通过该神经元关键点横向移动得到其他神经元
    # # 生成一个随机点
    # o = []
    # for i in range(DIM * 20):
    #     p = random_DIM_point()
    #     n = zero_point.normal
    #     p1 = project_onto_hyperplane(p, n)
    #     o.extend(do_better_sweep(zero_point.point[0], p1))

    def deduplicate_neuron_list(neuron_list):
        """
        对 [[层号, 神经元序号], ...] 格式的列表去重
        支持普通 int / np.int64
        """
        seen = set()
        result = []
        
        for item in neuron_list:
            # 把 np.int64 转成普通 int，再转成可哈希的元组
            key = tuple(int(x) for x in item)
            
            if key not in seen:
                seen.add(key)
                result.append(item)
        
        return result
    # on = cheat_find_nerual_point(o)
    # on = deduplicate_neuron_list(on)
    # z = []
    # for i in on:
    #     if i[0] == 0:
    #         z.append(i[1])
    # print(sorted(z))
    # knownT = KnownT([], [])
    # t = sweep_for_critical_points(PARAM_SEARCH_AT_LOCATION, knownT)
    # c = []
    # for i in range(200):
    #     c.append(next(t))
    # print(show_neuron_critical_counts(c))
    # t = []
    # for i in range(100):
    #     t.append(random_DIM_point())
    # show_neuron_activation_counts(t)
