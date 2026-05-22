"""
生成一个关键点类
"""
from src.utils import matmul, KnownT, check_quality, SAVED_QUERIES, run
from src.analysis_point import *
from src.layer_recovery import *
import numpy as np
from src.hyperplane_normal import *

def scale_similarity(a, b):
    """
    计算两个数组的「k倍关系相似度」
    返回：score (0~1)，越接近1越成比例
    """
    # a = np.array(a, dtype=float)
    # b = np.array(b, dtype=float)
    
    # 避免除0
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

class Point:
    def __init__(self, point):
        self.point = point[np.newaxis,:]
        self.neurons = cheat_find_nerual_point(self.point)
        self.y = run(self.point)
        self.normal = None
        # 猜测当前的层
        self.guess_layer = None
        # 上一个找到的神经元
        self.last_neuron = None

    def show(self):
        print("点坐标：")
        print(self.point)
        print("对应神经元：")
        # print(self.neurons)
        print(f"第{self.neurons[0][0]}层第{self.neurons[0][1]}个神经元激活")

    def compute_normal(self, point = None, known_T = None):
        # EPS越大越能忽略误差值的影响，但是也可能因为越过超平面造成结果错误
        if point is None:
            point = self.point[0]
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
    
    def compute_normal2(self, known_T = None):
        normal = get_ratios_lstsq2([self.point[0]], self.normal, known_T, eps=GRAD_EPS)[0].flatten()
        normal = normal / np.linalg.norm(normal)
        # self.normal = normal
        return normal
    
    def compute_normal3(self, known_T = None):
        # 先用方法1提取法向量,再用方法2提升精度
        n1 = self.compute_normal(known_T)
        n2 = self.compute_normal2(known_T)
        # 判断相似性
        score = scale_similarity(n1, n2)
        if score > 1 - 1e-2:
            self.normal = n2
        return self.normal



    def compute_normal_by_more_data(self, known_T):
        pass

    def update_neuron(self):
        self.neurons = cheat_find_nerual_point(self.point)
        return self.neurons

    def compute_project_onto_hyperplane(self, k):
        """
        计算向量 k 在以 n 为法向量的超平面 M 上的投影
        """
        if hasattr(self, 'normal') == False:
            self.compute_normal()
        
        # 点积 k·n
        dot_kn = np.dot(k, self.normal)
        # 法向量模长平方 n·n
        dot_nn = np.dot(self.normal, self.normal)
        # 投影公式
        k_proj = k - (dot_kn / dot_nn) * self.normal
        return k_proj
    
    def append_new_point(self, point):
        # 追加新的同类点
        self.point = np.vstack((self.point, point))


class MyAcceptableFailure(Exception):
    def __init__(self, *args, **kwargs):
        super().__init__(*args)
        self.message = args[0] if args else ""
        for k,v in kwargs.items():
            setattr(self, k, v)
        def __str__(self):
        # 打印时输出消息字符串
            return self.message


class Success(Exception):
    def __init__(self, *args, **kwargs):
        super().__init__(*args)
        for k,v in kwargs.items():
            setattr(self, k, v)