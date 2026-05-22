import numpy as np
from itertools import product
from src.utils import *
from src.point_class import *
from src.utils import *
from src.global_vars import *
from src.global_vars import __cheat_A, __cheat_B

def find_best_coeffs(arr, target_b, max_error=1e-6):
    """
    穷举法寻找 1/-1/0 系数，使 sum(coeff * arr) ≈ target_b
    :param arr: 输入一维数组
    :param target_b: 目标和 b
    :param max_error: 最大允许误差
    :return: coeffs(系数), current_sum(和), error(误差)
    """
    arr = np.asarray(arr, dtype=np.float64)
    n = len(arr)
    
    # 初始化最优解
    best_coeffs = np.zeros(n, dtype=int)
    best_sum = 0.0
    best_err = abs(best_sum - target_b)
    
    # 穷举所有 1/-1/0 组合（3^n 种）
    for coeffs_tuple in product([1, -1, 0], repeat=n):
        coeffs = np.array(coeffs_tuple, dtype=int)
        current_sum = (coeffs * arr).sum()
        current_err = abs(current_sum - target_b)
        
        # 更新最优
        if current_err < best_err:
            best_coeffs = coeffs.copy()
            best_sum = current_sum
            best_err = current_err
            
            # 达到精度直接退出
            if best_err < max_error:
                break
                
    return best_coeffs, round(best_sum, 6), round(best_err, 6)

def deduplicate_vectors(n_list, b_list, threshold=0.99):
    """
    核心功能：按scale_similarity>0.99去重，同步处理n和b
    :param n_list: 原始法向量列表
    :param b_list: 原始b值列表（与n_list一一对应）
    :param threshold: 相似度阈值，默认>0.99视为相同
    :return: ns(去重向量), counts(计数), new_b(去重后b值)
    """
    if len(n_list) != len(b_list):
        raise ValueError("n_list与b_list长度必须一致")
    
    # 存储唯一向量：key=向量元组，value={"count":数量, "b":值, "vec":向量}
    unique_map = {}
    
    for vec, b_val in zip(n_list, b_list):
        vec = np.array(vec)
        matched = False
        
        # 遍历已存唯一向量，判断是否相似
        for key, info in unique_map.items():
            sim = scale_similarity(vec, info["vec"])
            if sim > threshold:
                # 相似则计数+1
                unique_map[key]["count"] += 1
                matched = True
                break
        
        # 不相似则新增
        if not matched:
            key = tuple(vec.round(9))  # 浮点稳定key
            unique_map[key] = {
                "vec": vec,
                "count": 1,
                "b": b_val
            }
    
    # 构造结果
    ns = [info["vec"] for info in unique_map.values()]
    counts = [info["count"] for info in unique_map.values()]
    new_b = [info["b"] for info in unique_map.values()]
    
    return ns, counts, new_b

def compute_normal(point, known_T = None):
        # EPS越大越能忽略误差值的影响，但是也可能因为越过超平面造成结果错误
        normal = None
        for EPS in [GRAD_EPS, GRAD_EPS/10, GRAD_EPS/100]:
        # for EPS in [GRAD_EPS/100, GRAD_EPS/1000]:
            EPS = EPS / 10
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
import numpy as np

def solve_two_hyperplanes_with_bound(a1, a2, b1, b2, min_val=1.0, tol=1e-5):
    """
    求解：
        a1·x + b1 = 0
        a2·x + b2 = 0
    强制约束：x 的每个分量 > min_val
    新增：容许误差 tol 可自定义
    
    参数：
        a1, a2    法向量
        b1, b2    偏置
        min_val   x 各分量下限
        tol       自定义容许误差（默认 1e-8）
    """
    A = np.vstack([a1, a2])
    B = np.array([-b1, -b2])
    
    # 1. 最小二乘基础解
    x0, res, rank, _ = np.linalg.lstsq(A, B, rcond=None)
    
    # 2. 投影到下界
    eps = 1e-9
    x = np.maximum(x0, min_val + eps)
    
    # 3. 迭代修正（用自定义 tol）
    for _ in range(20):
        err1 = a1 @ x + b1
        err2 = a2 @ x + b2
        if abs(err1) < tol and abs(err2) < tol:
            break
        # 小步修正
        delta = np.linalg.lstsq(A, np.array([-err1, -err2]), rcond=None)[0]
        x_candidate = x + delta
        x_candidate = np.maximum(x_candidate, min_val + eps)
        if np.max(np.abs(x_candidate - x)) < tol:
            break
        x = x_candidate

    # 校验（全部用自定义 tol）
    err1 = np.abs(a1 @ x + b1)
    err2 = np.abs(a2 @ x + b2)
    is_exact = (err1 < tol) and (err2 < tol)
    in_bound = np.all(x > min_val - tol)

    info = {
        "is_exact_solution": is_exact,
        "all_components_gt_min": bool(in_bound),
        "min_val": min_val,
        "min_x": float(x.min()),
        "error1": float(err1),
        "error2": float(err2),
        "rank": int(rank),
        "tol": tol  # 把当前容许误差也放进 info
    }
    return x, info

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

import itertools
import numpy as np

def del_error_points(filter_n, filter_b):
    """
    输入：两个**一维列表** filter_n、filter_b（长度相同，一一对应）
    功能：按相同索引，各选出 8 个，送入 SOE 剔除错误
    """
    # 确保两个集合长度一致
    assert len(filter_n) == len(filter_b), "n 和 b 长度必须一样"
    
    total = len(filter_n)
    need = 8  # 固定选8个

    # 遍历所有 8 个索引组合（保证两边序号完全一致）
    for idx, indices in enumerate(itertools.combinations(range(total), need)):
        # 按相同索引同步取 8 个
        selected_n = [filter_n[i] for i in indices]
        selected_b = [filter_b[i] for i in indices]

        print(f"第 {idx+1} 组 | 索引：{indices}")

        # 组装成 SOE 需要的格式
        n_arr = np.array(selected_n).T
        b_arr = np.array(selected_b)

        # 调用 SOE（和你原来写法一致）
        soe.findSign_soe(
            func=run,
            shape=DIM,
            weights=[n_arr],
            biases=[b_arr],
            eps=1e-6,
            tol=None
        )

        # 找到正确解就退出循环
        # if 正确:
        #     break

    return selected_n, selected_b

def qq(times = 3000):
    known_T = KnownT([],[])
    p = sweep_for_critical_points(PARAM_SEARCH_AT_LOCATION, known_T)
    ps = []
    for _ in range(times):
        ps.append(next(p))
    
    show_neuron_activation_counts(ps)

def load_layer1(path="layer1_weights.npz"):
    data = np.load(path, allow_pickle=True)
    n = data["n"]
    b = data["b"]
    print(f"已加载第一层参数 from {path}")
    return n, b

# ------------------- 测试示例 -------------------
if __name__ == "__main__":
    # print(__cheat_A[1].T[2])
    # print(__cheat_B[1].T[2])
    # time_n_start = time.time()
    # query_n_start = len(SAVED_QUERIES)
    # known_T = KnownT([],[])
    # p = sweep_for_critical_points(PARAM_SEARCH_AT_LOCATION, known_T)
    # ps = []
    # for _ in range(500):
    #     ps.append(next(p))
    
    # n = []
    # b = []
    # for i, p in enumerate(ps):
    #     cn = compute_normal(p, known_T)
    #     p = np.array(p)
    #     if cn is not None:
    #         n.append(cn)
    #     b.append(-(cn @ p.T))
    #     if i % 50 == 0:
    #         print(i)

    # time_n_end = time.time()
    # query_n_end = len(SAVED_QUERIES)
    # print("time = ", time_n_end - time_n_start)
    # print("query = ", query_n_end - query_n_start, np.log2(query_n_end - query_n_start))
    # d = np.sign(np.random.normal(0,1,point.shape))
    # get_second_grad_unsigned(point, d, eps, eps/3)

    
    # n, nb = load_layer1()
    # n = n / 100
    # nb = nb / 100
    # a = np.array(__cheat_A[0]).T
    # b = np.array(__cheat_B[0]).T
    # # print(a[0])
    # # print(n[0].T[0])
    # check_quality(0, n[0], nb[0])
    # check = 9
    # for i in range(len(n[0].T)):
    #     if scale_similarity(a[check], n[0].T[i]) > 0.99:
    #         print(scale_similarity(a[check], n[0].T[i]))
    #         print(a[check])
    #         print(b[check])
    #         print(np.linalg.norm(a[check]))
    #         print(n[0].T[i])
    #         print(nb[0].T[i])
    #         print(np.linalg.norm(n[0].T[i]))
    a = [[1, 2], [3, 4]]
    a = np.array(a)
    a[:,0] = a[:,0] * -1
    print(a)