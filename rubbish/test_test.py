from src.analysis_point import *
import numpy as np
from src.global_vars import __cheat_A, __cheat_B
from src.global_vars import *
from src.find_witnesses import *
from src.hyperplane_normal import *
from itertools import product

def random_DIM_point(DIM = DIM):
    # 随机生成一个点
    arr = np.random.randint(0, 2, size=DIM, dtype=np.int32)
    arr = 2 * arr - 1  # 0→-1，1→1
    arr = arr / np.linalg.norm(arr)
    arr = arr.astype(np.float64)
    return arr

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

def merge_normal(n1, n2):
    """
    合并两个含NaN的等维法向量：
    1. 先找到两者有效位的比例k，把n2缩放到和n1同一尺度
    2. 按位合并：优先保留非NaN值，同一位置都有效则取平均
    3. 返回合并后的向量
    """
    n1 = np.asarray(n1, dtype=float)
    n2 = np.asarray(n2, dtype=float)
    
    # 确保维度一致
    assert n1.shape == n2.shape, "n1 和 n2 维度必须相同"
    
    # 计算有效位比例（复用你现有逻辑）
    valid_mask = ~np.isnan(n1) & ~np.isnan(n2)
    if np.any(valid_mask):
        a_valid = n1[valid_mask]
        b_valid = n2[valid_mask]
        non_zero_mask = np.abs(a_valid) > 1e-9
        if np.any(non_zero_mask):
            a_final = a_valid[non_zero_mask]
            b_final = b_valid[non_zero_mask]
            k = b_final / a_final
            k_med = np.median(k)
            # 把 n2 缩放到 n1 的尺度
            n2_scaled = n2 * (1.0 / k_med)
        else:
            n2_scaled = n2
    else:
        n2_scaled = n2

    # 开始合并
    merged = np.full_like(n1, np.nan)
    for i in range(len(n1)):
        val1 = n1[i]
        val2 = n2_scaled[i]
        
        val1_ok = not np.isnan(val1)
        val2_ok = not np.isnan(val2)
        
        if val1_ok and val2_ok:
            merged[i] = (val1 + val2) / 2.0
        elif val1_ok:
            merged[i] = val1
        elif val2_ok:
            merged[i] = val2
        # 都NaN则保持NaN
    
    return merged

def scale_similarity_nan(a, b):
    """
    计算两个数组的「k倍关系相似度」
    只比对两个数组都不为 NaN 的部分
    要求：有效重合位必须 ≥2 个，否则 score=0
    返回：score (0~1)，越接近1越成比例
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    
    # 只保留两个都不是 NaN 的位置
    valid_mask = ~np.isnan(a) & ~np.isnan(b)
    
    # 无有效数据 或 只有1个有效位 → 直接返回0
    valid_count = np.sum(valid_mask)
    if valid_count < 2:
        return 0.0
    
    a_valid = a[valid_mask]
    b_valid = b[valid_mask]
    
    # 避免除0
    non_zero_mask = np.abs(a_valid) > 1e-9
    if not np.any(non_zero_mask):
        return 0.0
    
    a_final = a_valid[non_zero_mask]
    b_final = b_valid[non_zero_mask]
    
    # 计算每个位置的比例 k_i = b/a
    k = b_final / a_final
    
    # 用中位数作为标准 k（抗干扰）
    k_med = np.median(k)
    
    # 计算所有 k 与中位数的偏差
    rel_error = np.abs(k - k_med) / (np.abs(k_med) + 1e-9)
    
    # 转换成相似度：误差越小 → 得分越高
    score = np.exp(-np.mean(rel_error))
    return score

def ratio_normalize(possible_matrix_rows):
    """
    可以合并含nan的权重
    输入：多个相似的权重
    输出：归一化权重+基准维度+误差
    """
    # We get a set of a bunch of numbers
    # a1 b1 c1 d1 e1 f1 g1 
    # a2 b2 c2 d2 e2 f2 g2
    # such that some of them are nan
    # We want to compute the pairwise ratios ignoring the nans

    now = time.time()
    ratio_evidence = [[[] for _ in range(possible_matrix_rows.shape[1])] for _ in range(possible_matrix_rows.shape[1])]

    for row in possible_matrix_rows:
        for i in range(len(row)):
            for j in range(len(row)):
                ratio_evidence[i][j].append(row[i]/row[j])

    if len(ratio_evidence) > 100:
        ratio_evidence = np.array(ratio_evidence, dtype=np.float32)
    else:
        ratio_evidence = np.array(ratio_evidence, dtype=np.float64)
        
    medians = np.nanmedian(ratio_evidence, axis=2)
    errors = np.nanstd(ratio_evidence, axis=2) / np.sum(~np.isnan(ratio_evidence), axis=2)**.5
    errors += 1e-2 * (np.sum(~np.isnan(ratio_evidence), axis=2) == 1)
    errors /= np.abs(medians)
    errors[np.isnan(errors)] = 1e6

    ratio_evidence = medians

    last_nan_count = 1e8
    last_total_cost = 1e8

    while (np.sum(np.isnan(ratio_evidence)) < last_nan_count or last_total_cost < np.sum(errors)*.9) and False:
        last_nan_count = np.sum(np.isnan(ratio_evidence))
        last_total_cost = np.sum(errors)
        print('.')
        print("Takenc", time.time()-now)
        print('nan count', last_nan_count)
        print('total cost', last_total_cost)

        cost_i_over_j = ratio_evidence[:,:,np.newaxis]
        cost_j_over_k = ratio_evidence
        cost_i_over_k = cost_i_over_j * cost_j_over_k
        del cost_i_over_j, cost_j_over_k
        print(cost_i_over_k.shape, cost_i_over_k.dtype)

        error_i_over_j = errors[:,:,np.newaxis]
        error_j_over_k = errors
        error_i_over_k = error_i_over_j + error_j_over_k

        best_indexs = np.nanargmin(error_i_over_k,axis=1)
        best_errors = np.nanmin(error_i_over_k,axis=1)
        del error_i_over_j, error_j_over_k, error_i_over_k

        cost_i_over_k_new = []
        for i in range(len(best_indexs)):
            cost_i_over_k_new.append(cost_i_over_k[i].T[np.arange(len(best_indexs)),best_indexs[i]])

        cost_i_over_k = np.array(cost_i_over_k_new)
        
        which = best_errors<errors
        ratio_evidence = cost_i_over_k*which + ratio_evidence*(1-which)
        errors = best_errors


    # Choose the column with the fewest nans to return
    nancount = np.sum(np.isnan(ratio_evidence), axis=0)

    #print("Column nan count", nancount)
    
    column_ok = np.min(nancount) == nancount

    best = (None, np.inf)

    cost_i_over_j = ratio_evidence[:,:,np.newaxis]
    cost_j_over_k = ratio_evidence
    cost_i_over_k = cost_i_over_j * cost_j_over_k
    
    cost_i_j_k = cost_i_over_k
    # cost from i through j to k
    
    for column in range(len(column_ok)):
        if not column_ok[column]:
            continue

        quality = np.nansum(np.abs(cost_i_j_k[:,column,:] - ratio_evidence))
        #print('q',quality)
        if quality < best[1]:
            best = (column, quality)

    column, best_error = best
    
    return ratio_evidence[:,column], column, best_error


def get_second_grad_unsigned_line(x, direction, eps):
    """
    Same as the above but batched so it's more efficient.
    """
    mask = np.array([1,1,-2])
    x = np.array([x + direction * eps,
                  x - direction * eps,
                  x])

    out = run(x)
    return np.dot(out.flatten(), mask)/eps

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


def compute_xy(point, known_T = None):

    # 首先计算point点处在known_T影响下的输出
    x = run(point[np.newaxis,:], known_T.A, known_T.B)
    # 随机选择一个方向
    d = np.sign(np.random.normal(0,1,point.shape))
    d = d / np.linalg.norm(d)
    eps = 1e-3
    # 检查这里是否可能是个关键点，我们需要一个非关键点
    ratio_val = get_second_grad_unsigned_line(point, d, eps)
    if np.abs(ratio_val) > 1e-8:
        print("该点在超平面附近，建议重新选择点")
        # print(ratio_val)
        # # 因为确定是否为关键点依据的是点距离超平面的距离，所以即便触发这个条件，也只能说明神经元距离平面距离小于eps（0.01）,而非cheat_find_nerual_point使用的1e-7
        print(cheat_find_nerual_point(point[np.newaxis, :], 1e-3))
        # show_neuron_activation_counts([point, point + d * eps, point - d * eps])
        return None
    print("该点不在超平面附近,可以执行下一步")
    # 随机选择N+2维个方向收集方程
    # d_matrix 收集的是在点point附近，各方向投影在输出的投影
    d_matrix = []
    y_matrix = []
    fx = run(point[np.newaxis,:])
    # print(fx[0][0])
    for _ in range(x.shape[1] + 2):
        d = np.sign(np.random.normal(0,1,point.shape))
        d = d / np.linalg.norm(d) * eps
        d_matrix.append(d)
        fxd = run((point + d)[np.newaxis,:])
        y_matrix.append((fxd - fx)[0][0])
    # 这里是d在当前层的值
    compute_d_matrix = known_T.forward_at(point, d_matrix)
    column_is_zero = np.mean(np.abs(compute_d_matrix)<1e-8,axis=0) > .5
    assert np.all((known_T.forward(point, with_relu=True) == 0) == column_is_zero)
    # soln, *rest = np.linalg.lstsq(np.array(h_matrix, dtype=np.float32),
    #                                   np.array(ys, dtype=np.float32), 1e-5)

    # print(compute_d_matrix.shape)
    # print(np.array(y_matrix).shape)
    # for i in range(len(compute_d_matrix)):
    #     print(compute_d_matrix[i])
    #     print(y_matrix[i]) 
    ans = solve_linear_system(compute_d_matrix, y_matrix)
    print(ans)
    soln = ans['solution']
    soln[column_is_zero] = np.nan
    return soln

def find_best_coeffs(arr, target_b, max_error=1e-10):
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
    # for coeffs_tuple in product([1, -1, 0], repeat=n):
    for coeffs_tuple in product([1, 0], repeat=n):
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

if __name__ == "__main__":
    
    a = [1, 2]
    b = [2, 4]
    print(a + b)