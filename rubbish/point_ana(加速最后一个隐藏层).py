from src.analysis_point import *
import numpy as np
from src.global_vars import __cheat_A, __cheat_B
from src.global_vars import *
from src.find_witnesses import *
from src.hyperplane_normal import *
from src.point_class import *
from src.analysis_point import *
import os, sys

def random_DIM_point(DIM = DIM):
    arr = np.random.randint(0, 2, size=DIM, dtype=np.int32)
    arr = 2 * arr - 1
    arr = arr / np.linalg.norm(arr)
    return arr

def show_last_activated_neurons(x):
    std = 1e4
    # num = 100000
    # x = np.random.normal(0, np.random.uniform(std/10,std), size=(num, DIM))
    # show_neuron_activation_counts(x)
    cheat = KnownT(__cheat_A, __cheat_B)
    def deduplicate_matrix(matrix):
        unique_tuples = set(tuple(row) for row in matrix)
        return np.array(list(unique_tuples), dtype=bool)

    def find_all_one_bit_diff(arrays):
        pairs = []
        n = len(arrays)
        for i in range(n):
            for j in range(i + 1, n):
                a = arrays[i]
                b = arrays[j]
                
                # 核心修复：转普通bool再统计不同位
                diff_count = 0
                for x, y in zip(a, b):
                    if bool(x) != bool(y):
                        diff_count += 1
                        if diff_count > 1:  # 提前剪枝，更快
                            break
                
                if diff_count == 1:
                    pairs.append((i, j))
        return pairs
    mask_vectors = [layer > 0 for layer in cheat.get_hidden_layers(x)]
    h = mask_vectors[-3]
    l = mask_vectors[-2]
    group = {}
    for hi, li in zip(h, l):
        key = tuple(li)
        if key not in group:
            group[key] = []
        group[key].append(hi)

    id_list = list(group.keys())  # 改名避免和内置id冲突
    print("共计搜索到", len(id_list), "个线性空间")
    pd = find_all_one_bit_diff(id_list)

    # 去重
    for key in id_list:
        group[key] = deduplicate_matrix(group[key])

    # 安全打印：先判断有没有找到对
    if len(pd) > 0:
        # 先给每一对记录【不同位位置】，再按位置从小到大排序
        pair_info = []
        for idx0, idx1 in pd:
            key0 = id_list[idx0]
            key1 = id_list[idx1]
            # 找到不同位
            diff_bit = -1
            for bit in range(len(key0)):
                if key0[bit] ^ key1[bit] == 1:
                    diff_bit = bit
                    break
            pair_info.append((diff_bit, idx0, idx1))

        # 按不同位从小到大排序
        pair_info.sort(key=lambda x: x[0])

        # 按顺序打印
        for print_idx, (diff_bit, idx0, idx1) in enumerate(pair_info):
            key0 = id_list[idx0]
            key1 = id_list[idx1]
            print("===== 第", print_idx, "对 =====", "第", diff_bit, "位不同")
            print("A 对应的 key：", key0)
            print("A 数据：")
            c1 = [0] * len(group[key0][0])
            for g1 in group[key0]:
                for j in range(len(group[key0][0])):
                    if g1[j]:
                        c1[j] += 1
            print(c1)
            print("-" * 30)
            print("B 对应的 key：", key1)
            print("B 数据：")
            c1 = [0] * len(group[key1][0])
            for g1 in group[key1]:
                for j in range(len(group[key1][0])):
                    if g1[j]:
                        c1[j] += 1
            print(c1)
    else:
        print("未找到只有1位不同的数组对")


def old():
        # for i in l:
    #     i = tuple(i)
    #     # print(group[i])
    # print(len(group))
    # # mask_vectors = deduplicate_matrix(mask_vectors)

    # # mask_vectors = deduplicate_matrix(mask_vectors)
    # z = []
    # for i in mask_vectors:
    #     t = ""
    #     for j in i:
    #         if j: t += "1"
    #         else: t += "0"
    #     z.append(t)
    # z = sorted(z)
    # for i in z: print(i)
    # print(len(z))
    # # show_neuron_activation_counts(x)
    # show_neuron_activation_counts(x)
    # knownT = KnownT(__cheat_A[0:-1], __cheat_B[0:-1])
    # critical_points = sweep_for_critical_points(PARAM_SEARCH_AT_LOCATION, knownT)
    # p = []
    # for i in range(2000):
    #     p.append(next(critical_points))
    # show_neuron_critical_counts(p)
    pass

def cheat_find_nerual_point(points, known_T = None):
    """
    输入：检测到point
    输出：point对应的神经元层和序号
    经实验发现，使用非作弊方法得到的关键点，因为阈值的关系，可能无法使用本函数求出有效的神经元层和需要
    """
    points = np.array(points)
    res = []
    if known_T is None:
        known_T = KnownT(__cheat_A, __cheat_B)
    for point in points:
        temp_tol = CHEAT_CHECK_ZERO_TOL
        turn = []
        x = point
        for i, (a, b) in enumerate(zip(known_T.A, known_T.B)):
            x = matmul(x, a, b)
            mask = (x < temp_tol) & (x > - temp_tol) 
            if np.any(mask):
                turn.append([i, np.where(mask)[0][0]])
                # res.append([i, np.where(mask)[0][0]])
                # print(x)
                # break
            if i < len(sizes) - 2:
                x = x * (x > 0)
            # temp_tol *= 10

        res.extend(turn)

    # if len(res) == 0:
    #     return [None]
    return res

def compute_normal(point, known_T = None):
        # EPS越大越能忽略误差值的影响，但是也可能因为越过超平面造成结果错误
        normal = None
        for EPS in [GRAD_EPS, GRAD_EPS/10, GRAD_EPS/100]:
        # for EPS in [GRAD_EPS/100, GRAD_EPS/1000]:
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
        # normal = normal / np.linalg.norm(normal)
        # self.normal = normal
        return normal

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

class Color:
    RED = '\033[91m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    PURPLE = '\033[95m'
    CYAN = '\033[96m'
    RESET = '\033[0m'
    WHITE = '\033[97m'

def compute_xy(point, known_T = None):

    # 首先计算point点处在known_T影响下的输出
    x = run(point, known_T)
    pass


color = Color()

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

def compute_last_layer_normal(cri_points, known_T = None, LAYER = len(sizes) - 2):
    """
    输入：激活层最后一层关键点
    输出：最后一层关键点对应的权重
    """
    cri_points = np.array(cri_points)
    # 检测维度，只接受点列
    assert len(cri_points.shape) == 2
    # 存放已经计算出的部分权重，以及一个用于分类最后一层神经元的
    
    partial_weights = None
    partial_biases = None
    if LAYER == 0:
        COUNT = neuron_count[LAYER+1] * 3
    else:
        COUNT = neuron_count[LAYER+1] * np.log(sizes[LAYER+1]) * 3


    # type: [(ratios, critical_point)]
    this_layer_critical_points = []

    classify_points = []
    merge_times = []
    partial_weights = []
    partial_biases = []
    def check_fn(point):
        # 这里用来检验该点是不是该层其他神经元的关键点
        if len(partial_weights) == 0:
            return True
        hidden = matmul(known_T.forward(point, with_relu=True), partial_weights.T, partial_biases)
        if np.any(np.abs(hidden) < 1e-4):
            return False
        
        return True
    
    print(f"正在破解最后一层神经元")
    # 因为我们只攻击最后一层，所以可以简化一些，前层神经元的过滤我们在外面已经做过了
    for point in cri_points:
        # 计算权重
        normal = compute_normal(point, known_T)
        # 和已经存在的关键点进行过滤合并
        add_new = True
        for i in range(len(partial_weights)):
            score = scale_similarity_nan(normal, partial_weights[i][0])
            # 因为分数都比较小，所以分数要求应该高一些，0.99或更低都发现了把两个神经元点搞混的情况
            if score > 0.999:
                # if cheat_find_nerual_point(classify_points[i][0][np.newaxis,:]) !=  cheat_find_nerual_point(point[np.newaxis,:]):
                #     print("Error")
                #     print(cheat_find_nerual_point(classify_points[i][0][np.newaxis,:]))
                #     print(cheat_find_nerual_point(point[np.newaxis,:]))
                #     print(score)
                add_new = False
                partial_weights[i].append(normal)
                classify_points[i].append(point)
                merge_times[i] += 1
                break
        # 若此前并未存在关键点
        if add_new:
            partial_weights.append([normal])
            classify_points.append([point])
            merge_times.append(1)
    for i in range(len(partial_weights)):
        partial_weights[i], cl, err = ratio_normalize(np.array(partial_weights[i]))
    # 即使是同一神经元上的点，因为合并的位置不重复，或者计算误差，也会导致不一致，我们需要根据合并次数来选择一些正确的权重
    merge_filter_normal = []
    merge_filter_points = []
    merge_filter_times = []
    for i in range(len(merge_times)):
        if merge_times[i] > 7:
            merge_filter_normal.append(partial_weights[i])
            merge_filter_points.append(classify_points[i])
            merge_filter_times.append(merge_times[i])
    
    print("根据合并次数合并得到的权重数量", len(merge_filter_normal))
    print("合并次数", merge_filter_times)
    # for i in range(len(merge_filter_normal)):
    #     print("-"*10)
    #     print(cheat_find_nerual_point(merge_filter_points[i])[0], merge_times[i])
    #     score = scale_similarity_nan(merge_filter_normal[i], 
    #                                      __cheat_A[cheat_find_nerual_point(merge_filter_points[i])[0][0]].T[cheat_find_nerual_point(merge_filter_points[i])[0][1]])
    #     print(merge_filter_normal[i])
    #     if score > 0.9:
    #         print(score)
    #     else:
    #         print(color.RED, score, color.RESET)
    #         print("检查之前收集的点，测试其计算的法向量")
    #         for point in merge_filter_points[i]:
    #             n = compute_normal(point, known_T)
    #             score = scale_similarity_nan(n, __cheat_A[cheat_find_nerual_point(point[np.newaxis, :])[0][0]].T[cheat_find_nerual_point(point[np.newaxis, :])[0][1]])
    #             print(score)
    #             print(cheat_find_nerual_point(point[np.newaxis, :]))
    #             print(n)
    #         os.system("pause")
            
        

    print("内部进行一次合并")
    for _ in range(3):
        merged_list = []
        merged_points = []

        for i in range(len(merge_filter_normal)):
            current_w = merge_filter_normal[i]
            current_p = merge_filter_points[i]
            # 找已经合并列表里最相似的
            best_idx = -1
            best_score = 0.0
            for j in range(len(merged_list)):
                score = scale_similarity_nan(current_w, merged_list[j])
                if score > best_score:
                    best_score = score
                    best_idx = j
            
            # 相似阈值 >0.9 就合并（和你前面逻辑保持一致）
            if best_idx >= 0 and best_score > 0.8:
                merged_list[best_idx] = merge_normal(merged_list[best_idx], current_w)
                merged_points[best_idx].extend(current_p)
            else:
                merged_list.append(current_w)
                merged_points.append(current_p)

        # 覆盖回去
        partial_weights = merged_list
        classify_points = merged_points
    # =================================================================

    print(__cheat_A[1].shape)
    print("合并后组件数量:", len(partial_weights))
    num = []
    for i in range(len(partial_weights)):
        print("-"*10)
        print(partial_weights[i])
        score = scale_similarity_nan(partial_weights[i], __cheat_A[cheat_find_nerual_point(classify_points[i])[0][0]].T[cheat_find_nerual_point(classify_points[i])[0][1]])
        if score > 0.9:
            print(score)
        else:
            print(color.RED, score, color.RESET)
        # print(scale_similarity_nan(partial_weights[i], __cheat_A[cheat_find_nerual_point(classify_points[i])[0][0]].T[cheat_find_nerual_point(classify_points[i])[0][1]]))
        num.append(int(cheat_find_nerual_point(classify_points[i])[0][1]))
        print(cheat_find_nerual_point(classify_points[i])[0])
    print("合并后组件数量:", len(partial_weights))
    print(sorted(num))
    # 现在利用求解的partial_weights的某个轴，给定一个点，计算这个点所在线性区域该层神经元的激活状态
    # 假设我们还没有完全破解该层的权重，里面某些参数为nan
    partial_weights = np.array(partial_weights)
    # 找到某个全部值不为nan的列
    non_nan_columns = np.sum(np.isnan(partial_weights), axis=0) == 0
    select_col = None
    for col in range(len(non_nan_columns)):
        if non_nan_columns[col]:
            select_col = col
            break
    print("选择列", select_col)
    # 随机生成一个点
    test_point = random_DIM_point()


    exit()
    # while True:
    #     print(f"这一轮迭代，我有{len(this_layer_critical_points)}个关键点")

    #     def reuse_critical_points():
    #         # 复用关键点
    #         for witness in critical_points:
    #             yield witness
        
    #     # this_layer_critical_points包含关键点和对应权重参数
    #     # type (normal, point)
    #     this_layer_critical_points.extend(gather_ratios(reuse_critical_points(), known_T, check_fn,
    #                                                      1, COUNT))

    #     print("Query count after that search:", query_count)
    #     # print("And now up to ", len(this_layer_critical_points), "critical points")

    #     ## filter out duplicates
    #     filtered_points = []

    #     # Let's not add points that are identical to onees we've already done.
    #     for i,(ratio1,point1) in enumerate(this_layer_critical_points):
    #         # 过滤掉重复的关键点（判断依据是距离过近，阈值1e-10）
    #         for ratio2,point2 in this_layer_critical_points[i+1:]:
    #             if np.sum((point1 - point2)**2)**.5 < 1e-10:
    #                 break
    #         else:
    #             filtered_points.append((ratio1, point1))
        
    #     this_layer_critical_points = filtered_points
    #     print(f"过滤掉重复点后，我们的临界点数量下降至{len(this_layer_critical_points)}个")
        

    #     print("Start trying to do the graph solving")
    #     try:
    #         # x[0] = normal, x[1] = point
    #         critical_groups, extracted_normals = graph_solve([x[0] for x in this_layer_critical_points],
    #                                                          [x[1] for x in this_layer_critical_points],
    #                                                          neuron_count[LAYER+1],
    #                                                          LAYER=LAYER,
    #                                                          debug=True)
    #         # 这里是一个大的true循环，只有graph_solve成功时才会break
    #         break
    #     except GatherMoreData as e:
    #         # print("Graph solving failed because we didn't explore all sides of at least one neuron")
    #         # print("Fall back to the hyperplane following algorithm in order to get more data")
    #         # GatherMoreData：某些神经元信息不够
    #         # AcceptableFailure：图解失败，需要更多的点，例如组件数量为0
    #         print("求解失败，我们至少有一个神经元信息无法探索，回退到超平面搜索算法获取更多信息")
            
    #         def mine(r):
    #             while len(r) > 0:
    #                 print("Yielding a point")
    #                 yield r[0]
    #                 r = r[1:]
    #             print("No more to give!")
    
    #         prev_T = KnownT(known_T.A[:-1], known_T.B[:-1])
            
    #         _, more_critical_points = sign_recovery.solve_layer_sign(prev_T, known_T.A[-1], known_T.B[-1], mine(e.data),
    #                                                                  LAYER-1, already_checked_critical_points=True,
    #                                                                  only_need_positive=True)

    #         print("Add more", len(more_critical_points))
    #         this_layer_critical_points.extend(gather_ratios(more_critical_points, known_T, check_fn,
    #                                                          LAYER, 1e6))
    #         print("Done adding")
            
    #         COUNT = neuron_count[LAYER+1]
    #     except AcceptableFailure as e:
    #         print("AcceptableFailure：图解失败，需要更多的点")
    #         # raise AcceptableFailure(partial_solution=(np.array(resulting_rows), resulting_examples))
    #         COUNT = neuron_count[LAYER+1]
    #         if 'partial_solution' in dir(e):
    #             # 如果partial_solution存在，对应两种情况，一个是所有组件都未还原，一种是组件部分还原，
    #             if len(e.partial_solution[0]) > 0:
    #                 partial_weights, corresponding_examples = e.partial_solution
    #                 print(f"组件成功还原{partial_weights.shape[0]}，组件的维数为{partial_weights.shape[1]}")
    #                 # print("Got partial solution with shape", partial_weights.shape)
    #                 if CHEATING:
    #                     print("Corresponding to", np.argmin(np.abs(cheat_get_inner_layers([x[0] for x in corresponding_examples])[LAYER]),axis=1))
    
    #                 partial_biases = []
    #                 for weight, examples in zip(partial_weights, corresponding_examples):
    #                     # 这里是利用已经还原的权重，和对应的关键点，计算偏置
    #                     hidden = known_T.forward(examples, with_relu=True)
    #                     # print("hidden", np.array(hidden).shape)
    #                     bias = -np.median(np.dot(hidden, weight))
    #                     partial_biases.append(bias)
    #                 partial_biases = np.array(partial_biases)
                    
                
    # print("每组关键点的数量", [len(x) for x in critical_groups])
    
    # point_per_class = [x[0] for x in critical_groups]

    # extracted_normals = np.array(extracted_normals).T

    # # Compute the bias because we know wx+b=0
    # # 利用wx+b=0,计算偏置
    # extracted_bias = [matmul(known_T.forward(point_per_class[i], with_relu=True), extracted_normals[:,i], c=None) for i in range(neuron_count[LAYER+1])]

    # # Don't forget to negate it.
    # # That's important.
    # # No, I definitely didn't forget this line the first time around.
    # extracted_bias = -np.array(extracted_bias)

    # # For the failed-to-identify neurons, set the bias to zero
    # extracted_bias *= np.any(extracted_normals != 0,axis=0)[:,np.newaxis]
        

    # if CHEATING:
    #     # Compute how far we off from the true matrix
    #     real_scaled = A[LAYER]/A[LAYER][0]
    #     extracted_scaled = extracted_normals/extracted_normals[0]
        
    #     mask = []
    #     reorder_rows = []
    #     for i in range(len(extracted_bias)):
    #         which_idx = np.argmin(np.sum(np.abs(real_scaled - extracted_scaled[:,[i]]),axis=0))
    #         reorder_rows.append(which_idx)
    #         mask.append((A[LAYER][0,which_idx]))
    
    #     print('matrix norm difference', np.sum(np.abs(extracted_normals*mask - A[LAYER][:,reorder_rows])))
    # else:
    #     mask = [1]*len(extracted_bias)
    

    # return extracted_normals, extracted_bias, mask

if __name__ == "__main__":
    # 假设只有最后一个激活层未查找
    known_T = KnownT(__cheat_A[0:-2], __cheat_B[0:-2])
    no_find = KnownT([], [])
    cheat = KnownT(__cheat_A, __cheat_B)
    # 查找这个激活层的神经元
    critical_points = sweep_for_critical_points(PARAM_SEARCH_AT_LOCATION, known_T)
    collect_points = []
    for point in range(30000):
        collect_points.append(next(critical_points))

    # 目前我们只研究破解最后一个隐藏层
    # 因此我们只保留最后一个隐藏层的关键点以及倒数第二个隐藏层的关键点作为备用
    filter_collect_points_1 = []
    filter_collect_points_2 = []
    message = []
    for point in collect_points:
        # 采用排除法
        # 暂时先抛掉秩不够点
        # print("检查秩")
        count = []
        temp = known_T.get_hidden_layers(point[np.newaxis, :])
        for i in temp:
            mask3 = [j > 0 for j in i[0]]
            count.append(np.sum(mask3))
        if count[-1] != np.min(count): continue

        layer = cheat_find_nerual_point(point[np.newaxis, :], known_T)
        if len(layer) == 0:
            filter_collect_points_1.append(point)
        elif layer[0][0] == len(__cheat_A) - 3:
            filter_collect_points_2.append(point)
            message.extend(cheat_find_nerual_point(point[np.newaxis, :]))
    
    # print(len(filter_collect_points_1), len(filter_collect_points_2))
    compute_last_layer_normal(filter_collect_points_1, known_T)



    # for point in filter_collect_points_7:
    #     ms = [cheat_find_nerual_point(point[np.newaxis, :])]
    #     c1 = [layer > 0 for layer in cheat.get_hidden_layers(point)][-3]
    #     b1 = ""
    #     for i in c1:
    #         if i: b1 += "1"
    #         else: b1 += "0"
    #     ms.append(b1)
    #     # ms.append([layer > 0 for layer in cheat.get_hidden_layers(point)][-2])
    #     message.append(ms)

    # 过滤掉message中的重复项
    seen = set()
    unique_message = []
    for item in message:
        # 把列表/数组转成可哈希的元组
        key = (str(item[0]), item[1])
        if key not in seen:
            seen.add(key)
            unique_message.append(item)
    message = unique_message

    for point in range(len(message)):
        if point % 10 ==0:
            os.system('pause')
        for j in message[point]:
            print(j)


    # os.system('pause')

    # for _ in range(5):
    #     offset = np.random.normal(0, np.random.uniform(1e6/10,1e6), size=DIM)
    #     a = [layer > 0 for layer in cheat.get_hidden_layers(offset)][-3]
    #     b = [layer > 0 for layer in cheat.get_hidden_layers(offset)][-2]
    #     print(a)
    #     print(b)
    #     if (b[0] and not b[1]):
    #         os.system('pause')









    # 统计一下最后一层的临界点上一层的激活模式
    # x = filter_collect_points_7[0]
    # # mask_vectors = [layer > 0 for layer in cheat.get_hidden_layers(x)]
    # print("选择一个关键点x")
    # print("对应神经元", cheat_find_nerual_point(x[np.newaxis, :]))
    # print("计算法向量", compute_normal(x, known_T=known_T))
    
    # # print(mask_vectors[-3])
    # # 先让x沿随机方向找关键点, col_0朝1个方向，col_1朝另1个方向
    # col_0 = do_better_sweep(offset=x, direction=x, known_T=known_T, low=0, high=1e4)
    # col_1 = do_better_sweep(offset=x, direction=x, known_T=known_T, low=-1e4, high=0)
    # f_col_0 = []
    # f_col_1 = []
    # count = 0
    # for i in [i[0] == 7 for i in cheat_find_nerual_point(col_0)]:
    #     if i:
    #         f_col_0.append(col_0[count])
    #     count += 1
    # print("沿方向0探索临界点，找到点数量=", len(f_col_0))
    # for i in [i[0] == 7 for i in cheat_find_nerual_point(col_1)]:
    #     if i:
    #         f_col_1.append(col_1[count])
    #     count += 1
    # print("沿方向1探索临界点，找到点数量=", len(f_col_1))

    # count = 0
    # print("沿方向0探索边界点")
    # for p in f_col_0:
    #     print("第", count, "个点对应神经元", cheat_find_nerual_point(p[np.newaxis, :]))
    #     print("神经元掩码\n", [layer > 0 for layer in cheat.get_hidden_layers(p)][-3])
    #     # print("对应法向量", compute_normal(p, known_T=known_T))
    #     count += 1
    # print("沿方向1探索边界点")
    # count = 0
    # for p in f_col_1:
    #     print("第", count, "个点对应神经元", cheat_find_nerual_point(p[np.newaxis, :]))
    #     print("神经元掩码\n", [layer > 0 for layer in cheat.get_hidden_layers(p)][-3])
    #     # print("对应法向量", compute_normal(p, known_T=known_T))
    #     count += 1


    # for i in col:
    #     if cheat_find_nerual_point(i[np.newaxis, :])[0][0] == 7:
    #         f_col.append(i)
    # print(cheat_find_nerual_point(f_col))
    
    # collect_points = [i for i in collect_points if i[-1][0] == len(sizes) - 2]
    # print(cheat_find_nerual_point(collect_points))
    # show_neuron_critical_counts(collect_points)

