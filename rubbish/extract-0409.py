# Copyright 2020 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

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
import copy

import numpy as np

from src.utils import matmul, KnownT, check_quality, SAVED_QUERIES, run
from src.find_witnesses import sweep_for_critical_points
import src.refine_precision as refine_precision
import src.layer_recovery as layer_recovery
import src.sign_recovery as sign_recovery
from src.global_vars import *
import src.soe as soe

#####################################################################
##          MAIN FUNCTION. This is where it all happens.           ##
#####################################################################

def run_full_attack():
    # step 0: 初始化参数
    # 设置全局参数，这些参数用来统计我们调用查询的次数
    global query_count, SAVED_QUERIES
    # 设置一个类，用于存储提取的权重和偏置
    extracted_normals = []
    extracted_biases = []
    known_T = KnownT(extracted_normals, extracted_biases)        
    
    # 逐层还原参数
    for layer_num in range(0,len(A)-1):
    # for layer_num in range(1):
        print("="*60)
        print(f"第{layer_num+1}层参数破解")
        # step 1: 生成一系列关键点
        q1 = len(SAVED_QUERIES)
        time_n_start = time.time()
        query_n_start = len(SAVED_QUERIES)
        critical_points = sweep_for_critical_points(PARAM_SEARCH_AT_LOCATION, known_T)
        # 利用一个点和一条线查找若干个关键点，这里返回值是一个迭代器
        # Extract weights corresponding to those critical points
        extracted_normal, extracted_bias, mask = layer_recovery.compute_layer_values(critical_points,
                                                                                     known_T, 
                                                                                     layer_num)
        time_n_end = time.time()
        query_n_end = len(SAVED_QUERIES)
        # Report how well we're doing
        print(query_n_end - q1, np.log2(query_n_end - q1))
        print("检查提取质量")
        check_quality(layer_num, extracted_normal, extracted_bias)
        
        time_i_start = time.time()
        query_i_start = len(SAVED_QUERIES)
        print("Total query count", query_count) 
        # Now, make them more precise
        print("提升精度")
        """
        利用之前得到的权重，找到一系列关键点，随机采样后使用最小二分法，生成一系列解，采用最优值
        """
        extracted_normal, extracted_bias = refine_precision.improve_layer_precision(layer_num,
                                                                                    known_T, extracted_normal, extracted_bias)
        
        time_i_end = time.time()
        query_i_end = len(SAVED_QUERIES)
        print("Query count", query_count)
        print("检查提升精度后的质量")
        # And print how well we're doing
        check_quality(layer_num, extracted_normal, extracted_bias)

        # New generator
        critical_points = sweep_for_critical_points(1e1)

        # Solve for signs
        # 应该是符号恢复？
        if layer_num == 0 and sizes[1] <= sizes[0]:
            print("恢复第1层的符号方向，并且这是一个收缩的层")
            extracted_sign = sign_recovery.solve_contractive_sign(known_T, extracted_normal, extracted_bias, layer_num)
            # 添加soe符号恢复方法
            # t_weights = copy.deepcopy(extracted_normals)
            # t_biases = copy.deepcopy(extracted_biases)

            # t_weights.append(extracted_normal)
            # t_biases.append(extracted_bias)
            # extracted_sign = soe.findSign_soe(func = run, shape = DIM, weights = t_weights, biases = t_biases, eps=1e-6, tol=1e-8)
            # if new_extracted_sign == extracted_sign:
            #     print("soe方法成功")
            #     extracted_sign = new_extracted_sign
            # else:
            #     print("soe方法失败")


        elif layer_num > 0 and sizes[1] <= sizes[0] and all(sizes[x+1] <= sizes[x]/2 for x in range(1,len(sizes)-1)):
            try:
                print(f"恢复第{layer_num+1}层符号方向，方法与前面一致，但是存在原像无法计算的问题，可能报错")
                extracted_sign = sign_recovery.solve_contractive_sign(known_T, extracted_normal, extracted_bias, layer_num)
                # t_weights = copy.deepcopy(extracted_normals)
                # t_biases = copy.deepcopy(extracted_biases)

                # t_weights.append(extracted_normal)
                # t_biases.append(extracted_bias)
                # new_extracted_sign = soe.findSign_soe(func = run, shape = DIM, weights = t_weights, biases = t_biases, eps=1e-6, tol=None)
                # if new_extracted_sign == extracted_sign:
                #     print("soe方法成功")
                #     extracted_sign = new_extracted_sign
                # else:
                #     print("soe方法失败")

            except AcceptableFailure as e:
                print("Contractive solving failed; fall back to noncontractive method")
                if layer_num == len(A)-2:
                    print("Solve final two")
                    break
                # solve_layer_sign 针对扩张网络设计
                extracted_sign, _ = sign_recovery.solve_layer_sign(known_T, extracted_normal, extracted_bias, critical_points,
                                                                   layer_num,
                                                                   l1_mask=np.int32(np.sign(mask)))
                
        else:
            if layer_num == len(A)-2:
                print("Solve final two")
                break
            
            extracted_sign, _ = sign_recovery.solve_layer_sign(known_T, extracted_normal, extracted_bias, critical_points,
                                                               layer_num,
                                                               l1_mask=np.int32(np.sign(mask)))

        print("Extracted", extracted_sign)
        print('real sign', np.int32(np.sign(mask)))
        time_end = time.time()
        query_end = len(SAVED_QUERIES)
        print("Total query count", query_count)
        print("恢复第一层")
        print("权重恢复用时", time_n_end - time_n_start)
        print("权重恢复查询次数", query_n_end - query_n_start, np.log2(query_n_end - query_n_start))
        print("提升精度用时", time_i_end - time_i_start)
        print("提升精度查询次数", query_i_end - query_i_start, np.log2(query_i_end - query_i_start))
        print("总恢复第1层用时", time_end - time_n_start)
        print("总恢复第1层查询次数", query_end - query_n_start, np.log2(query_end - query_n_start))
        # exit()
        # Correct signs
        extracted_normal *= extracted_sign
        extracted_bias *= extracted_sign
        extracted_bias = np.array(extracted_bias, dtype=np.float64)

        # Report how we're doing
        extracted_normal, extracted_bias = check_quality(layer_num, extracted_normal, extracted_bias, do_fix=True)

        extracted_normals.append(extracted_normal)
        extracted_biases.append(extracted_bias)
        
        


    
    known_T = KnownT(extracted_normals, extracted_biases)

    for a,b in sorted(query_count_at.items(),key=lambda x: -x[1]):
        print('count', b, '\t', 'line:', a, ':', self_lines[a-1].strip())

    # And then finish up
    if len(extracted_normals) == len(sizes)-2:
        # print("Just solve final layer")
        print("恢复最后一层")
        N = int(len(SAVED_QUERIES)/1000) or 1
        ins, outs = zip(*SAVED_QUERIES[::N])
        solve_final_layer(known_T, np.array(ins), np.array(outs))
    else:
        # print("Solve final two")
        print("恢复倒数第二层")
        # solve_final_two_layers会在返回值调用solve_final_layer，把最后一层参数还原
        solve_final_two_layers(known_T, extracted_normal, extracted_bias)


def solve_final_two_layers(known_T, known_A0, known_B0):
    ## Recover the final two layers through brute forcing signs, then least squares
    # 通过暴力破解符号来恢复最后两层，然后使用最小二乘法
    ## Yes, this is mostly a copy of solve_layer_sign. I am repeating myself. Sorry.
    print("暴力破解最后两层符号")
    LAYER = len(sizes)-2
    filtered_inputs = []
    filtered_outputs = []

    # How many unique points to use. This seems to work. Tweak if needed...
    # (In checking consistency of the final layer signs)
    # SAVED_QUERIES 是之前记录的所有查询
    N = int(len(SAVED_QUERIES)/100) or 1
    ins, outs = zip(*SAVED_QUERIES[::N])
    filtered_inputs, filtered_outputs = zip(*SAVED_QUERIES[::N])
    print('Total query count', len(SAVED_QUERIES))
    print("Solving on", len(filtered_inputs))

    inputs, outputs = np.array(filtered_inputs), np.array(filtered_outputs)
    known_hidden_so_far = known_T.forward(inputs, with_relu=True)

    K = sizes[LAYER]
    print("当前层处于倒数第二层，K IS", K)
    # shuf是需要穷举的次数，用list存了所有的可能性
    shuf = list(range(1<<K))[::-1]

    print("Here before start", known_hidden_so_far.shape)

    start_time = time.time()

    extra_args_tup = (known_A0, known_B0, LAYER-1, known_hidden_so_far, K, -outputs)
    def shufpp(s):
        for elem in s:
            yield elem, extra_args_tup

    # Brute force all sign assignments...
    # 暴力破解所有参数
    all_res = pool[0].map(sign_recovery.is_solution, shufpp(shuf))
    # return (res, new_signs, solution), 1
    # all_res 保存判断的所有分数，分数越小越好
    end_time = time.time()

    scores = [r[0] for r in all_res]
    solution_attempts = sum([r[1] for r in all_res])
    total_attempts = len(all_res)

    print("Attempts at solution:", (solution_attempts), 'out of', total_attempts)
    print(f"尝试暴力破解,符号猜测：{solution_attempts},总共尝试次数：{total_attempts}")
    print("Took", end_time-start_time, 'seconds')
    
    std = np.std([x[0] for x in scores])
    print('std',std)
    print('median', np.median([x[0] for x in scores]))
    print('min', np.min([x[0] for x in scores]))
    # 用最好的猜测作为符号
    score, recovered_signs, final = min(scores,key=lambda x: x[0])
    print('recover', recovered_signs)

    known_A0 *= recovered_signs
    known_B0 *= recovered_signs

    out = known_T.extend_by(known_A0, known_B0)

    return solve_final_layer(out, inputs, outputs)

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

# 计时中止
def set_timeout(seconds):
    """
    Set a timeout for the current operation.
    Works on both Windows and Unix/Linux systems.
    """
    if platform.system() == 'Windows':
        # Windows doesn't support signal.SIGALRM, use threading instead
        def timeout_handler():
            print("Timed out.")
            print("I assume something bad happened. Did it?")
            os._exit(2)  # Force exit on Windows
        
        timer = threading.Timer(seconds, timeout_handler)
        timer.daemon = True
        timer.start()
        return timer
    else:
        # Unix/Linux: use signal.SIGALRM
        def handler(signum, frame):
            print("Timed out.")
            print("I assume something bad happened. Did it?")
            exit(2)
        
        signal.signal(signal.SIGALRM, handler)
        signal.alarm(seconds)
        return None
    
        
if __name__ == "__main__":
    # We use mp.Pool to make some of our operations faster
    # Figure out how many threads we can use and create the pool now
    time_start = time.time()
    pool.append(mp.Pool(MPROC_THREADS//4))
    # pool.append(mp.Pool(1))
    # set_timeout(60*60)

    print("START EXTRACTION ATTACK")
    # Make it so
    run_full_attack()
    time_end = time.time()
    print("总用时", time_end - time_start)  
    print("len(SAVED_QUERIES)", len(SAVED_QUERIES), np.log2(len(SAVED_QUERIES)))
