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

import numpy as np

import jax
import optax
import jax.numpy as jnp

from src.global_vars import *
from src.utils import matmul, which_is_zero
from src.find_witnesses import do_better_sweep

def trim(hidden_layer, out, num_good):
    """
    Compute least squares in a robust-statistics manner.
    See Jagielski et al. 2018 S&P
    """
    lst, *rest = np.linalg.lstsq(hidden_layer, out)
    old = lst
    for _ in range(20):
        errs = np.abs(np.dot(hidden_layer, lst) - out)
        best_errs = np.argsort(errs)[:num_good]
        lst, *rest = np.linalg.lstsq(hidden_layer[best_errs], out[best_errs])
        if np.linalg.norm(old-lst) < 1e-9:
            return lst, best_errs
        old = lst
    return lst, best_errs

# def improve_row_precision(args):
#     (LAYER, known_T, known_A, known_B, row, did_again) = args
#     print("Improve the extracted neuron number", row)
#     if np.sum(np.abs(known_A[:,row])) < 1e-8:
#         return known_A[:,row], known_B[row]
        
#     def loss(x, r):
#         hidden = known_T.forward(x, with_relu=True, np=jnp)
#         dotted = matmul(hidden, jnp.array(known_A)[:,r], jnp.array(known_B)[r], np=jnp)
#         return jnp.sum(jnp.square(dotted))
#     loss_grad = jax.jit(jax.grad(loss))
#     loss = jax.jit(loss)
#     extended_T = known_T.extend_by(known_A, known_B)

#     def get_more_points(NUM):
#         stepsize = .1
#         critical_points = []
#         while len(critical_points) <= NUM:
#             points = np.random.normal(0, 1e3, size=(100,DIM,))
#             lr = 10
#             optimizer = optax.adam(lr)
#             opt_state = optimizer.init(points)
            
#             @jax.jit
#             def update(params, opt_state, batch):
#                 grads = loss_grad(batch, row)
#                 updates, opt_state = optimizer.update(grads, opt_state)
#                 new_params = optax.apply_updates(params, updates)
#                 return new_params, opt_state

#             for step in range(5000):
#                 if step % 1000 == 0:
#                     lr *= .5
#                     optimizer = optax.adam(lr)
#                     opt_state = optimizer.init(points)
#                 if step % 100 == 0:
#                     ell = loss(points, row)
#                     if ell < 1e-5:
#                         break
#                 points, opt_state = update(points, opt_state, points)

#             for point in points:
#                 if loss(point, row) > 1e-5:
#                     continue
#                 if LAYER > 0:
#                     if min(np.min(np.abs(x)) for x in known_T.get_hidden_layers(point)) < 1e-4:
#                         continue
#                 solution = do_better_sweep(offset=point, low=-stepsize, high=stepsize, known_T=known_T)
#                 if len(solution) == 0:
#                     stepsize *= 1.1
#                 elif len(solution) > 1:
#                     stepsize /= 2
#                 elif len(solution) == 1:
#                     stepsize *= 0.98
#                     potential_solution = solution[0]
#                     this_hidden_vec = extended_T.forward(potential_solution)
#                     this_hidden = np.min(np.abs(this_hidden_vec))
#                     if min(np.min(np.abs(x)) for x in this_hidden_vec) > np.abs(this_hidden)*0.9:
#                         critical_points.append(potential_solution)
#         print(f"最终共计找到{len(critical_points)}个关键点")
#         return critical_points

#     critical_points_list = []
#     for _ in range(1):
#         NUM = sizes[LAYER]*2
#         critical_points_list.extend(get_more_points(NUM))
#         critical_points = np.array(critical_points_list)
#         hidden_layer = known_T.forward(np.array(critical_points), with_relu=True)

#         if CHEATING:
#             out = np.abs(matmul(hidden_layer, A[LAYER],B[LAYER]))
#             which_neuron = int(np.median(which_is_zero(0, [out])))
#             crit_val_0 = out[:,which_neuron]

#         crit_val_1 = matmul(hidden_layer, known_A[:,row], known_B[row])
#         best = (None, 1e6)
#         upto = 100

#         # ===================== 核心：用 known_B[row] 做目标 =====================
#         target = known_B[row]

#         for iteration in range(upto):
#             if iteration%1000 == 0:
#                 print("ITERATION", iteration, "OF", upto)
#             if iteration%2 == 0 or True:
#                 for _ in range(1000):
#                     randn = np.random.choice(len(hidden_layer), NUM+2, replace=False)
#                     if np.all(np.any(hidden_layer[randn] != 0, axis=0)):
#                         break
#                 hidden = hidden_layer[randn]

#                 # 👇 动态目标：直接用当前神经元的 known_B[row]
#                 soln,*rest = np.linalg.lstsq(hidden, np.full(hidden.shape[0], target), rcond=None)
                       
#             else:
#                 randn = np.random.choice(len(hidden_layer), min(len(hidden_layer),hidden_layer.shape[1]+20), replace=False)
#                 soln,_ = trim(hidden_layer[randn], np.full(len(randn), target), hidden_layer.shape[1])

#             crit_val_2 = matmul(hidden_layer, soln, None) - target
#             quality = np.median(np.abs(crit_val_2))
#             if quality < best[1]:
#                 best = (soln, quality)
#             if quality < 1e-10 or (quality < 1e-8 and iteration > 1e5):
#                 break

#         soln, _ = best
#         if np.all(np.abs(soln) > 1e-10):
#             break

#     print('soln',soln)
#     if np.any(np.abs(soln) < 1e-10):
#         print("提升精度出错：该神经元参数为死神经元")
#         exit(1)

#     rescale = np.median(soln/known_A[:,row])
#     soln[np.abs(soln) < 1e-10] = known_A[:,row][np.abs(soln) < 1e-10] * rescale

#     # ===================== 返回：偏置 = -target =====================
#     if best[1] < np.mean(np.abs(crit_val_1)) or True:
#         return soln, -target
#     else:
#         print("FAILED TO IMPROVE ACCURACY OF ROW", row)
#         return known_A[:,row], known_B[row]

def improve_row_precision(args):
    """
    Improve the precision of an extracted row.
    We think we know where it is, but let's actually figure it out for sure.

    To do this, start by sampling a bunch of points near where we expect the line to be.
    This gives us a picture like this

                      X
                       X
                    
                   X
               X
                 X
                X

    Where some are correct and some are wrong.
    With some robust statistics, try to fit a line that fits through most of the points
    (in high dimension!)

                      X
                     / X
                    / 
                   X
               X  /
                 /
                X

    This solves the equation and improves the point for us.
    map(improve_row_precision,
              [(LAYER, known_T, known_A, known_B, row, False) for row in range(neuron_count[LAYER+1])])
    """
    (LAYER, known_T, known_A, known_B, row, did_again) = args
    print("Improve the extracted neuron number", row)
    if np.sum(np.abs(known_A[:,row])) < 1e-8:
        # 判断为死神经元，无需提高精度
        return known_A[:,row], known_B[row]
        

    def loss(x, r):
        """
        用于观察点x，关于当前层第r神经元的损失
        # hidden是之前提取的隐藏层参数
        # 然后和提取的最新层点乘
        # 这里本质就是计算(wx+b)^2，因为关键点处该值应该为0，平方后，可以很好的观察误差
        """
        
        hidden = known_T.forward(x, with_relu=True, np=jnp)
        
        dotted = matmul(hidden, jnp.array(known_A)[:,r], jnp.array(known_B)[r], np=jnp)
                
        return jnp.sum(jnp.square(dotted))

    loss_grad = jax.jit(jax.grad(loss))
    loss = jax.jit(loss)

    extended_T = known_T.extend_by(known_A, known_B)

    def get_more_points(NUM):
        """
        找到一些预期更加接近超平面的关键点
        Gather more points. This procedure is really kind of ugly and should probably be fixed.
        We want to find points that are near where we expect them to be.

        So begin by finding preimages to points that are on the line with gradient descent.
        This should be completely possible, because we have d_0 input dimensions but 
        only want to control one inner layer.
        """
        # print("Gather some more actual critical points on the plane")
        print("现在开始收集平面上更多的关键点")
        stepsize = .1
        critical_points = []
        while len(critical_points) <= NUM:
            print(f"本轮迭代，这个平面上我拥有{len(critical_points)}个关键点")
            # print("On this iteration I have ", len(critical_points), "critical points on the plane")
            # points 代表随机生成100个输入x
            points = np.random.normal(0, 1e3, size=(100,DIM,))
            
            lr = 10
            for step in range(5000):
                # Use JaX's built in optimizer to do this.
                # We want to adjust the LR so that we get a better solution
                # as we optimize. Probably there is a better way to do this,
                # but this seems to work just fine.

                # No queries involvd here. 
                # 这里用loss，使用神经网络技术搜索关键点？
                if step%1000 == 0:
                    lr *= .5
                    optimizer = optax.adam(lr)

                    @jax.jit
                    def update(params, opt_state, batch):
                        grads = loss_grad(batch, row)
                        updates, opt_state = optimizer.update(grads, opt_state)
                        new_params = optax.apply_updates(params, updates)
                        return new_params, opt_state
                    opt_state = optimizer.init(points)

                if step % 100 == 0:
                    ell = loss(points, row)
                    if CHEATING:
                        # This isn't cheating, but makes things prettier
                        print(ell)
                    if ell < 1e-5:
                        # 当损失小于1e-5，跳出循环
                        break
                points, opt_state = update(points, opt_state, points)
                
            for point in points:
                # For each point, try to see where it actually is.

                # First, if optimization failed, then abort.
                if loss(point, row) > 1e-5:
                    # 抛去非关键点
                    continue

                if LAYER > 0:
                    # If wee're on a deeper layer, and if a prior layer is zero, then abort
                    # 如果我们处于一个深层，那么前一层输入为0，则该层也为0，不能证明是关键点，故而抛去
                    if min(np.min(np.abs(x)) for x in known_T.get_hidden_layers(point)) < 1e-4:
                        print("is on prior")
                        continue
                    
                    
                #print("Stepsize", stepsize)
                tmp = query_count
                solution = do_better_sweep(offset=point,
                                           low=-stepsize,
                                           high=stepsize,
                                           known_T=known_T)
                # 在点point附近执行二分搜索，在合适步长下，应该只有一个关键点
                #print("qs", query_count-tmp)
                if len(solution) == 0:
                    stepsize *= 1.1
                elif len(solution) > 1:
                    stepsize /= 2
                elif len(solution) == 1:
                    stepsize *= 0.98
                    potential_solution = solution[0]

                    # hiddens = extended_T.get_hidden_layers(potential_solution)

                    this_hidden_vec = extended_T.forward(potential_solution)
                    
                    this_hidden = np.min(np.abs(this_hidden_vec))
                    # 第二个最小值至少是第一个最小值的10倍，防止找到两个超平面的交点?
                    # print(this_hidden)
                    # print("="*30)
                    # print(min(np.min(np.abs(x)) for x in this_hidden_vec))
                    # 不清楚这里判断的意义，我认为是恒成立的
                    if min(np.min(np.abs(x)) for x in this_hidden_vec) > np.abs(this_hidden)*0.9:
                        critical_points.append(potential_solution)
                    else:
                        print("Reject it")
        print(f"最终共计找到{len(critical_points)}个关键点")
        # print("Finished with a total of", len(critical_points), "critical points")
        return critical_points

    critical_points_list = []
    for _ in range(1):
        NUM = sizes[LAYER]*2
        critical_points_list.extend(get_more_points(NUM))
        # 取得第r个神经元的一系列关键点
        critical_points = np.array(critical_points_list)

        hidden_layer = known_T.forward(np.array(critical_points), with_relu=True)

        if CHEATING:
            out = np.abs(matmul(hidden_layer, A[LAYER],B[LAYER]))
            which_neuron = int(np.median(which_is_zero(0, [out])))
            print("NEURON NUM", which_neuron)

            crit_val_0 = out[:,which_neuron]
                
            print(crit_val_0)

            #print(list(np.sort(np.abs(crit_val_0))))
            print('probability ok',np.mean(np.abs(crit_val_0)<1e-8))

        crit_val_1 = matmul(hidden_layer, known_A[:,row], known_B[row])
        # 计算当前层输出
        best = (None, 1e6)
        upto = 100

        for iteration in range(upto):
            if iteration%1000 == 0:
                print("ITERATION", iteration, "OF", upto)
            if iteration%2 == 0 or True:

                # Try 1000 times to make sure that we get at least one non-zero per axis
                for _ in range(1000):
                    # 采样NUM+2个点，并且确保每个轴上都有非零值，采样完成后跳出循环
                    randn = np.random.choice(len(hidden_layer), NUM+2, replace=False)
                    if np.all(np.any(hidden_layer[randn] != 0, axis=0)):
                        break

                hidden = hidden_layer[randn]
                # 采样完成的点使用最小二乘法求解一个更优权重，注意使用最小二分法得到的soln和之前计算得到的权重，应该存在一个放缩系数，这里得到的b你可以认为是1
                soln,*rest = np.linalg.lstsq(hidden, np.ones(hidden.shape[0]))
                # soln,*rest = np.linalg.lstsq(hidden, np.full(hidden.shape[0], target))
                
                
            else:
                randn = np.random.choice(len(hidden_layer), min(len(hidden_layer),hidden_layer.shape[1]+20), replace=False)
                soln,_ = trim(hidden_layer[randn], np.ones(hidden_layer.shape[0])[randn], hidden_layer.shape[1])


            crit_val_2 = matmul(hidden_layer, soln, None)-1
            
            quality = np.median(np.abs(crit_val_2))

            if iteration%100 == 0:
                print('quality', quality, best[1])
            
            if quality < best[1]:
                best = (soln, quality)

            if quality < 1e-10: break
            if quality < 1e-10 and iteration > 1e4: break
            if quality < 1e-8 and iteration > 1e5: break

        soln, _ = best

        if CHEATING:
            print("Compare", np.median(np.abs(crit_val_0)))
        print("Compare",
              np.median(np.abs(crit_val_1)),
              best[1])

        if np.all(np.abs(soln) > 1e-10):
            break

    # print('soln',soln)
    
    if np.any(np.abs(soln) < 1e-10):
        print("提升精度出错：该神经元参数为死神经元")
        # print("THIS IS BAD. FIX ME NOW.")
        exit(1)
    
    rescale = np.median(soln/known_A[:,row])
    # 对于一些过小的值，可能不准确，使用之前得到的权重进行放缩得到
    soln[np.abs(soln) < 1e-10] = known_A[:,row][np.abs(soln) < 1e-10] * rescale

    if CHEATING:
        other = A[LAYER][:,which_neuron]
        print("real / mine / diff")
        print(other/other[0])
        print(soln/soln[0])
        print(known_A[:,row]/known_A[:,row][0])
        print(other/other[0] - soln/soln[0])

    
    if best[1] < np.mean(np.abs(crit_val_1)) or True:
        return soln, -1
    else:
        print("FAILED TO IMPROVE ACCURACY OF ROW", row)
        print(np.mean(np.abs(crit_val_2)), 'vs', np.mean(np.abs(crit_val_1)))
        return known_A[:,row], known_B[row]

def improve_layer_precision(LAYER, known_T, known_A, known_B):
    # improve_layer_precision(layer_num,known_T, extracted_normal, extracted_bias)
    new_A = []
    new_B = []    

    out = map(improve_row_precision,
              [(LAYER, known_T, known_A, known_B, row, False) for row in range(neuron_count[LAYER+1])])
    new_A, new_B = zip(*out)

    new_A = np.array(new_A).T
    new_B = np.array(new_B)

    print("HAVE", new_A, new_B)

    return new_A, new_B
