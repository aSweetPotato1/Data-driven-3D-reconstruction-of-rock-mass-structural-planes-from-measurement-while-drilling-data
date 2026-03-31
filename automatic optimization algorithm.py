import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
import matplotlib
import ruptures as rpt
import numpy as np
from itertools import product
import random
from tqdm import tqdm

# -------------------------- 1. 字体设置 --------------------------
font_paths = {
     'english': r"F:\\Software data\\Pycharm data\\0502自己编写\\font\\Times New Roman.ttf",
     'chinese': r"F:\\Software data\\Pycharm data\\0502自己编写\\font\\simsun.ttf"
}

font_eng = font_manager.FontProperties(fname=font_paths['english'], size=22)
font_chs = font_manager.FontProperties(fname=font_paths['chinese'], size=20)

plt.rcParams['font.family'] = font_eng.get_name()
plt.rcParams['font.size'] = 20
plt.rcParams['axes.unicode_minus'] = False

# -------------------------- 2. 稳定点检测函数 --------------------------
def detect_stability_point(data, param, threshold=0.5, window_size=50):
    delta = data[param].diff().abs()
    smooth_delta = delta.rolling(window=window_size, min_periods=1).mean()
    stable_points = smooth_delta[smooth_delta < threshold].index
    for i in stable_points:
        if all(smooth_delta.loc[i:] < threshold):
            return i
    return None

# -------------------------- 3. 分段方差计算 --------------------------
def calculate_segment_variance(signal, change_points):
    """计算分段内的平均方差（越小说明分段越稳定）"""
    valid_cp = [0] + [cp for cp in change_points if cp < len(signal)]
    if len(valid_cp) <= 1:
        return np.inf
    variances = []
    for i in range(1, len(valid_cp)):
        seg = signal[valid_cp[i-1]:valid_cp[i]]
        if len(seg) > 1:
            variances.append(np.var(seg))
    return np.mean(variances) if variances else np.inf

# -------------------------- 4. 增强的评价函数（推进主导，回转惩罚） --------------------------
def evaluate_params_optimized(signals_dict, jump, min_size, lag_tolerance, pen):
    """
    返回: (综合评分, 共同变点数量)
    综合评分 = 原基础分(方差0.3+数量0.2+一致性0.2) + 推进幅度得分*0.3 - 回转惩罚系数*回转幅度得分
    """
    try:
        cp_results = {}
        variance_scores = []
        cp_counts = []
        thrust_amp = 0.0   # 推进压力幅度
        rot_amp = 0.0      # 回转压力幅度

        for col, signal in signals_dict.items():
            if len(signal) < min_size * 2:
                continue
            algo = rpt.Pelt(model="rbf", min_size=min_size, jump=jump).fit(signal)
            change_points = algo.predict(pen=pen)
            valid_cp = [cp for cp in change_points if cp < len(signal)]
            cp_results[col] = valid_cp

            # 分段方差评分
            seg_var = calculate_segment_variance(signal, valid_cp)
            norm_variance = 1 / (1 + seg_var/10)
            variance_scores.append(norm_variance)

            # 变点数量评分
            cp_count = len(valid_cp)
            if 2 <= cp_count <= 10:
                cp_score = 1.0
            elif cp_count < 2:
                cp_score = cp_count / 2
            else:
                cp_score = 10 / cp_count
            cp_counts.append(cp_score)

            # ---- 推进压力幅度计算 ----
            if col == 'Thrust Pressure (MPa)':
                if len(valid_cp) > 0:
                    jumps = []
                    for cp in valid_cp:
                        if cp < 2 or cp > len(signal)-2:
                            continue
                        before = np.mean(signal[cp-2:cp])
                        after = np.mean(signal[cp:cp+2])
                        jumps.append(abs(after - before))
                    avg_jump = np.mean(jumps) if jumps else 0.0
                    std = np.std(signal)
                    thrust_amp = avg_jump / std if std > 0 else 0.0
                    thrust_amp = min(thrust_amp, 1.0)   # 归一化到 [0,1]
                else:
                    thrust_amp = 0.0

            # ---- 回转压力幅度计算 ----
            if col == 'Rotation Pressure (MPa)':
                if len(valid_cp) > 0:
                    jumps = []
                    for cp in valid_cp:
                        if cp < 2 or cp > len(signal)-2:
                            continue
                        before = np.mean(signal[cp-2:cp])
                        after = np.mean(signal[cp:cp+2])
                        jumps.append(abs(after - before))
                    avg_jump = np.mean(jumps) if jumps else 0.0
                    std = np.std(signal)
                    rot_amp = avg_jump / std if std > 0 else 0.0
                    rot_amp = min(rot_amp, 1.0)        # 归一化到 [0,1]
                else:
                    rot_amp = 0.0

        if not cp_results:
            return 0.0, 0

        # 计算实际共同变点数量（交集，考虑滞后容忍度）
        param_list = list(cp_results.keys())
        common_changes = set(cp_results[param_list[0]])
        for col in param_list[1:]:
            current_set = set()
            for cp in cp_results[col]:
                range_set = set(range(max(0, cp - lag_tolerance), cp + lag_tolerance + 1))
                current_set.update(range_set)
            common_changes.intersection_update(current_set)
        common_cp_count = len(common_changes)

        # 计算一致性评分（原评分项）
        all_cp = []
        for col, cps in cp_results.items():
            expanded = []
            for cp in cps:
                expanded.extend(range(max(0, cp - lag_tolerance), cp + lag_tolerance + 1))
            all_cp.extend(expanded)
        cp_freq = pd.Series(all_cp).value_counts()
        common_cp_count_expanded = len(cp_freq[cp_freq >= 2])
        max_possible = max([len(cps) for cps in cp_results.values()] or [1])
        consistency_score = common_cp_count_expanded / max_possible if max_possible > 0 else 0.0

        # 基础得分：方差 + 变点数量 + 一致性
        avg_variance_score = np.mean(variance_scores) if variance_scores else 0.0
        avg_cp_score = np.mean(cp_counts) if cp_counts else 0.0
        base_score = (0.3 * avg_variance_score) + (0.2 * avg_cp_score) + (0.2 * consistency_score)

        # 推进压力正向贡献（权重0.3）
        thrust_contribution = 0.3 * thrust_amp

        # 回转压力惩罚（惩罚系数可调，此处设为0.5，即最大扣除0.5分）
        penalty_coef = 0.5
        rot_penalty = penalty_coef * rot_amp

        total_score = base_score + thrust_contribution - rot_penalty
        total_score = max(total_score, 0.0)  # 确保非负

        return total_score, common_cp_count

    except Exception as e:
        return 0.0, 0

# -------------------------- 5. 随机搜索（优先共同变点数为1） --------------------------
def random_search_best_params(signals_dict, n_iter=200, target_cp_count=1):
    """
    随机搜索参数，优先选择共同变点数量等于 target_cp_count 的组合，
    并从中选出评分最高的；若没有，则选择共同变点数量最接近 target_cp_count 且评分最高的组合。
    同时输出所有满足 target_cp_count 的参数组合。
    """
    param_ranges = {
        'jump': range(2, 11, 2),
        'min_size': range(3, 8, 1),
        'lag_tolerance': range(8, 15, 1),
        'pen': np.arange(2, 7, 0.5)
    }

    random.seed(52)
    all_results = []

    combinations = []
    for _ in range(n_iter):
        jump = random.choice(list(param_ranges['jump']))
        min_size = random.choice(list(param_ranges['min_size']))
        lag_tolerance = random.choice(list(param_ranges['lag_tolerance']))
        pen = random.choice(list(param_ranges['pen']))
        combinations.append((jump, min_size, lag_tolerance, pen))

    print(f"开始随机搜索，共 {n_iter} 个参数组合...")
    for jump, min_size, lag_tolerance, pen in tqdm(combinations):
        score, common_cp_count = evaluate_params_optimized(
            signals_dict, jump, min_size, lag_tolerance, pen
        )
        all_results.append({
            'jump': jump,
            'min_size': min_size,
            'lag_tolerance': lag_tolerance,
            'pen': pen,
            'score': score,
            'common_cp_count': common_cp_count
        })

    df_results = pd.DataFrame(all_results)

    # ========== 新增：输出共同变点数量为1的所有组合 ==========
    target_cp = target_cp_count  # 此处 target_cp_count 传入 1
    count_target = len(df_results[df_results['common_cp_count'] == target_cp])
    # print(f"\n找到共同变点数量 = {target_cp} 的参数共有 {count_target} 组")
    # if count_target > 0:
    #     print("具体参数如下：")
    #     target_params = df_results[df_results['common_cp_count'] == target_cp][
    #         ['jump', 'min_size', 'lag_tolerance', 'pen', 'score']
    #     ]
    #     # 按评分降序排列，以便看出哪些更好
    #     target_params = target_params.sort_values('score', ascending=False)
    #     print(target_params.to_string(index=False, float_format='%.4f'))
    # =====================================================

    # 优先筛选共同变点数量等于目标值的组合
    target_matches = df_results[df_results['common_cp_count'] == target_cp]
    if not target_matches.empty:
        best_row = target_matches.loc[target_matches['score'].idxmax()]
        print(f"\n从中选出的最优参数：共同变点数量 = {target_cp}，最高评分：{best_row['score']:.4f}")
    else:
        # 没有完全匹配，则选择共同变点数量最接近目标且>0的组合（避免无变点）
        df_results['cp_distance'] = np.abs(df_results['common_cp_count'] - target_cp)
        valid = df_results[df_results['common_cp_count'] > 0]
        if valid.empty:
            best_idx = df_results['cp_distance'].idxmin()
            best_row = df_results.loc[best_idx]
        else:
            min_dist = valid['cp_distance'].min()
            candidates = valid[valid['cp_distance'] == min_dist]
            best_row = candidates.sort_values('score', ascending=False).iloc[0]
        print(f"\n未找到共同变点数量恰好为 {target_cp} 的参数，采用最接近的：共同变点数 = {best_row['common_cp_count']}，评分 = {best_row['score']:.4f}")

    best_params = {
        'jump': int(best_row['jump']),
        'min_size': int(best_row['min_size']),
        'lag_tolerance': int(best_row['lag_tolerance']),
        'pen': float(best_row['pen']),
        'score': round(best_row['score'], 4),
        'common_cp_count': int(best_row['common_cp_count'])
    }
    print(f"最优参数：{best_params}")
    return best_params, all_results

# -------------------------- 6. 主流程 --------------------------
if __name__ == "__main__":
    # 配置参数
    threshold = 0.3
    window_size = 50
    file_path = r'F:\\Software data\\Pycharm data\\0502自己编写\\稳定位置检测\\厚度20cm.csv'

    try:
        # 加载数据
        sheet_data = pd.read_csv(file_path)
        print("数据加载成功，前5行：")
        print(sheet_data.head())

        # 重命名列
        sheet_data.columns = ['systime','Time','Depth (mm)', 'Impact Pressure (MPa)',
                              'Rotation Pressure (MPa)', 'Thrust Pressure (MPa)',
                              'Drilling Speed (m/min)', 'Rotational Speed (r/min)',
                              'Air Flow (m³/h)']
        x_axis = 'Depth (mm)'

        # 检测推进压力稳定点
        stability_point_thrust_pressure = detect_stability_point(
            sheet_data, 'Thrust Pressure (MPa)', threshold=0.4, window_size=50
        )

        if stability_point_thrust_pressure is not None:
            filtered_data = sheet_data.loc[stability_point_thrust_pressure:]
            columns_to_analyze = ['Impact Pressure (MPa)', 'Rotation Pressure (MPa)',
                                  'Thrust Pressure (MPa)', 'Drilling Speed (m/min)']

            # 预缓存信号数据
            signals_dict = {}
            for col in columns_to_analyze:
                signals_dict[col] = filtered_data[col].values

            # -------------------------- 随机搜索最优参数（目标共同变点数=1） --------------------------
            best_params, all_results = random_search_best_params(signals_dict, n_iter=400, target_cp_count=1)
            jump = best_params['jump']
            min_size = best_params['min_size']
            lag_tolerance = best_params['lag_tolerance']
            pen = best_params['pen']

            # -------------------------- 用最优参数执行变点检测 --------------------------
            results = {}
            for column in columns_to_analyze:
                signal = signals_dict[column]
                algo = rpt.Pelt(model="rbf", min_size=min_size, jump=jump).fit(signal)
                result = algo.predict(pen=pen)
                results[column] = result

            # 匹配共同变点
            common_changes = set(results[columns_to_analyze[0]])
            for col in columns_to_analyze[1:]:
                current_set = set()
                for change_point in results[col]:
                    range_set = set(range(change_point - lag_tolerance, change_point + lag_tolerance + 1))
                    current_set.update(range_set)
                common_changes.intersection_update(current_set)
            valid_common_changes = [idx for idx in common_changes if idx < len(filtered_data)]

            print(f"\n最优参数下的有效共同变点：{valid_common_changes}")
        else:
            valid_common_changes = []
            print("未检测到推进压力稳定点！")

        # -------------------------- 绘图 --------------------------
        y_limits = {
            'Impact Pressure (MPa)': (18.0, 19.0),
            'Rotation Pressure (MPa)': (4.9, 5.4),
            'Thrust Pressure (MPa)': (7.30, 7.60),
            'Drilling Speed (m/min)': (0, 3.0)
        }

        fig, axes = plt.subplots(nrows=4, ncols=1, figsize=(12, 10), sharex=True)

        # 钻速
        axes[0].plot(sheet_data[x_axis], sheet_data['Drilling Speed (m/min)'], color='tab:purple')
        axes[0].set_ylabel('PR(m/min)', fontproperties=font_chs)
        axes[0].set_ylim(y_limits['Drilling Speed (m/min)'])
        if valid_common_changes:
            for cp in valid_common_changes:
                depth_value = filtered_data.iloc[cp][x_axis]
                axes[0].axvline(depth_value, color='r', linestyle='--')

        # 推进压力
        axes[1].plot(sheet_data[x_axis], sheet_data['Thrust Pressure (MPa)'], color='tab:green')
        axes[1].set_ylabel('FP(MPa)', fontproperties=font_chs)
        axes[1].set_ylim(y_limits['Thrust Pressure (MPa)'])
        if stability_point_thrust_pressure is not None:
            stability_depth_thrust_pressure = sheet_data.loc[stability_point_thrust_pressure, x_axis]
            axes[1].axvline(stability_depth_thrust_pressure, color='tab:green', linestyle='--')
            axes[1].text(stability_depth_thrust_pressure, sheet_data['Thrust Pressure (MPa)'].max() * 0.9,
                         f'{stability_depth_thrust_pressure:.2f} mm', color='tab:green', fontsize=16, fontproperties=font_chs)
            for cp in valid_common_changes:
                depth_value = filtered_data.iloc[cp][x_axis]
                axes[1].axvline(depth_value, color='r', linestyle='--')
                axes[1].text(depth_value, sheet_data['Thrust Pressure (MPa)'].max() * 0.8, f'{depth_value:.2f} mm',
                             color='tab:green', fontsize=16, fontproperties=font_chs)

        # 回转压力
        axes[2].plot(sheet_data[x_axis], sheet_data['Rotation Pressure (MPa)'], color='tab:blue')
        axes[2].set_ylabel('RP(MPa)', fontproperties=font_chs)
        axes[2].set_ylim(y_limits['Rotation Pressure (MPa)'])
        if valid_common_changes:
            for cp in valid_common_changes:
                depth_value = filtered_data.iloc[cp][x_axis]
                axes[2].axvline(depth_value, color='r', linestyle='--')

        # 冲击压力
        axes[3].plot(sheet_data[x_axis], sheet_data['Impact Pressure (MPa)'], color='tab:red')
        axes[3].set_ylabel('PP(MPa)', fontproperties=font_chs)
        axes[3].set_ylim(y_limits['Impact Pressure (MPa)'])
        if valid_common_changes:
            for cp in valid_common_changes:
                depth_value = filtered_data.iloc[cp][x_axis]
                axes[3].axvline(depth_value, color='r', linestyle='--')

        axes[3].set_xlabel('Depth（mm）', fontproperties=font_chs)
        plt.suptitle(f'optimal parameters：jump={jump}, min_size={min_size}, lag={lag_tolerance}, pen={pen}',
                     fontproperties=font_chs)
        plt.show()

    except Exception as e:
        print(f"执行出错: {e}")
        import traceback
        traceback.print_exc()
