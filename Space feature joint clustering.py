import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import font_manager
import matplotlib
import ruptures as rpt
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
import warnings

# 忽略警告
warnings.filterwarnings("ignore", category=UserWarning)

# 指定字体路径
font_paths = {
     'english': r"F:\\Software data\\Pycharm data\\0502自己编写\\font\\Times New Roman.ttf",
     'chinese': r"F:\\Software data\\Pycharm data\\0502自己编写\\font\\simsun.ttf"
}

# 注册自定义字体
font_eng = font_manager.FontProperties(fname=font_paths['english'], size=22)
font_chs = font_manager.FontProperties(fname=font_paths['chinese'], size=22)

# 设置 Matplotlib 字体参数
plt.rcParams['font.family'] = font_eng.get_name()  # 设置英文字体为 Times New Roman
plt.rcParams['font.size'] = 22  # 设置字体大小
plt.rcParams['axes.unicode_minus'] = False  # 解决坐标轴负号显示问题

# # 设置中文字体为 SimSun
# matplotlib.rcParams['font.family'] = 'SimSun'

# 定义文件路径
file_paths = {
    "mwd_8": r"F:\Software data\Pycharm data\0502自己编写\data\MWD42221.8.csv",
    "mwd_9": r"F:\Software data\Pycharm data\0502自己编写\data\MWD42221.9.csv",
    "zb_8": r"F:\Software data\Pycharm data\0502自己编写\data\zuobiao42221.8.csv",
    "zb_9": r"F:\Software data\Pycharm data\0502自己编写\data\zuobiao42221.9.csv"
}

# 加载数据
data_mwd = pd.concat([pd.read_csv(file_paths["mwd_8"]), pd.read_csv(file_paths["mwd_9"])], ignore_index=True)
data_zb = pd.concat([pd.read_csv(file_paths["zb_8"]), pd.read_csv(file_paths["zb_9"])], ignore_index=True)

# 合并数据
data_combined = pd.merge(data_mwd, data_zb, on="孔号", how="inner")

# 确保数据列是数值类型
cols_to_convert = ['深度 [m]', 'Planned Start Point X (Project Coordinates)',
                   'Planned Start Point Y (Project Coordinates)',
                   'Planned Start Point Z (Project Coordinates)', 'Planned End Point X (Project Coordinates)',
                   'Planned End Point Y (Project Coordinates)', 'Planned End Point Z (Project Coordinates)',
                   '冲击压力 [Bar]',
                   '推给压力 [Bar]', '旋转压力 [Bar]', '穿孔速度 [m/min]']

for col in cols_to_convert:
    data_combined[col] = pd.to_numeric(data_combined[col], errors='coerce')

# 删除因转换错误而产生的 NaN 值
data_combined.dropna(subset=cols_to_convert, inplace=True)


# 旋转函数，围绕Z轴旋转给定角度（以度为单位）
def rotate_around_z(x, y, angle_deg):
    angle_rad = np.radians(angle_deg)  # 将角度从度转换为弧度
    x_rotated = x * np.cos(angle_rad) - y * np.sin(angle_rad)
    y_rotated = x * np.sin(angle_rad) + y * np.cos(angle_rad)
    return x_rotated, y_rotated


# 稳定点检测函数
def detect_stability_point(data, column, threshold=3, window_size=3, min_x_value=0, max_x_value=1, adjust_by=0):
    series = data[column]
    for i in range(window_size, len(series)):
        window = series[i - window_size:i]
        if (window.max() - window.min()) < threshold:
            return i + adjust_by
    return None


# 特征提取函数
def extract_features(data, point, window_size=10):
    feature = []
    for col in ['冲击压力 [Bar]', '推给压力 [Bar]', '旋转压力 [Bar]', '穿孔速度 [m/min]']:
        before = data[col].iloc[max(0, point-window_size):point]
        after = data[col].iloc[point:min(len(data), point+window_size)]
        if len(before) > 0 and len(after) > 0:
            feature.append(before.mean())
            feature.append(after.mean())
            feature.append(before.max() - before.min())
            feature.append(after.max() - after.min())
            feature.append(after.mean() - before.mean())
    return feature


# 设置旋转角度，顺时针方向为负
rotation_angle = 13

# 初始化存储列表
x_all, y_all, z_all, pressure_all = [], [], [], []
x_change, y_change, z_change, pressure_changes = [], [], [], []
features_all = []
threshold = 800  # 调整突变阈值
color_map = plt.get_cmap('viridis')

# 要分析的列
columns_to_analyze = ['冲击压力 [Bar]', '推给压力 [Bar]', '旋转压力 [Bar]', '穿孔速度 [m/min]']
lag_tolerance = 5  # 滞后范围设置为2个数据点

for hole in data_combined['孔号'].unique():
    hole_data = data_combined[data_combined['孔号'] == hole]
    depths = hole_data['深度 [m]'].values

    # 插值计算坐标
    x = np.interp(depths, [depths.min(), depths.max()],
                  [hole_data.iloc[0]['Planned Start Point X (Project Coordinates)'],
                   hole_data.iloc[0]['Planned End Point X (Project Coordinates)']])
    y = np.interp(depths, [depths.min(), depths.max()],
                  [hole_data.iloc[0]['Planned Start Point Y (Project Coordinates)'],
                   hole_data.iloc[0]['Planned End Point Y (Project Coordinates)']])
    z = np.interp(depths, [depths.min(), depths.max()],
                  [hole_data.iloc[0]['Planned Start Point Z (Project Coordinates)'],
                   hole_data.iloc[0]['Planned End Point Z (Project Coordinates)']])

    # 应用坐标旋转
    x_rotated, y_rotated = rotate_around_z(x, y, rotation_angle)
    x_all.extend(x_rotated)
    y_all.extend(y_rotated)
    z_all.extend(z)
    pressure_all.extend(hole_data['旋转压力 [Bar]'].values)

    # 稳定点检测
    stability_point_thrust_pressure = detect_stability_point(hole_data, '冲击压力 [Bar]', threshold=3, window_size=6,
                                                             min_x_value=0, max_x_value=2, adjust_by=0)

    if stability_point_thrust_pressure is not None:
        filtered_data = hole_data.iloc[stability_point_thrust_pressure:]

        results = {}
        for column in columns_to_analyze:
            signal = filtered_data[column].values
            model = "normal"
            algo = rpt.Pelt(model=model, min_size=5, jump=20).fit(signal)
            result = algo.predict(pen=80)
            results[column] = result

        # 滞后范围内检测变点
        common_changes = set(results[columns_to_analyze[0]])
        for col in columns_to_analyze[1:]:
            current_set = set()
            for change_point in results[col]:
                # 创建一个范围内的变点集合
                range_set = set(range(change_point - lag_tolerance, change_point + lag_tolerance + 1))
                current_set.update(range_set)
            # 更新共有变点集合
            common_changes.intersection_update(current_set)

        # 过滤出有效索引
        valid_common_changes = [idx for idx in common_changes if idx < len(filtered_data)]

        # 记录突变点及其特征
        for point in valid_common_changes:
            x_cp, y_cp, z_cp = x_rotated[point], y_rotated[point], z[point]
            x_change.append(x_cp)
            y_change.append(y_cp)
            z_change.append(z_cp)
            features = extract_features(filtered_data, point)
            features_all.append(features)

# 将空间坐标和多维特征连接起来形成一个高维特征向量
change_points = np.array(list(zip(x_change, y_change, z_change, *np.array(features_all).T)))

# 使用层次聚类对高维特征向量进行聚类
linked = linkage(change_points, method='ward')
num_clusters = 3  # 设置聚类数量
labels = fcluster(linked, num_clusters, criterion='maxclust')

# 分类存储突变点
classified_changes = {i: {'x': [], 'y': [], 'z': [], 'features': []} for i in range(1, num_clusters + 1)}
for i, label in enumerate(labels):
    classified_changes[label]['x'].append(x_change[i])
    classified_changes[label]['y'].append(y_change[i])
    classified_changes[label]['z'].append(z_change[i])
    classified_changes[label]['features'].append(features_all[i])

# 打印分类结果用于调试
for change_type, change_data in classified_changes.items():
    print(f"Type {change_type}: {len(change_data['x'])} 个点")

# 获取数据的范围
x_min, x_max = min(x_all), max(x_all)
y_min, y_max = min(y_all), max(y_all)
z_min, z_max = min(z_all), max(z_all)

# 计算X、Y、Z轴的范围
x_range = x_max - x_min
y_range = y_max - y_min
z_range = z_max - z_min

# 计算X、Y、Z轴的中心点
x_center = (x_max + x_min) / 2
y_center = (y_max + y_min) / 2
z_center = (z_max + z_min) / 2

# 计算缩放比例
max_range = max(x_range, y_range, z_range)
x_scale = 16 / max_range
y_scale = 16 / max_range
z_scale = 16 / max_range

# 对数据进行平移和缩放，确保数据点位于指定的坐标轴范围内并且保持比例一致
x_all_scaled = (np.array(x_all) - x_center) * x_scale + 8
y_all_scaled = (np.array(y_all) - y_center) * y_scale + 3
z_all_scaled = (np.array(z_all) - z_center) * z_scale + 8

# 对突变点进行平移和缩放
x_change_scaled = (np.array(x_change) - x_center) * x_scale + 8
y_change_scaled = (np.array(y_change) - y_center) * y_scale + 3
z_change_scaled = (np.array(z_change) - z_center) * z_scale + 8

# 绘制原始数据点图像（无突变点）
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

# 绘制散点图
sc = ax.scatter(x_all_scaled, y_all_scaled, z_all_scaled, c=pressure_all, cmap='viridis', marker='o')

# 设置坐标轴的范围
ax.set_xlim([0, 16])
ax.set_ylim([0, 6])
ax.set_zlim([0, 16])

# 设置坐标轴的标签，使用自定义中文字体
ax.set_xlabel('X', fontproperties=font_eng)
ax.set_ylabel('Y', fontproperties=font_eng)
ax.set_zlabel('Z', fontproperties=font_eng)

# 添加颜色条
cb = plt.colorbar(sc, label='旋转压力 (Bar)')
cb.ax.yaxis.label.set_font_properties(font_chs)

# 设置相同的缩放比例
ax.set_box_aspect([16, 20, 16])

# 显示图形
plt.show()

# 绘制只包含突变点的图像
fig_change = plt.figure(figsize=(10, 7))
ax_change = fig_change.add_subplot(111, projection='3d')

# 绘制突变点
for change_type, change_data in classified_changes.items():
    if len(change_data['x']) >= 3:  # 确保至少有3个点
        color = color_map(change_type / num_clusters)
        x_scaled = (np.array(change_data['x']) - x_center) * x_scale + 8
        y_scaled = (np.array(change_data['y']) - y_center) * y_scale + 3
        z_scaled = (np.array(change_data['z']) - z_center) * z_scale + 8
        ax_change.scatter(x_scaled, y_scaled, z_scaled, color=color, label=f'Type {change_type}', s=50)

# 设置坐标轴的范围
ax_change.set_xlim([0, 16])
ax_change.set_ylim([0, 6])
ax_change.set_zlim([0, 16])

# 设置坐标轴的标签，使用自定义中文字体
ax_change.set_xlabel('X', fontproperties=font_eng)
ax_change.set_ylabel('Y', fontproperties=font_eng)
ax_change.set_zlabel('Z', fontproperties=font_eng)

# 设置相同的缩放比例
ax_change.set_box_aspect([16, 20, 16])

# 添加图例
# ax_change.legend()
ax_change.legend(loc='upper left', bbox_to_anchor=(0.98, 1.0))
# 显示图形
plt.show()
