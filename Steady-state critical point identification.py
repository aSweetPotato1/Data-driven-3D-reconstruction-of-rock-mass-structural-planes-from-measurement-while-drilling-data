import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 指定字体路径
font_paths = {
     'english': r"F:\\Software data\\Pycharm data\\0502自己编写\\font\\Times New Roman.ttf",
     'chinese': r"F:\\Software data\\Pycharm data\\0502自己编写\\font\\simsun.ttf"
}

# 注册自定义字体
font_eng = font_manager.FontProperties(fname=font_paths['english'], size=22)
font_chs = font_manager.FontProperties(fname=font_paths['chinese'], size=20)

# 设置 Matplotlib 字体参数
plt.rcParams['font.family'] = font_eng.get_name()  # 设置英文字体为 Times New Roman
plt.rcParams['font.size'] = 20  # 设置字体大小
plt.rcParams['axes.unicode_minus'] = False  # 解决坐标轴负号显示问题

def detect_stability_point(data, param, threshold=0.05, window_size=10):
    """
    Detect the point at which the parameter stabilizes.
    :param data: DataFrame containing the drilling parameters
    :param param: The parameter for which to detect the stability point
    :param threshold: Threshold to consider a change as stable
    :param window_size: Size of the window for moving average
    :return: Index of the stabilization point
    """
    # Calculate the difference (delta) of the parameter
    delta = data[param].diff().abs()
    # Apply moving average to smooth the differences
    smooth_delta = delta.rolling(window=window_size, min_periods=1).mean()
    # Find the point where the smoothed delta is less than the threshold
    stable_points = smooth_delta[smooth_delta < threshold].index
    # Find the first stable point after which the data remains stable
    for i in stable_points:
        if all(smooth_delta.loc[i:] < threshold):
            return i
    return None

# 调整参数
threshold = 0.3
window_size = 60

# Load CSV data
file_path = r'F:\\Software data\\Pycharm data\\0502自己编写\\稳定位置检测\\厚度20cm.csv'

try:
    # 加载CSV文件
    sheet_data = pd.read_csv(file_path)
    print(sheet_data.head())  # 打印前几行以确保数据加载正确

    # Rename columns for easier handling
    sheet_data.columns = ['Depth (mm)', 'Impact Pressure (MPa)', 'Rotation Pressure (MPa)',
                           'Thrust Pressure (MPa)', 'Drilling Speed (m/min)',
                          'Rotational Speed (r/min)', 'Air Flow (m³/h)']

    # Set depth as the x-axis
    x_axis = 'Depth (mm)'

    # Identify stability points for different parameters
    stability_point_impact_pressure = detect_stability_point(sheet_data, 'Impact Pressure (MPa)', threshold=threshold, window_size=window_size)
    stability_point_rotation_pressure = detect_stability_point(sheet_data, 'Rotation Pressure (MPa)', threshold=0.5, window_size=50)
    stability_point_thrust_pressure = detect_stability_point(sheet_data, 'Thrust Pressure (MPa)', threshold=0.4, window_size=50)
    stability_point_drilling_speed = detect_stability_point(sheet_data, 'Drilling Speed (m/min)', threshold=0.3, window_size=50)

    # Create subplots
    fig, axes = plt.subplots(nrows=4, ncols=1, figsize=(14, 20), sharex=True)

    # Plot Drilling Speed
    axes[0].plot(sheet_data[x_axis], sheet_data['Drilling Speed (m/min)'], color='tab:purple')
    axes[0].set_ylabel('钻速(m/min)', fontproperties=font_chs)
    if stability_point_drilling_speed is not None:
        stability_depth_drilling_speed = sheet_data.loc[stability_point_drilling_speed, x_axis]
        axes[0].axvline(stability_depth_drilling_speed, color='tab:purple', linestyle='--')
        axes[0].text(stability_depth_drilling_speed, sheet_data['Drilling Speed (m/min)'].max() * 0.9,
                     f'{stability_depth_drilling_speed:.2f} mm', color='tab:purple', fontsize=16, fontproperties=font_chs)

    # Plot Thrust Pressure
    axes[1].plot(sheet_data[x_axis], sheet_data['Thrust Pressure (MPa)'], color='tab:green')
    axes[1].set_ylabel('推进压力(MPa)', fontproperties=font_chs)
    if stability_point_thrust_pressure is not None:
        stability_depth_thrust_pressure = sheet_data.loc[stability_point_thrust_pressure, x_axis]
        axes[1].axvline(stability_depth_thrust_pressure, color='tab:green', linestyle='--')
        axes[1].text(stability_depth_thrust_pressure, sheet_data['Thrust Pressure (MPa)'].max() * 0.9,
                     f'{stability_depth_thrust_pressure:.2f} mm', color='tab:green', fontsize=16, fontproperties=font_chs)

    # Plot Rotation Pressure
    axes[2].plot(sheet_data[x_axis], sheet_data['Rotation Pressure (MPa)'], color='tab:blue')
    axes[2].set_ylabel('回转压力(MPa)', fontproperties=font_chs)
    if stability_point_rotation_pressure is not None:
        stability_depth_rotation_pressure = sheet_data.loc[stability_point_rotation_pressure, x_axis]
        axes[2].axvline(stability_depth_rotation_pressure, color='tab:blue', linestyle='--')
        axes[2].text(stability_depth_rotation_pressure, sheet_data['Rotation Pressure (MPa)'].max() * 0.9,
                     f'{stability_depth_rotation_pressure:.2f} mm', color='tab:blue', fontsize=16, fontproperties=font_chs)

    # Plot Impact Pressure
    axes[3].plot(sheet_data[x_axis], sheet_data['Impact Pressure (MPa)'], color='tab:red')
    axes[3].set_ylabel('冲击压力(MPa)', fontproperties=font_chs)
    if stability_point_impact_pressure is not None:
        stability_depth_impact_pressure = sheet_data.loc[stability_point_impact_pressure, x_axis]
        axes[3].axvline(stability_depth_impact_pressure, color='tab:red', linestyle='--')
        axes[3].text(stability_depth_impact_pressure, sheet_data['Impact Pressure (MPa)'].max() * 0.9,
                     f'{stability_depth_impact_pressure:.2f} mm', color='tab:red', fontsize=16, fontproperties=font_chs)

    # Set common labels and title
    axes[3].set_xlabel('深度（mm）', fontproperties=font_chs)
    plt.suptitle('多参数随钻进深度变化曲线及稳定点', fontproperties=font_chs)

    plt.show()

except Exception as e:
    print(f"加载文件时出错: {e}")
