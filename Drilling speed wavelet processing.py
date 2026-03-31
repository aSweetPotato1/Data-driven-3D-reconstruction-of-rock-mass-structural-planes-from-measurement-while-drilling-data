import os
import numpy as np
import pywt
from openpyxl import load_workbook
import argparse


def wavelet_filter(data, wavelet='sym5', level=2, threshold=0.5):
    coeffs = pywt.wavedec(data, wavelet, level=level)
    coeffs[1:] = [pywt.threshold(i, value=threshold, mode='soft') for i in coeffs[1:]]
    filtered_data = pywt.waverec(coeffs, wavelet)
    return filtered_data


def process_file(input_file, output_folder, wavelet='sym5', level=2, threshold=0.5):
    wb = load_workbook(input_file, data_only=True)  # 读取公式的计算结果
    ws = wb.active

    # 读取G列数据
    data = []
    for row in ws.iter_rows(min_row=2, min_col=7, max_col=7):
        cell_value = row[0].value
        if isinstance(cell_value, (int, float)):
            data.append(cell_value)

    # 增加调试信息
    print(f"文件 {input_file} 中读取到的有效数据点数: {len(data)}")

    # 检查是否有足够的数据进行小波变换
    if len(data) < 2:
        print(f"文件 {input_file} 中的数据不足以进行小波变换滤波。")
        return

    # 应用小波变换滤波
    try:
        filtered_data = wavelet_filter(data, wavelet, level, threshold)
    except Exception as e:
        print(f"文件 {input_file} 处理过程中发生错误: {e}")
        return

    # 将滤波后的数据写入J列
    for i, value in enumerate(filtered_data, start=2):
        ws.cell(row=i, column=10, value=value)

    # 保存处理后的文件
    output_file = os.path.join(output_folder, os.path.basename(input_file))
    wb.save(output_file)
    wb.close()
    print(f"文件 {input_file} 处理完成并保存为 {output_file}")


def process_all_files(input_folder, output_folder, wavelet='sym5', level=2, threshold=0.5):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for file_name in os.listdir(input_folder):
        if file_name.endswith('.xlsx'):
            input_file = os.path.join(input_folder, file_name)
            process_file(input_file, output_folder, wavelet, level, threshold)

    print("所有文件处理完成！")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Process drilling speed data using wavelet transform filtering.')
    parser.add_argument('--input_folder', type=str, default="E:\\xlstoxlsx\\00数据处理",
                        help='Path to the input folder containing .xlsx files')
    parser.add_argument('--output_folder', type=str, default="E:\\xlstoxlsx\\00数据输出",
                        help='Path to the output folder to save processed .xlsx files')
    parser.add_argument('--wavelet', type=str, default='sym5',
                        help='Wavelet function to use for filtering (default: sym5)')
    parser.add_argument('--level', type=int, default=4,
                        help='Level of decomposition for wavelet transform (default: 2)')
    parser.add_argument('--threshold', type=float, default=6,
                        help='Threshold value for wavelet coefficient filtering (default: 0.5)')

    args = parser.parse_args()

    process_all_files(args.input_folder, args.output_folder, wavelet=args.wavelet, level=args.level,
                      threshold=args.threshold)
