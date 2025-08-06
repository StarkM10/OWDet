import os
import glob

def extract_xml_filenames_to_txt(folder_path, output_file='./out_extract/val_zebra.txt'):
    """
    提取指定文件夹下所有.xml文件的名称并保存到txt文件中。

    :param folder_path: str, 要搜索的文件夹路径。
    :param output_file: str, 输出文件的名称，默认为'filenames.txt'。
    """
    # 使用glob模块匹配文件夹下所有的.xml文件
    xml_files = glob.glob(os.path.join(folder_path, '*.xml'))
    
    # 获取每个文件的名称（不包含路径）
    filenames = [os.path.basename(file) for file in xml_files]
    filenames = [ file[:-4] for file in filenames ]
    txt_content = []
    # 将文件名写入到txt文件中
    with open(output_file, 'w') as f:
        for filename in filenames:
            if filename in txt_content:
                continue
            txt_content.append(filename)

            f.write(filename + '\n')

# 使用示例
folder_path = '/home/starkmar/Desktop/code/cc/out_extract/val_extract_unknow0_zebra'  # 请将这里的路径替换为你的实际文件夹路径
extract_xml_filenames_to_txt(folder_path)