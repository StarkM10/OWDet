import os
import xml.etree.ElementTree as ET

def add_size_info(filefolder1, filefolder2):
    # 遍历filefolder1中的所有文件
    for filename in os.listdir(filefolder1):
        if filename.endswith('.xml'):
            file1_path = os.path.join(filefolder1, filename)
            file2_path = os.path.join(filefolder2, filename)
            
            # 确保filefolder2中也有同名文件
            if os.path.exists(file2_path):
                # 解析filefolder1中的xml文件
                tree1 = ET.parse(file1_path)
                root1 = tree1.getroot()
                
                # 解析filefolder2中的xml文件以获取size信息
                tree2 = ET.parse(file2_path)
                size_element = tree2.find('.//size')
                
                # 检查并添加size元素到filefolder1的xml中
                if size_element is not None:
                    # 在annotation下插入size元素（确保它在所有object之前）
                    root1.insert(1, size_element)
                    
                    # 保存修改后的xml文件
                    tree1.write(file1_path)
                    print(f"Size information added to {file1_path}")
                else:
                    print(f"No size information found in {file2_path}")

# 使用实际路径替换下面的路径
filefolder1_path = '/media/D/datasets/out_extract/val_extract_unknow0_zebra'
filefolder2_path = '/media/D/datasets/VOC2007/Annotations_beifen'

add_size_info(filefolder1_path, filefolder2_path)