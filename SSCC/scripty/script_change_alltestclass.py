import os

# all_test_class.txt文件路径
txt_file_path = '/media/D/datasets/VOC2007/ImageSets/Main/all_task_test.txt'
# xml文件存放的文件夹路径
folder_path = '/media/D/datasets/VOC2007/Annotations'

# # all_test_class.txt文件路径
# txt_file_path = '/media/D/Lee/paper_code/OWOD/datasets/URPC2022/ImageSets/Main/all_task_test.txt'
# # xml文件存放的文件夹路径
# folder_path = '/media/D/datasets/urpc2022/Annotations'

# 读取txt文件中的每一行
with open(txt_file_path, 'r') as file:
    xml_files = file.read().splitlines()

for xml_file_name in xml_files:
    # 构建完整的xml文件路径
    xml_file_path = os.path.join(folder_path, xml_file_name+".xml")
    
    # 检查文件是否存在
    if os.path.exists(xml_file_path):
        # 读取并替换内容
        with open(xml_file_path, 'r') as xml_file:
            content = xml_file.read()
        
        # 使用字符串替换方法替换'zebra'为'unknow0'
        new_content = content.replace('<name>zebra</name>', '<name>unknow0</name>')
        
        # 如果内容有变化，写回原文件
        if content != new_content:
            with open(xml_file_path, 'w') as xml_file:
                xml_file.write(new_content)  
                print(f"Processed {xml_file_name}")
    else:
        print(f"File not found: {xml_file_name}")

print("All files processed.")