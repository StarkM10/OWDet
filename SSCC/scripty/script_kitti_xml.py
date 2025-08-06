import os
import xml.etree.ElementTree as ET

# 定义输入输出文件夹
image_folder = "/media/D/starkm/Modelpth/cc/end1/pre_label_4"
output_txt = "/media/D/starkm/Modelpth/cc/kitti/image_numbers.txt"
output_xml_folder = "/media/D/starkm/Modelpth/cc/kitti/xml_output"

# 创建输出文件夹，如果不存在
if not os.path.exists(output_xml_folder):
    os.makedirs(output_xml_folder)

# 打开txt文件，准备写入image_number
with open(output_txt, "w") as txt_file:
    # 遍历image_input文件夹中的所有图片文件
    for image_file in os.listdir(image_folder):
        if image_file.endswith(".jpg"):
            # 分割文件名，提取信息
            image_number, x_min, y_min, x_max, y_max = image_file[:-4].split('_')
            
            # 将image_number写入txt文件
            txt_file.write(f"{image_number}\n")
            
            # 创建XML文件的根结构
            annotation = ET.Element("annotation")
            filename_elem = ET.SubElement(annotation, "filename")
            filename_elem.text = f"{image_number}.xml"
            
            obj = ET.SubElement(annotation, "object")
            name_elem = ET.SubElement(obj, "name")
            name_elem.text = "kittilabel"
            
            difficult_elem = ET.SubElement(obj, "difficult")
            difficult_elem.text = "0"
            
            bndbox = ET.SubElement(obj, "bndbox")
            xmin_elem = ET.SubElement(bndbox, "xmin")
            xmin_elem.text = x_min
            ymin_elem = ET.SubElement(bndbox, "ymin")
            ymin_elem.text = y_min
            xmax_elem = ET.SubElement(bndbox, "xmax")
            xmax_elem.text = x_max
            ymax_elem = ET.SubElement(bndbox, "ymax")
            ymax_elem.text = y_max
            
            # 生成XML文件树
            tree = ET.ElementTree(annotation)
            # 保存XML文件
            xml_filename = os.path.join(output_xml_folder, f"{image_number}.xml")
            tree.write(xml_filename, encoding="utf-8", xml_declaration=True)

print("处理完成！")
