import os
import shutil
from PIL import Image
import xml.etree.ElementTree as ET
image_list = []
def copy_images_by_txt(img_dir, txt_path, output_dir):
    # 如果目标目录不存在，创建它
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 读取文本文件，获取图片文件名列表
    with open(txt_path, 'r') as f:
        image_names = f.read().splitlines()

    # 遍历图片文件名
    for img_name in image_names:
        img_name_ok = img_name + ".png"
        img_path = os.path.join(img_dir, img_name_ok)
        
        # 检查图片是否存在于源目录中
        if os.path.exists(img_path):
            with Image.open(img_path) as img:
                rgb_img = img.convert('RGB')
                new_img_name = "k_"+img_name_ok.replace('.png', '.jpg')
                # new_img_path = os.path.join(output_dir, new_img_name)
                # rgb_img.save(new_img_path, 'JPEG')
                image_list.append(new_img_name[:-4])
                print(f"save  pic {new_img_name}ok")
        
        # xml

        # xml_file_path = os.path.join(input_xml_dir, img_name+".xml")
        # tree = ET.parse(xml_file_path)
        # root = tree.getroot()
        # filename_element = root.find('filename')
        # filename_element.text = f"k_{img_name}"
        # tree.write(xml_file_path)

        # os.rename(xml_file_path, os.path.join(input_xml_dir, "k_"+img_name+".xml") )
    

                        
    with open(output_txt,"w") as file:
        for item in image_list:
            file.write(item + '\n')
    print(f"save txt ok")

# 示例用法
input_xml_dir = '/media/D/starkm/Modelpth/cc/kitti/xml_output'
img_dir = '/media/D/dataset/Object_Detection/kitty/JPEGImages'  # 替换为你的图片文件夹路径
txt_path = '/media/D/starkm/Modelpth/cc/kitti/filter_image_numbers.txt'  # 替换为你的txt文件路径
output_dir = '/media/D/starkm/Modelpth/cc/kitti/kitti_change_imagename'  # 替换为你想保存图片的目录
output_txt = '/media/D/starkm/Modelpth/cc/kitti/kitti_change_imagename_txt.txt'
copy_images_by_txt(img_dir, txt_path, output_dir)
