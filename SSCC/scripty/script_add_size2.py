import os
import xml.etree.ElementTree as ET
from PIL import Image

def update_xml_with_image_size(xml_dir, img_dir):
    # 遍历XML目录中的所有文件
    for xml_file in os.listdir(xml_dir):
        if xml_file.endswith('.xml'):
            xml_path = os.path.join(xml_dir, xml_file)
            tree = ET.parse(xml_path)
            root = tree.getroot()

            # 获取对应的图像文件名
            filename = root.find('filename').text + '.jpg'  # 假设图片格式为jpg
            img_path = os.path.join(img_dir, filename)

            if os.path.exists(img_path):
                # 读取图像尺寸
                img = Image.open(img_path)
                width, height = img.size
                depth = 3  # 深度统一设为3

                # 创建并插入<size>节点
                size_element = ET.Element('size')
                width_element = ET.SubElement(size_element, 'width')
                width_element.text = str(width)
                height_element = ET.SubElement(size_element, 'height')
                height_element.text = str(height)
                depth_element = ET.SubElement(size_element, 'depth')
                depth_element.text = str(depth)

                # 在<annotation>标签下插入<size>标签
                root.insert(1, size_element)  # 插入到第二个位置

                # 保存修改后的XML
                tree.write(xml_path, encoding='utf-8')

if __name__ == '__main__':
    xml_dir = '/media/D/starkm/Modelpth/cc/kitti/xml_output'  # 替换为你的xml目录路径
    img_dir = '/media/D/starkm/Modelpth/cc/kitti/kitti_change_imagename'  # 替换为你的图像目录路径
    update_xml_with_image_size(xml_dir, img_dir)
