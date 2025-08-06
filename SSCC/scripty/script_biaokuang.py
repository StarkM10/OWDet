
import os
import cv2
import xml.etree.ElementTree as ET

# 创建保存标注后图像的文件夹
output_folder = "/media/D/starkm/Document/cc_zebra_bbox_2"
image_folder = "/media/D/datasets/VOC2007/JPEGImages/"
# unknow_flag = "unknow0"
os.makedirs(output_folder, exist_ok=True)

# 创建一个字典来保存每个图像对应的边界框
image_boxes = {}

# 遍历cluster_label文件夹下的所有XML文件
for xml_file in os.listdir("/home/starkmar/Desktop/code/cc/out_extract/train_extract_unknow0_zebra"):
    if not xml_file.endswith(".xml"):
        continue

    # 解析XML文件
    tree = ET.parse(os.path.join("/home/starkmar/Desktop/code/cc/out_extract/train_extract_unknow0_zebra", xml_file))
    root = tree.getroot()

    # 获取图像文件名（不带扩展名）
    img_file = os.path.splitext(xml_file)[0]

    # 初始化当前图像的边界框列表
    if img_file not in image_boxes:
        image_boxes[img_file] = []

    index = 0
    # 查找所有name为"unknow1"的object并将边界框信息存储到列表中
    for obj in root.findall("object"):
        name = obj.find("name").text
        # if name == unknow_flag:
        xmin = float(obj.find("bndbox/xmin").text)
        ymin = float(obj.find("bndbox/ymin").text)
        xmax = float(obj.find("bndbox/xmax").text)
        ymax = float(obj.find("bndbox/ymax").text)
        # image_boxes[img_file].append((xmin, ymin, xmax, ymax))

        img_path = os.path.join(image_folder, img_file + ".jpg")
        image = cv2.imread(img_path)
        cv2.rectangle(image, (int(xmin), int(ymin)), (int(xmax), int(ymax)), (0, 255, 0), 2)
        output_path = os.path.join(output_folder, f"{img_file}_{index}.jpg")
        cv2.imwrite(output_path, image)
        print(f"Processed {img_file}.jpg")
        index +=1

# 遍历所有图像文件，并一次性绘制所有边界框
# for img_file, boxes in image_boxes.items():
#     img_path = os.path.join(image_folder, img_file + ".jpg")
#     image = cv2.imread(img_path)

#     # 在图像上绘制所有边界框
#     for xmin, ymin, xmax, ymax in boxes:
#         cv2.rectangle(image, (int(xmin), int(ymin)), (int(xmax), int(ymax)), (0, 255, 0), 2)
#         # cv2.putText(image, unknow_flag, (int(xmin), int(ymin) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
#     # 将标注后的图像保存到new_images文件夹下
#     output_path = os.path.join(output_folder, img_file + ".jpg")
#     cv2.imwrite(output_path, image)

#     print(f"Processed {img_file}.jpg")

# print("All images processed and saved.")
