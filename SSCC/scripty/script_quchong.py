# 定义文件路径
input_file = "/media/D/starkm/Modelpth/cc/kitti/image_numbers.txt"
output_file = "/media/D/starkm/Modelpth/cc/kitti/filter_image_numbers.txt"

# 读取文件
with open(input_file, "r") as file:
    lines = file.readlines()

# 处理每一行，去重并保持原始顺序
with open(output_file, "w") as output:
    for line in lines:
        # 将每行按空格或逗号等符号分割为数字，去重并保持顺序
        numbers = line.strip().split()
        unique_numbers = list(dict.fromkeys(numbers))  # 利用字典去重并保持顺序
        # 将去重后的数字重新组合成字符串写入文件
        output.write(" ".join(unique_numbers) + "\n")

print("去重完成，结果已保存到 output.txt 文件中！")
