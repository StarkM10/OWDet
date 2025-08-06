import matplotlib.pyplot as plt


purity_values = [1.0, 0.947, 0.267, 0.323, 0.101]  
sample_numbers = [5, 942, 823, 564, 495]  
labels = ['Top1 (tennis)', 'Top2 (zebra)', 'Top3 (toilet)', 'Top4 (bed)', 'Top5 (suitcase)'] 


fig, ax = plt.subplots(figsize=(10, 6))
plt.rcParams.update({'font.size': 12})

ax.set_xlabel('Silhouette Coefficient')
ax.set_ylabel('Purity (%)')


ax.set_ylim(0, 1.0)
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_yticklabels(['0%', '20%', '40%', '60%', '80%', '100%'])
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels)
# ax.set_title('Purity vs. Silhouette Coefficient',y=1.06)


bars = ax.bar(range(len(purity_values)), purity_values)

# 添加样本数量
for i, (bar, sample_num, purity) in enumerate(zip(bars, sample_numbers, purity_values)):
    height = bar.get_height()
    ax.annotate(f'sample_num: {sample_num}\nPurity: {purity * 100:.1f}%',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),  # 3 points vertical offset
                textcoords="offset points",
                ha='center', va='bottom')

# plt.subplots_adjust(top=0.9)
plt.show()
pass