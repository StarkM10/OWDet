import numpy as np
from sklearn import metrics
from munkres import Munkres
from sklearn.metrics import silhouette_score

def purity(y_true, y_pred):
    """
    Calculate the purity of a clustering algorithm.

    Parameters:
    -----------
    y_true : numpy array, shape (n_samples,)
        True cluster assignments.
    y_pred : numpy array, shape (n_samples,)
        Predicted cluster assignments.

    Returns:
    --------
    purity : float
        The purity score.
    """
    # Find the unique cluster labels
    unique_labels = np.unique(y_true)

    # Initialize the contingency matrix
    CM = np.zeros((len(unique_labels), len(np.unique(y_pred))))

    # Populate the contingency matrix
    for i, true_label in enumerate(unique_labels):
        mask = y_true == true_label
        pred_labels = y_pred[mask]
        for j, pred_label in enumerate(np.unique(y_pred)):
            CM[i, j] = np.sum(pred_labels == pred_label)

    # Calculate purity
    purity = np.sum(np.max(CM, axis=1)) / np.sum(CM)

    return purity

def evaluate(label, pred):
    nmi = metrics.normalized_mutual_info_score(label, pred)
    ari = metrics.adjusted_rand_score(label, pred)
    f = metrics.fowlkes_mallows_score(label, pred)
    print(set(label))
    print(len(set(label)))
    # pred_adjusted,_ = get_y_preds(label, pred, len(set(label)))
    pred_adjusted,_ = get_y_preds(label, pred, 80)
    acc = metrics.accuracy_score(pred_adjusted, label)
    pur = purity(label, pred)
    # 计算轮廓系数
    # silhouette_avg = silhouette_score(data, pred)
    # data参数表示数据样本的特征向量。它是一个二维数组或矩阵，其中每一行代表一个样本，每一列代表样本的一个特征。
    return nmi, ari, f, acc, pur

def get_mask(label, pred):
    _ ,mask = get_y_preds(label, pred, len(set(pred)))
    return mask
def calculate_cost_matrix(C, n_clusters):
    cost_matrix = np.zeros((n_clusters, n_clusters))
    # cost_matrix[i,j] will be the cost of assigning cluster i to label j
    for j in range(n_clusters):
        s = np.sum(C[:, j])  # number of examples in cluster i
        for i in range(n_clusters):
            t = C[i, j]
            cost_matrix[j, i] = s - t
    return cost_matrix


def get_cluster_labels_from_indices(indices):
    n_clusters = len(indices)
    cluster_labels = np.zeros(n_clusters)
    for i in range(n_clusters):
        cluster_labels[i] = indices[i][1]
    return cluster_labels


def get_y_preds(y_true, cluster_assignments, n_clusters):
    """
    Computes the predicted labels, where label assignments now
    correspond to the actual labels in y_true (as estimated by Munkres)
    cluster_assignments:    array of labels, outputted by kmeans
    y_true:                 true labels
    n_clusters:             number of clusters in the dataset
    returns:    a tuple containing the accuracy and confusion matrix,
                in that order
    """
    # change
    # t1know_set = [42, 64, 34, 54, 55, 33, 24, 66, 47, 45, 43, 23, 3, 20, 74, 15, 41, 25, 16, 53]
    # t2know_set = [42, 64, 34, 54, 55, 33, 24, 66, 47, 45, 43, 23, 3, 20, 74, 15, 41, 25, 16, 53, 8, 38, 75, 63, 49,11, 30, 32, 39, 17, 36, 62, 78, 46, 12, 35, 26, 13, 37, 0]
    # t3know_set = [42, 64, 34, 54, 55, 33, 24, 66, 47, 45, 43, 23, 3, 20, 74, 15, 41, 25, 16, 53, 8, 38, 75, 63, 49, 11, 30, 32, 39, 17, 36, 62, 78, 46, 12, 35, 26, 13, 37, 0, 57, 59, 70, 73, 52, 2, 21, 14, 67, 22, 6, 60, 28, 19, 76, 44, 1, 10, 29, 4]
    t1know_set = [0,1]

    # 使用字典进行映射
    mapping_dict_gt = {}
    counter = 0
    for num in set(y_true):
        mapping_dict_gt[num] = counter
        counter += 1
    mapping_dict_pr = {}
    counter = 0
    for num in set(cluster_assignments):
        mapping_dict_pr[num] = counter
        counter += 1
    maped_y_true=map_list(y_true,mapping_dict_gt)
    maped_cluster_assignments=map_list(cluster_assignments,mapping_dict_pr)
    num_clusters = len(set(cluster_assignments))
    num_true_labels = len(set(y_true))

    if not num_clusters == num_true_labels:
        # Create a cost matrix based on the pairwise distances between cluster labels and true labels
        # cost_matrix = np.zeros((num_clusters, num_true_labels))
        # for i in range(num_clusters):
        #     for j in range(num_true_labels):
        #         # Compute the cost as the number of elements that need to be reassigned
        #         cost_matrix[i, j] = np.sum((maped_cluster_assignments == i) & (maped_y_true == j))
        confusion_matrix = metrics.confusion_matrix(maped_y_true, maped_cluster_assignments, labels=[i for i in range(max(max(set(cluster_assignments)), max(set(y_true))) + 1)])
    else: 
        confusion_matrix = metrics.confusion_matrix(maped_y_true, maped_cluster_assignments)
        # compute accuracy based on optimal 1:1 assignment of clusters to labels
    cost_matrix = calculate_cost_matrix(confusion_matrix, n_clusters)
    indices = Munkres().compute(cost_matrix)
    kmeans_to_true_cluster_labels = get_cluster_labels_from_indices(indices)

    if np.min(cluster_assignments) != 0:
        cluster_assignments = cluster_assignments - np.min(cluster_assignments)
    y_pred = kmeans_to_true_cluster_labels[maped_cluster_assignments]
    real_y_pred = reverse_map_list(y_pred, mapping_dict_gt)
    mask=np.zeros((n_clusters))
    for indice in indices:
        if indice[1] not in t1know_set :
            mask[indice[0]]=1
    return real_y_pred ,mask

def map_list(lst, mapping):
    mapped_lst = []
    for item in lst:
        mapped_value = mapping.get(item)
        if mapped_value is not None:
            mapped_lst.append(mapped_value)
    return mapped_lst
def reverse_map_list(mapped_lst, mapping):
    reverse_mapping = {v: k for k, v in mapping.items()}
    original_lst = []
    for item in mapped_lst:
        original_value = reverse_mapping.get(item)
        if original_value is not None:
            original_lst.append(original_value)
        else:
            original_lst.append(80)
    return original_lst