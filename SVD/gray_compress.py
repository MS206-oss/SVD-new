img = cv2.imread('dd.jpg')          # BGR 格式
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray = gray.astype(np.float64) / 255.0   # 归一化处理到[0,1]区间
m, n = gray.shape
U, S, Vt = np.linalg.svd(gray, full_matrices=False)              # SVD 分解
V = Vt.T
k_list = [5, 20, 50, 100]                     # 选择 k 值
fig, axes = plt.subplots(2, 2, figsize=(10, 8))              # 创建子图
axes = axes.flatten()
for i, k in enumerate(k_list):
    Uk = U[:, :k]
    Sk = np.diag(S[:k])
    Vk = V[:, :k]
    recon = Uk @ Sk @ Vk.T
    recon = np.clip(recon, 0, 1)                  # 截断到 [0,1] 并显示
    axes[i].imshow(recon, cmap='gray', vmin=0, vmax=1)
    axes[i].set_title(f'k = {k}')
    axes[i].axis('off')
plt.tight_layout()
plt.show()
