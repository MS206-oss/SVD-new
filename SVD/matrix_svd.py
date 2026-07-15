D = np.array([                                            # 原始矩阵 D
    [0, 1, 1, 0, 1, 1, 0],
    [1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1],
    [0, 1, 1, 1, 1, 1, 0],
    [0, 0, 1, 1, 1, 0, 0],
    [0, 0, 0, 1, 0, 0, 0]
], dtype=float)
U, S, Vt = np.linalg.svd(D, full_matrices=False)                   # SVD 分解
V = Vt.T
print("奇异值：")                             # 输出奇异值和能量占比
print(S)
energy = S**2 / np.sum(S**2)
print("能量占比：")
print(energy)
k_values = [1, 2, 3, 4]                        # 绘图
fig, axes = plt.subplots(2, 3, figsize=(10, 6))
axes = axes.flatten()
ax = axes[0]                                 # 原图
im = ax.imshow(D, cmap='gray', interpolation='nearest')
ax.set_title("原图")
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
for i, k in enumerate(k_values):                   # 重建图像
    D_recon = U[:, :k] @ np.diag(S[:k]) @ V[:, :k].T
    ax = axes[i+1]
    im = ax.imshow(D_recon, cmap='gray', interpolation='nearest')
    ax.set_title(f"k = {k} 重建")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
for j in range(len(k_values)+1, len(axes)):                   # 隐藏多余子图
    axes[j].axis('off')
plt.tight_layout()
plt.show()
print("重建误差（Frobenius 范数）：")             # 输出重建误差
for k in k_values:
    D_recon = U[:, :k] @ np.diag(S[:k]) @ V[:, :k].T
    error = np.linalg.norm(D - D_recon, 'fro')
print(f"k = {k} : {error:.4f}")
