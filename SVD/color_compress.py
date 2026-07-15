img = cv2.imread('dd.jpg')
if img is None:
    raise FileNotFoundError("图片 dd.jpg 未找到，请检查路径")
img = img[:, :, ::-1].astype(np.float64) / 255.0
m, n, _ = img.shape
R, G, B = img[:, :, 0], img[:, :, 1], img[:, :, 2]
UR, SR, VRt = np.linalg.svd(R, full_matrices=False)               #SVD
UG, SG, VGt = np.linalg.svd(G, full_matrices=False)
UB, SB, VBt = np.linalg.svd(B, full_matrices=False)
VR, VG, VB = VRt.T, VGt.T, VBt.T
k_list = [5, 20, 50, 100]
original_size = m * n * 3
fig1, axes = plt.subplots(2, 2, figsize=(10, 8))            #重建子图
axes = axes.flatten()
for idx, k in enumerate(k_list):
    R_recon = UR[:, :k] @ np.diag(SR[:k]) @ VR[:, :k].T
    G_recon = UG[:, :k] @ np.diag(SG[:k]) @ VG[:, :k].T
    B_recon = UB[:, :k] @ np.diag(SB[:k]) @ VB[:, :k].T
    recon = np.stack([R_recon, G_recon, B_recon], axis=2)
    recon = np.clip(recon, 0, 1)
    axes[idx].imshow(recon)
    axes[idx].set_title(f'k = {k}')
    axes[idx].axis('off')
    error = np.sqrt(np.sum((img - recon)**2)) / np.sqrt(np.sum(img**2))
    compressed = 3 * k * (m + n + 1)
    ratio = compressed / original_size
    img_uint8 = (img * 255).astype(np.uint8)
    recon_uint8 = (recon * 255).astype(np.uint8)
    ssim_val = sewar_ssim(img_uint8, recon_uint8)[0]
    print(f'k={k:3d}, 相对误差={error:.4f}, 压缩率={ratio:.4f}, SSIM={ssim_val:.4f}')
fig1.tight_layout()
fig2 = plt.figure(figsize=(8, 5))                   #奇异值曲线
plt.plot(SR, 'r-', label='R通道', linewidth=1.5)
plt.plot(SG, 'g-', label='G通道', linewidth=1.5)
plt.plot(SB, 'b-', label='B通道', linewidth=1.5)
plt.legend()
plt.title('RGB三通道奇异值衰减曲线')
plt.xlabel('序号 k')
plt.ylabel('奇异值 σ_k')
plt.grid(True, linestyle='--', alpha=0.6)
fig2.tight_layout()
plt.show()
