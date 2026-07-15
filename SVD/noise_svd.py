img = cv2.imread('dd.jpg')                #读取图像并转灰度
if img is None:
    raise FileNotFoundError("图片 dd.jpg 未找到")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray = gray.astype(np.float64) / 255.0            #im2double
noise_density = 0.05                       #添加椒盐噪声
from skimage.util import random_noise            #使用skimage的随机噪声
noise_img = random_noise(gray, mode='s&p', amount=noise_density)
U, S, Vt = np.linalg.svd(noise_img, full_matrices=False)            #SVD
V = Vt.T
k_list = [20, 50, 100]                      #设置 k 值
fig = plt.figure(figsize=(12, 8))               #创建图窗并显示

ax1 = plt.subplot(2, 3, 1)
plt.imshow(gray, cmap='gray')
plt.title('原图')
plt.axis('off')
ax2 = plt.subplot(2, 3, 2)               # 噪声图
plt.imshow(noise_img, cmap='gray')
plt.title('椒盐噪声图')
plt.axis('off')
ax3 = plt.subplot(2, 3, 3)
ax3.axis('off')
for i, k in enumerate(k_list):                 # 低秩重建
    recon = U[:, :k] @ np.diag(S[:k]) @ V[:, :k].T
    recon = np.clip(recon, 0, 1)
ax = plt.subplot(2, 3, i + 4)
    plt.imshow(recon, cmap='gray')
    plt.axis('off')
   gray_uint8 = (gray * 255).astype(np.uint8)            # 计算 SSIM
    recon_uint8 = (recon * 255).astype(np.uint8)
    ssim_val = sewar_ssim(gray_uint8, recon_uint8)[0]
err = np.sqrt(np.sum((gray - recon) ** 2)) / np.sqrt(np.sum(gray ** 2))   # 计算相对误差（Frobenius 范数）
    plt.title(f'k = {k}\nSSIM = {ssim_val:.4f}\n误差 = {err:.4f}')
    print(f'k={k}, SSIM={ssim_val:.4f}, 相对误差={err:.4f}')
plt.tight_layout()
plt.show()
