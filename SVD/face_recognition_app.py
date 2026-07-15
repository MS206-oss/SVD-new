import numpy as np
import cv2
import zipfile
import streamlit as st
import matplotlib.pyplot as plt
import base64
from io import BytesIO
from sklearn.preprocessing import normalize   #余弦距离
def augment_image(img_gray):                   #数据增强函数
    """
    对单张灰度图像进行数据增强，返回增强后的图像列表（包含原图）
    img_gray: 二维numpy数组，灰度图，值范围0~255（uint8）
    """
    augmented = [img_gray]                     # 原图
    # 水平翻转
    flipped = cv2.flip(img_gray, 1)
    augmented.append(flipped)
    # 小角度旋转
    h, w = img_gray.shape
    center = (w // 2, h // 2)
    for angle in [-10, -5, 5, 10]:
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated=cv2.warpAffine(img_gray,M,(w,h),borderMode=cv2.BORDER_REPLICATE)
        augmented.append(rotated)
    # 亮度调整
    for factor in [0.8, 1.2]:
        bright = np.clip(img_gray.astype(np.float32) * factor, 0, 255).astype(np.uint8)
        augmented.append(bright)
    # 轻微平移
    h_shift, w_shift = int(h*0.05), int(w*0.05)
    M_left = np.float32([[1,0,w_shift],[0,1,0]])
    shifted_left=cv2.warpAffine(img_gray,M_left,(w,h),borderMode=cv2.BORDER_REPLICATE)
    augmented.append(shifted_left)
    M_right = np.float32([[1,0,-w_shift],[0,1,0]])
    shifted_right=cv2.warpAffine(img_gray,M_right,(w,h),borderMode=cv2.BORDER_REPLICATE)
    augmented.append(shifted_right)
    M_up = np.float32([[1,0,0],[0,1,-h_shift]])
    shifted_up=cv2.warpAffine(img_gray,M_up,(w,h),borderMode=cv2.BORDER_REPLICATE)
    augmented.append(shifted_up)
    M_down = np.float32([[1,0,0],[0,1,h_shift]])
    shifted_down=cv2.warpAffine(img_gray,M_down,(w,h),borderMode=cv2.BORDER_REPLICATE)
    augmented.append(shifted_down)
    return augmented
#读取图片为灰度数组
def read_image_as_array(file_bytes, size=(100, 100)):
    arr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = cv2.resize(img, size)
    return img

#读取图片并归一化到 [0,1] 返回向量
def read_image_normalized(file_bytes, size=(100, 100)):
    img = read_image_as_array(file_bytes, size)
    if img is None:
        return None
    img_float = img.astype(np.float32) / 255.0
    # 调试输出
    print(f"[DEBUG] test image - min: {img_float.min():.3f}, max: {img_float.max():.3f}, mean: {img_float.mean():.3f}")
    return img_float.flatten()
# 从 zip 中读取并增强图片
def extract_faces_from_zip(zip_file, size=(100, 100)):
    faces = []
    labels = []
    with zipfile.ZipFile(zip_file) as zf:
        file_list = zf.namelist()
        folder_dict = {}
        for fname in file_list:
            if fname.endswith('/'):
                continue
            parts = fname.split('/')
            if len(parts) >= 2:
                folder = parts[0]
                folder_dict.setdefault(folder, []).append(fname)
        for person, files in folder_dict.items():
            for fname in files:
                try:
                    data = zf.read(fname)
                    img_array = read_image_as_array(data, size)  # uint8
                    if img_array is None:
                        continue
                    augmented_imgs = augment_image(img_array)
                    for aug_img in augmented_imgs:
                        face_vec = aug_img.astype(np.float32).flatten() / 255.0
                        faces.append(face_vec)
                        labels.append(person)
                except Exception as e:
                    continue
    if len(faces) == 0:
        return None, None, None
    X = np.column_stack(faces)
    print(f"[DEBUG] Training X - min: {X.min():.3f}, max: {X.max():.3f}, mean: {X.mean():.3f}")
    return X, labels, size
#特征脸计算
def compute_eigenfaces(X_centered, k):
    d, N = X_centered.shape
    if N < d:
        A = X_centered.T @ X_centered
        eigvals, eigvecs = np.linalg.eigh(A)
        idx = np.argsort(eigvals)[::-1]
        eigvals = eigvals[idx]
        eigvecs = eigvecs[:, idx]
        S = np.sqrt(np.maximum(eigvals, 0))
        V = eigvecs
        U = X_centered @ V @ np.diag(1.0 / (S + 1e-8))
        return U[:, :k], S[:k], V[:, :k].T
    else:
        U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
        return U[:, :k], S[:k], Vt[:k, :]
def project(X_centered, U_k):
    return U_k.T @ X_centered
#Streamlit界面
st.set_page_config(page_title="SVD人脸识别系统 (余弦距离)", layout="wide")
st.title("基于 SVD 的人脸识别 ")
st.markdown("上传按人分文件夹的 zip 包训练，然后测试同一人的不同照片。")
with st.sidebar:
    st.header("训练参数")
    k = st.slider("保留的特征脸个数 (k)", 1, 150, 80, 1)
    # 余弦距离阈值（范围0~2，通常0.2~0.5表示相似）
    cos_threshold = st.number_input("余弦距离阈值", min_value=0.0, max_value=1.0, value=0.35, step=0.01)
    ratio_threshold = st.number_input("距离比值阈值 (越小越严格)", min_value=0.0, max_value=2.0, value=0.65, step=0.05)
    zip_file = st.file_uploader("上传训练集 Zip 包", type=['zip'])
    train_button = st.button("开始训练", type="primary")
    st.markdown("---")
    st.markdown("**要求**：zip 内部按人名建文件夹，每人至少3张正面照。")
if train_button and zip_file is not None:
    with st.spinner("训练中（含数据增强）..."):
        X_raw, labels, img_size = extract_faces_from_zip(zip_file)
        if X_raw is None:
            st.sidebar.error("未找到有效图片，请检查 zip 结构")
        else:
            mu = np.mean(X_raw, axis=1, keepdims=True)
            print(f"[DEBUG] mu - min: {mu.min():.3f}, max: {mu.max():.3f}, mean: {mu.mean():.3f}")
            X_centered = X_raw - mu
            U_k, S, Vt = compute_eigenfaces(X_centered, k)
            train_proj = project(X_centered, U_k)
            # 预计算训练投影的L2归一化
            train_proj_norm = normalize(train_proj.T, norm='l2').T
            st.session_state['model'] = {
                'mu': mu, 'U_k': U_k, 'S': S,
                'train_proj': train_proj,
                'train_proj_norm': train_proj_norm,
                'labels': labels,
                'img_size': img_size,
                'X_raw': X_raw
            }
            st.sidebar.success(f"训练完成！共 {X_raw.shape[1]} 张图片（含增强），{len(set(labels))} 人。")
            st.rerun()
elif train_button and zip_file is None:
    st.sidebar.error("请先上传 zip 文件")
# 显示训练结果和识别界面
if 'model' in st.session_state:
    model = st.session_state['model']
    mu = model['mu']
    U_k = model['U_k']
    S = model['S']
    train_proj = model['train_proj']
    train_proj_norm = model['train_proj_norm']
    labels = model['labels']
    img_size = model['img_size']
    X_raw = model['X_raw']
    col_left, col_right = st.columns([1, 1])
    with col_left:
        st.subheader("奇异值分布")
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.plot(range(1, len(S)+1), S, 'b-o', markersize=3)
        ax.set_xlabel("奇异值序号")
        ax.set_ylabel("奇异值大小")
        ax.grid(True)
        st.pyplot(fig)
        st.subheader("累积能量占比")
        energy = S**2
        cum_energy = np.cumsum(energy) / np.sum(energy)
        fig2, ax2 = plt.subplots(figsize=(6, 3))
        ax2.plot(range(1, len(cum_energy)+1), cum_energy, 'r-')
        ax2.axhline(y=0.9, color='k', linestyle='--', label='90% 能量')
        ax2.set_xlabel("保留奇异值个数 k")
        ax2.set_ylabel("累积能量占比")
        ax2.legend()
        ax2.grid(True)
        st.pyplot(fig2)
        if train_proj.shape[0] >= 2:
            st.subheader("训练样本投影 (前两个主成分)")
            fig3, ax3 = plt.subplots(figsize=(6, 4))
            unique_labels = list(set(labels))
            colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
            for lab, col in zip(unique_labels, colors):
                idx = [i for i, l in enumerate(labels) if l == lab]
                x_vals = train_proj[0, idx]
                y_vals = train_proj[1, idx]
                ax3.scatter(x_vals, y_vals, label=lab, color=col, alpha=0.8)
            ax3.set_xlabel("PC1")
            ax3.set_ylabel("PC2")
            ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            ax3.grid(True)
            st.pyplot(fig3)
    with col_right:
        st.subheader("平均脸")
        fig_mu, ax_mu = plt.subplots()
        ax_mu.imshow(mu.reshape(img_size), cmap='gray')
        ax_mu.axis('off')
        st.pyplot(fig_mu)
        st.subheader("特征脸 (前5个)")
        cols = st.columns(5)
        for i in range(min(5, len(S))):
            ef = U_k[:, i].reshape(img_size)
            ef_norm = (ef - ef.min()) / (ef.max() - ef.min() + 1e-8)
            fig_ef, ax_ef = plt.subplots()
            ax_ef.imshow(ef_norm, cmap='gray')
            ax_ef.set_title(f"EF {i+1}")
            ax_ef.axis('off')
            with cols[i]:
                st.pyplot(fig_ef)
    #识别测试区域
    st.markdown("---")
    st.header("实时人脸识别测试 ")
    test_file = st.file_uploader("上传一张测试照片", type=['jpg', 'png', 'jpeg'], key="test")
    if test_file is not None:
        test_vec = read_image_normalized(test_file.getvalue(), size=img_size)
        if test_vec is None:
            st.error("无法读取图片，请检查格式")
        else:
            # 中心化
            test_centered = test_vec.reshape(-1, 1) - mu
            # 投影到特征脸空间
            test_proj = U_k.T @ test_centered
            # L2 归一化测试投影
            test_norm = test_proj / (np.linalg.norm(test_proj) + 1e-8)
            # 计算与所有训练样本的余弦距离
            cos_dists = 1 - np.dot(test_norm.T, train_proj_norm).flatten()
            # 排序
            idx_sorted = np.argsort(cos_dists)
            min_dist = cos_dists[idx_sorted[0]]
            second_min = cos_dists[idx_sorted[1]]
            ratio = min_dist / (second_min + 1e-8)
            best_label = labels[idx_sorted[0]]

            # 显示距离信息
            st.write(f"**最小余弦距离**: {min_dist:.4f}, **比值**: {ratio:.4f}")

            # 判定
            if min_dist < cos_threshold and ratio < ratio_threshold:
                recognized = True
                result_msg = f" 识别为: {best_label} (余弦距离={min_dist:.3f}, 比值={ratio:.2f})"
            else:
                recognized = False
                best_label = "未知"
                result_msg = f" 未识别 (余弦距离={min_dist:.3f}, 比值={ratio:.2f})"

            col1, col2 = st.columns(2)
            with col1:
                st.subheader("测试照片")
                fig_test, ax_test = plt.subplots()
                ax_test.imshow(test_vec.reshape(img_size), cmap='gray')
                ax_test.axis('off')
                st.pyplot(fig_test)
            with col2:
                if recognized:
                    st.subheader("最佳匹配训练样本")
                    matched = X_raw[:, idx_sorted[0]].reshape(img_size)
                    fig_match, ax_match = plt.subplots()
                    ax_match.imshow(matched, cmap='gray')
                    ax_match.set_title(best_label)
                    ax_match.axis('off')
                    st.pyplot(fig_match)
                else:
                    st.subheader("未匹配到已知人员")
                    st.image(np.zeros((img_size[0], img_size[1])), caption="无匹配")
            if recognized:
                st.success(result_msg)
            else:
                st.warning(result_msg)

    # 导出报告按钮
    st.markdown("---")
    if st.button("导出报告 (HTML)"):
        fig1, ax1 = plt.subplots()
        ax1.plot(range(1, len(S)+1), S)
        ax1.set_title("奇异值分布")
        sv_buf = BytesIO()
        fig1.savefig(sv_buf, format='png')
        sv_b64 = base64.b64encode(sv_buf.getvalue()).decode()
        plt.close(fig1)

        cum_energy = np.cumsum(S**2) / np.sum(S**2)
        fig2, ax2 = plt.subplots()
        ax2.plot(range(1, len(cum_energy)+1), cum_energy)
        ax2.axhline(y=0.9, color='r', linestyle='--')
        ax2.set_title("能量累积曲线")
        en_buf = BytesIO()
        fig2.savefig(en_buf, format='png')
        en_b64 = base64.b64encode(en_buf.getvalue()).decode()
        plt.close(fig2)
        html = f"""
        <html>
        <head><meta charset="utf-8"><title>SVD人脸识别报告</title></head>
        <body>
        <h2>SVD人脸识别训练报告</h2>
        <p>保留特征脸个数 k = {k}</p>
        <p>训练样本数（含增强） = {X_raw.shape[1]}</p>
        <p>人数 = {len(set(labels))}</p>
        <h3>奇异值分布</h3>
        <img src="data:image/png;base64,{sv_b64}">
        <h3>能量累积曲线</h3>
        <img src="data:image/png;base64,{en_b64}">
        </body>
        </html>
        """
        b64 = base64.b64encode(html.encode()).decode()
        href = f'<a href="data:text/html;base64,{b64}" download="svd_report.html">点击下载报告</a>'
        st.markdown(href, unsafe_allow_html=True)
