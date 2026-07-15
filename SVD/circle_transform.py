import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False    # 用来正常显示负号
t = np.linspace(0, 2*np.pi, 100)
c = np.array([np.cos(t), np.sin(t)])          # 单位圆
A = np.array([[3,1],[0,2]])                   # 变换矩阵
e = A @ c                                      # 椭圆
plt.plot(c[0], c[1], 'b', label='单位圆')
plt.plot(e[0], e[1], 'r', label='变换后椭圆')
plt.xlabel('x')
plt.ylabel('y')
plt.title('线性变换：单位圆 → 椭圆')
plt.axis('equal')
plt.legend()
plt.grid(True)
plt.show()
