# 实验3：复杂观测条件下的图像特征匹配

在校园/实验室采集同一场景不同角度、不同距离的图像，人为改变**亮度、分辨率、模糊程度和遮挡比例**，
分别用 **SIFT / ORB** 提取与匹配特征，用 **RANSAC** 剔除误匹配，比较**匹配内点率、运行时间、几何估计误差**，
并给出成功与失败案例。

---

## 1. 目录结构

```
lab3_feature_matching/
├── configs/
│   └── default.json          实验参数（特征参数、比值阈值、RANSAC 阈值、随机种子、路径）
├── datasets/
│   ├── README.md             采集方式、变体参数、命名与配对规则
│   ├── original/             8 张原图（4 视角 × 近/远）
│   └── modified/
│       ├── 亮度/             16 张
│       ├── 分辨率/           16 张
│       ├── 模糊/             16 张
│       └── 遮挡/             24 张
├── models/
│   ├── detector.py           SIFT / ORB 统一封装（cv2.SIFT_create / cv2.ORB_create）
│   └── matcher.py            最近邻 + Lowe 比值检验、RANSAC 单应估计
├── scripts/
│   ├── run_experiment.py     主实验：72 组配对 × 2 种方法
│   ├── eval_synthetic.py     补充实验：已知真值变换下的绝对几何误差
│   ├── make_figures.py       生成图表与汇总表
│   └── make_variants.py      数据构造：由原图生成 4 类变体（可复现数据）
├── utils/
│   ├── io_utils.py           中文路径图像读写、配置加载
│   ├── metrics.py            对称传递误差、四角误差、统计量
│   └── viz.py                匹配可视化（绿=内点，红=外点）
├── results/
│   ├── figures/              图表（fig1~fig6）与 cases/ 单张案例图
│   ├── logs/                 运行日志
│   └── metrics/              metrics.csv、summary_*.csv、synthetic.csv、summary.md、run_info.json
├── README.md
├── requirements.txt
└── report.md                 实验记录与分析
```

## 2. 运行环境

实测环境（详见 `results/metrics/run_info.json`）：

| 项目 | 版本 |
|---|---|
| Python | 3.13.18 |
| OpenCV | 5.1.0（含 SIFT，无需 opencv-contrib） |
| NumPy | 2.5.5 |
| Matplotlib | 3.11.2 |
| 操作系统 | Windows 11 (10.0.22631) |
| 设备 | Intel64 Family 6 Model 154（CPU 运行，无需 GPU） |
| 随机种子 | 2026 |

## 3. 安装

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

## 4. 运行

```bash
# 1) 主实验：72 组配对 × SIFT / ORB，输出指标 csv 与案例图
python scripts/run_experiment.py --config configs/default.json

# 2) 补充实验：已知真值变换（旋转/缩放/透视）下的绝对几何误差
python scripts/eval_synthetic.py

# 3) 生成图表与汇总表（依赖上面两步的输出）
python scripts/make_figures.py

# 4) 可选：由原图重新生成全部变体图（验证数据构造过程）
python scripts/make_variants.py
```

主实验耗时约 1 分钟（CPU，1024 px 长边，每对重复计时 3 次取中位数）。

## 5. 输出

| 文件 | 内容 |
|---|---|
| `results/metrics/metrics.csv` | 每条记录的逐项指标：关键点数、匹配数、内点数、内点率、传递误差、四角误差、各阶段耗时、成功标志、估计的 H |
| `results/metrics/summary_by_condition.csv` | 按「方法 × 条件」聚合 |
| `results/metrics/summary_by_level.csv` | 按「方法 × 条件 × 强度」聚合 |
| `results/metrics/synthetic.csv` | 已知真值变换下的误差 |
| `results/metrics/summary.md` | 上述表格的 Markdown 版，可直接引用 |
| `results/figures/fig1~fig6*.png` | 内点率、耗时、几何误差、强度曲线、真值误差、案例图 |
| `results/figures/cases/*.png` | 每个条件的最佳 / 最差匹配可视化 |
| `results/logs/run_<时间戳>.log` | 完整运行日志（含环境版本、种子、命令） |

## 6. 关键实现说明

1. **统一特征预算**：SIFT 与 ORB 的 `nfeatures` 都设为 2000，避免「特征数不同导致耗时不可比」。
2. **输入归一化**：所有图像长边统一缩放到 1024 px 后再提特征，保证不同原始分辨率的图像在同一尺度上对比。
3. **匹配策略**：Brute-Force + kNN(k=2) + Lowe 比值检验（ratio=0.75）；SIFT 用 L2 距离，ORB 用汉明距离。
4. **误匹配剔除**：`cv2.findHomography(..., cv2.RANSAC, 3.0)`，内点数 ≥ 10 记为成功。
5. **几何误差定义**：
   - 传递误差：内点在估计 H 与其逆变换下的正向/反向投影误差的平均（像素）；
   - 四角误差：图像四角经估计 H 与真值 H 投影后的平均位移（同视角配对真值取单位阵）。
6. **计时**：每对重复 3 次，取总耗时中位数那一次的记录，降低 RANSAC 随机性的影响。
7. **中文路径**：`cv2.imread` 在 Windows 下不支持非 ASCII 路径，统一用 `np.fromfile + cv2.imdecode`。

## 7. 复现步骤（给另一位同学）

1. 安装 Python 3.10+，执行 `pip install -r requirements.txt`。
2. 确认 `datasets/original/` 有 8 张原图、`datasets/modified/` 有 72 张变体（目录结构见上）。
3. 依次运行第 4 节的 1) 2) 3) 三条命令。
4. 将 `results/metrics/summary.md` 中的表格与 `report.md` 记录的数值对比，
   内点率、耗时、误差应在小数点后 2~3 位内一致；随机种子固定为 2026。
5. 图表在 `results/figures/`，案例图在 `results/figures/cases/`。

> 注意：耗时与机器性能强相关，复现时应比较相对趋势而非绝对值；
> 内点率与误差与随机种子、OpenCV 版本弱相关，允许小幅差异。
