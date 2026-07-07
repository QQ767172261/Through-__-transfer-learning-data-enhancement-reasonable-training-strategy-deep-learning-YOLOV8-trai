通过 **迁移学习 + 数据增强 + 合理训练策略 深度学习YOLOV8训练螺栓识别检测数据集 推理识别检测工业螺栓螺丝检测数据集
@[toc]


---

### **螺栓目标检测数据集信息表**

#### **数据集概述**

| 项目 | 内容 |
|------|------|
| **数据集名称** | 螺栓目标检测数据集 |
| **图像数量** | 337 张高清工业图像 |
| **拍摄特点** | 多角度拍摄，涵盖不同视角与成像条件 |
| **标注格式** | `.txt`（YOLO 格式，归一化坐标） |
| **适用框架** | YOLO 系列（YOLOv5/v8/v11等）、其他支持YOLO格式的目标检测模型 |
| **应用场景** | 工业质检、智能制造、自动化缺陷检测、零件识别与分类 |
| **数据特点** | 专业标注，边缘清晰，特征明确，适用于高精度工业检测任务 |

---

#### **类别标签信息表**

| 类别编号 | 英文名称 | 中文名称 | 说明 |
|----------|----------|----------|------|
| 0 | blur bolt | 模糊螺栓 | 成像不清晰的螺栓，用于检测图像质量问题或装配异常 |
| 1 | bolt head | 螺栓头部 | 螺栓的顶部结构，常用于定位与完整性检测 |
| 2 | bolt nut | 螺栓螺母 | 配合螺栓使用的螺母部件，用于连接状态识别 |
| 3 | bolt side | 螺栓侧面 | 螺栓侧视图，可用于判断安装角度、松动或缺失 |


![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1e7e5f4535b64981bf866e52129ae256.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c81f4ee59495466198e8543ea8f19931.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ad42a329820048efac093bfe22863c64.png)
= YOLOv8 现代目标检测模型进行训练和部署。

虽然样本量（337 张），通过 **迁移学习 + 数据增强 + 合理训练策略**，可实现高精度的螺栓部件识别。

---

下

## 🛠️ 一、环境搭建（支持 GPU 加速）

### 1. 安装 NVIDIA 驱动和 CUDA

```bash
# 检查 GPU 是否可用
nvidia-smi
```

确保输出中显示您的 GPU 型号和 CUDA 版本（如 12.4）。若未安装，请前往：
👉 [NVIDIA 官网下载驱动](https://www.nvidia.com/Download/index.aspx)

---

### 2. 安装 Anaconda

下载地址：[https://www.anaconda.com/products/distribution](https://www.anaconda.com/products/distribution)

安装后打开 **Anaconda Prompt**（Windows）或终端（Linux/macOS）

---

### 3. 创建 Python 虚拟环境

```bash
# 创建名为 bolt_yolo 的环境
conda create -n bolt_yolo python=3.10

# 激活环境
conda activate bolt_yolo
```

---

### 4. 安装 PyTorch（支持 GPU）

推荐使用 CUDA 11.8 或 12.1：

```bash
# 示例：CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

验证是否成功：

```python
python -c "import torch; print(torch.cuda.is_available())"
# 应输出 True
```

---

### 5. 安装 YOLOv8 和其他依赖

```bash
# 安装 Ultralytics YOLOv8（官方最新版）
pip install ultralytics

# 安装 OpenCV 和可视化工具
pip install opencv-python opencv-python-headless matplotlib numpy tqdm

# 日志与评估
pip install tensorboard scikit-learn
```

验证安装：

```bash
yolo version
# 输出应为：8.1.x 或更高
```

---

## 📁 二、数据集结构与 `data.yaml` 配置

### 文件结构（建议组织方式）

```
bolt_dataset/
├── images/
│   ├── train/        # 约 270 张 (337 × 0.8)
│   └── val/          # 约 67 张 (337 × 0.2)
├── labels/
│   ├── train/
│   └── val/
└── data.yaml
```

> ✅ 假设您已按 80%:20% 划分训练集与验证集。若未划分，请使用以下脚本自动划分。

---

### ✅ `data.yaml` 内容

```yaml
# data.yaml
train: ./bolt_dataset/images/train
val: ./bolt_dataset/images/val

# 类别数量
nc: 4

# 类别名称（顺序必须与 label 中的 class_id 一致）
names: 
  - blur_bolt
  - bolt_head
  - bolt_nut
  - bolt_side
```

> 💡 保存为 `bolt_dataset/data.yaml`

---

## 🚀 三、训练代码：`train.py`

由于样本较少，我们将使用 **强数据增强 + 预训练模型 + 早停机制** 来防止过拟合。

```python
# train.py
from ultralytics import YOLO
import torch

# ================== 配置参数 ==================
DATA_CONFIG = 'bolt_dataset/data.yaml'            # 数据集配置文件
MODEL_NAME = 'yolov8s.pt'                         # 使用 small 模型（小样本推荐）
PROJECT = 'runs/bolt_detection'                   # 项目保存路径
EXPERIMENT_NAME = 'yolov8s_bolt_industrial'       # 实验名称
EPOCHS = 200                                      # 小样本可多训几轮
BATCH_SIZE = 16                                   # 根据显存调整（建议 ≥ 6GB GPU）
IMG_SIZE = 640                                    # 输入尺寸
DEVICE = 0 if torch.cuda.is_available() else 'cpu'

# ================ 加载预训练模型（迁移学习）===============
model = YOLO(MODEL_NAME)

# ================ 开始训练 ================
results = model.train(
    data=DATA_CONFIG,
    epochs=EPOCHS,
    batch=BATCH_SIZE,
    imgsz=IMG_SIZE,
    project=PROJECT,
    name=EXPERIMENT_NAME,
    exist_ok=True,
    device=DEVICE,
    workers=4,
    optimizer='AdamW',              # 小样本更稳定
    lr0=0.001,                      # 初始学习率
    lrf=0.1,                        # 最终学习率 = lr0 * lrf
    momentum=0.937,
    weight_decay=0.0005,
    patience=50,                    # 早停：50轮无提升则停止
    save=True,
    save_period=10,
    cache=False,                    # 若内存充足可设为 True
    single_cls=False,
    close_mosaic=10,                # 最后10轮关闭 Mosaic
    augment=True,
    # 强数据增强（提升泛化能力）
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=15.0,                   # 旋转增强（适合多角度螺栓）
    translate=0.2,
    scale=0.5,
    shear=0.0,
    flipud=0.0,
    fliplr=0.5                      # 左右翻转
)

print("✅ 训练完成！")
print(f"最佳模型保存路径：{PROJECT}/{EXPERIMENT_NAME}/weights/best.pt")
```

> 📌 训练完成后，最佳模型保存在：
> ```
> runs/bolt_detection/yolov8s_bolt_industrial/weights/best.pt
> ```

---

## 🔍 四、推理代码：`detect.py`

```python
# detect.py
from ultralytics import YOLO
import cv2
import os

# ================== 配置参数 ==================
MODEL_PATH = 'runs/bolt_detection/yolov8s_bolt_industrial/weights/best.pt'
SOURCE = 'test_images/'              # 可为图片、视频、摄像头、文件夹
CONF_THRESHOLD = 0.3                 # 工业质检建议低阈值提高召回
IOU_THRESHOLD = 0.45
SHOW_RESULT = True
SAVE_RESULT = True
OUTPUT_DIR = 'runs/detect/bolt_output'

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ================ 加载模型 ================
model = YOLO(MODEL_PATH)

# ================ 推理 ================
results = model.predict(
    source=SOURCE,
    conf=CONF_THRESHOLD,
    iou=IOU_THRESHOLD,
    save=SAVE_RESULT,
    project=OUTPUT_DIR,
    name='detection',
    exist_ok=True,
    imgsz=640,
    device=DEVICE,
    show=SHOW_RESULT,
    stream=True
)

# ================ 遍历结果 ================
for r in results:
    im_array = r.plot()
    if SHOW_RESULT:
        cv2.imshow('Bolt Detection', im_array)
        if cv2.waitKey(1) == ord('q'):
            break

cv2.destroyAllWindows()
print(f"✅ 推理完成！结果保存在: {OUTPUT_DIR}")
```

> ✅ 支持输入类型：
> - 图片：`'bolt_001.jpg'`
> - 视频：`'production_line.mp4'`
> - 摄像头：`0`

---

## 📊 五、评估代码：`val.py`

```python
# val.py
from ultralytics import YOLO

# ================== 配置参数 ==================
MODEL_PATH = 'runs/bolt_detection/yolov8s_bolt_industrial/weights/best.pt'
DATA_CONFIG = 'bolt_dataset/data.yaml'
IMG_SIZE = 640
BATCH_SIZE = 16
CONF_THRESHOLD = 0.001
DEVICE = 0 if torch.cuda.is_available() else 'cpu'

# ================ 加载模型 ================
model = YOLO(MODEL_PATH)

# ================ 评估 ================
metrics = model.val(
    data=DATA_CONFIG,
    imgsz=IMG_SIZE,
    batch=BATCH_SIZE,
    conf=CONF_THRESHOLD,
    iou=0.6,
    device=DEVICE,
    plots=True,           # 生成 PR 曲线、混淆矩阵
    save_json=True        # 生成 predictions.json
)

# ================ 打印关键指标 ================
print("\n" + "="*50)
print("📊 螺栓部件检测模型评估结果")
print("="*50)
print(f"mAP@0.5:        {metrics.box.map50:.4f}")
print(f"mAP@0.5:0.95:   {metrics.box.map:.4f}")
print(f"Precision:      {metrics.box.precision.mean():.4f}")
print(f"Recall:         {metrics.box.recall.mean():.4f}")
print(f"F1 Score:       {metrics.box.f1.mean():.4f}")

# 按类别输出 AP
class_names = ['blur_bolt', 'bolt_head', 'bolt_nut', 'bolt_side']
for i, name in enumerate(class_names):
    print(f"{name:12} AP50: {metrics.box.ap[i]:.4f}")

print("="*50)
```

---


![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/756f4d0ac1d840788382173575a522ab.png)

