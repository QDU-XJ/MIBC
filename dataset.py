
import os  
import numpy as np  
import pandas as pd  
import torch  
from torch.utils.data import Dataset  
import SimpleITK as sitk  
from scipy.ndimage import rotate  
import cv2
from config import Config

class SurvivalLabelProcessor:
    def __init__(self):
        self.data = None
        self.clean_values = None
        
    def process_data(self, df):
        """处理生存数据标签"""
        # 假设生存时间在第47列，事件状态在第46列
        survival_time = df.iloc[:, 46].values
        event_status = df.iloc[:, 45].values
        
        # 清洗数据
        survival_time = np.array([float(t) if not pd.isna(t) else 0.0 for t in survival_time])
        event_status = np.array([float(e) if not pd.isna(e) else 0.0 for e in event_status])
        
        # 存储清洗后的值
        if self.clean_values is None:
            self.clean_values = {}
        
        self.clean_values[46] = survival_time
        self.clean_values[45] = event_status
        
        print(f"生存数据统计: 平均时间={np.mean(survival_time):.2f}月, 事件比例={np.mean(event_status):.2%}")

class MedicalDataset(Dataset):  
    def __init__(self, config, total_table_path, is_train=True):  
        self.config = config  
        self.is_train = is_train  
        
        print(f"正在读取数据: {total_table_path}")  
        self.total_df = pd.read_excel(total_table_path)  
        self.total_df = self.total_df.iloc[1:].reset_index(drop=True)  
        
        self.case_ids = self.total_df.iloc[:, 1].astype(str).values  
        print(f"成功加载 {len(self.case_ids)} 个病例")  
        
        # 处理标签数据  
        self.label_processor = SurvivalLabelProcessor()  
        self.label_processor.process_data(self.total_df)  

    def _load_image(self, image_path):  
        """加载图像数据"""  
        try:  
            # 尝试使用SimpleITK读取
            try:
                image = sitk.ReadImage(image_path)  
                image_array = sitk.GetArrayFromImage(image)  
            except:
                # 如果失败，尝试使用OpenCV读取
                image_array = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
                if image_array is None:
                    raise Exception(f"无法读取图像: {image_path}")
            
            # 确保尺寸一致
            if image_array.shape != self.config.IMAGE_SIZE:
                image_array = cv2.resize(image_array, self.config.IMAGE_SIZE)
                
            # 转换为张量
            image_tensor = torch.from_numpy(image_array).float()  
            if image_tensor.dim() == 2:  
                image_tensor = image_tensor.unsqueeze(0)  
                
            # 标准化
            if image_tensor.max() > 0:
                image_tensor = image_tensor / image_tensor.max()
                
            return image_tensor  
        except Exception as e:  
            print(f"Error loading image {image_path}: {str(e)}")  
            return torch.zeros((1, *self.config.IMAGE_SIZE))  

    def random_rotate_improved(self, ct_tensor, mask_tensor):
        """改进的旋转增强 - 使用更小的角度范围，更适合医学图像"""
        if not self.is_train or np.random.random() > 0.025:  # 概率0.2，与图中一致
            return ct_tensor, mask_tensor
            
        # 使用±5度旋转范围，与图中一致
        angle = np.random.uniform(-5, 5)
        ct_np = ct_tensor.numpy()
        mask_np = mask_tensor.numpy()
        
        # 使用边界反射模式
        rotated_ct = np.zeros_like(ct_np)
        rotated_mask = np.zeros_like(mask_np)
        
        for c in range(ct_np.shape[0]):
            # 获取旋转矩阵
            height, width = ct_np[c].shape
            center = (width / 2, height / 2)
            rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            
            # 应用旋转，使用边界反射模式
            rotated_ct[c] = cv2.warpAffine(ct_np[c], rotation_matrix, (width, height), 
                                          borderMode=cv2.BORDER_REFLECT)
            rotated_mask[c] = cv2.warpAffine(mask_np[c], rotation_matrix, (width, height), 
                                            borderMode=cv2.BORDER_REFLECT)
        
        return torch.from_numpy(rotated_ct).float(), torch.from_numpy(rotated_mask).float()

    def elastic_transform(self, ct_tensor, mask_tensor):
        """弹性变换 - 非线性扭曲图像，模拟组织形变"""
        if not self.is_train or np.random.random() > 0:  # 概率0.4
            return ct_tensor, mask_tensor
            
        ct_np = ct_tensor.numpy()
        mask_np = mask_tensor.numpy()
        
        # 弹性变换参数
        alpha = 1.0  # 变形强度
        sigma = 50.0  # 平滑参数
        
        # 对每个通道应用弹性变换
        for c in range(ct_np.shape[0]):
            # 创建随机位移场
            shape = ct_np[c].shape
            dx = np.random.rand(*shape) * 2 - 1
            dy = np.random.rand(*shape) * 2 - 1
            
            # 高斯平滑位移场
            dx = cv2.GaussianBlur(dx, (0, 0), sigma)
            dy = cv2.GaussianBlur(dy, (0, 0), sigma)
            
            # 归一化位移场
            dx = dx / np.max(np.abs(dx)) * alpha
            dy = dy / np.max(np.abs(dy)) * alpha
            
            # 创建位移网格
            x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
            map_x = np.float32(x + dx)
            map_y = np.float32(y + dy)
            
            # 应用变换
            ct_np[c] = cv2.remap(ct_np[c], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            mask_np[c] = cv2.remap(mask_np[c], map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)
        
        return torch.from_numpy(ct_np).float(), torch.from_numpy(mask_np).float()

    def random_brightness_contrast(self, ct_tensor, mask_tensor):
        """随机调整亮度和对比度 - 只对CT图像进行操作，掩膜保持不变"""
        if not self.is_train or np.random.random() > 0:  # 更新概率为0.4，与图中一致
            return ct_tensor, mask_tensor
            
        # 将张量转为numpy以便使用OpenCV处理
        ct_np = ct_tensor.numpy()
        
        # 对每个通道独立处理
        for c in range(ct_np.shape[0]):
            # 随机亮度调整 - 调整范围为±0.2
            brightness = np.random.uniform(0.8, 1.2)
            # 随机对比度调整 - 调整范围为±0.2
            contrast = np.random.uniform(0.8, 1.2)
            
            # 应用亮度和对比度调整
            ct_np[c] = np.clip(ct_np[c] * contrast + (brightness - 1.0) * 0.5, 0.0, 1.0)
        
        # 转回张量
        ct_tensor = torch.from_numpy(ct_np).float()
        
        return ct_tensor, mask_tensor

    def clahe_enhancement(self, ct_tensor, mask_tensor):
        """CLAHE对比度受限的自适应直方图均衡化，增强局部对比度"""
        if not self.is_train or np.random.random() > 0.025:  # 概率0.4
            return ct_tensor, mask_tensor
        
        ct_np = ct_tensor.numpy()
        
        # 创建CLAHE对象
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        
        # 对每个通道应用CLAHE
        for c in range(ct_np.shape[0]):
            # 将浮点图像转换为8位无符号整数
            img_8bit = np.uint8(ct_np[c] * 255)
            # 应用CLAHE
            enhanced = clahe.apply(img_8bit)
            # 转回浮点
            ct_np[c] = enhanced.astype(np.float32) / 255.0
        
        return torch.from_numpy(ct_np).float(), mask_tensor

    def color_jitter(self, ct_tensor, mask_tensor):
        """颜色抖动 - 随机调整亮度、对比度"""
        if not self.is_train or np.random.random() > 0.0:  # 概率0.4
            return ct_tensor, mask_tensor
        
        ct_np = ct_tensor.numpy()
        
        # 对每个通道应用颜色抖动
        for c in range(ct_np.shape[0]):
            # 更精确的亮度、对比度范围
            brightness = np.random.uniform(0.8, 1.2)  # 亮度变化为±0.2
            contrast = np.random.uniform(0.8, 1.2)    # 对比度变化为±0.2
            
            # 应用颜色抖动
            ct_np[c] = np.clip(contrast * ct_np[c] + brightness - 1.0, 0.0, 1.0)
        
        return torch.from_numpy(ct_np).float(), mask_tensor

    def random_flip(self, ct_tensor, mask_tensor):
        """随机水平翻转图像和掩膜"""
        if not self.is_train or np.random.random() > 0.0:  # 更新概率为0.3，与图中一致
            return ct_tensor, mask_tensor
            
        # 水平翻转
        ct_tensor = torch.flip(ct_tensor, dims=[2])  # 水平翻转
        mask_tensor = torch.flip(mask_tensor, dims=[2])
            
        return ct_tensor, mask_tensor

    def sharpen(self, ct_tensor, mask_tensor):
        """图像锐化 - 增强边缘细节"""
        if not self.is_train or np.random.random() > 0.0:  # 概率0.4
            return ct_tensor, mask_tensor
        
        ct_np = ct_tensor.numpy()
        
        # 对每个通道应用锐化
        for c in range(ct_np.shape[0]):
            # 随机锐化强度
            alpha = np.random.uniform(0.1, 0.4)
            # 随机亮度调整
            lightness = np.random.uniform(0.9, 1.3)
            
            # 创建模糊版本
            blurred = cv2.GaussianBlur(ct_np[c], (0, 0), 3)
            
            # 锐化公式: img = img + alpha * (img - blurred)
            sharpened = ct_np[c] + alpha * (ct_np[c] - blurred)
            
            # 应用亮度调整
            sharpened = sharpened * lightness
            
            # 裁剪到有效范围
            ct_np[c] = np.clip(sharpened, 0.0, 1.0)
        
        return torch.from_numpy(ct_np).float(), mask_tensor

    def grid_distortion(self, ct_tensor, mask_tensor):
        """网格扭曲变换 - 通过移动控制点网格来变形图像"""
        if not self.is_train or np.random.random() > 0.00:  # 概率0.2
            return ct_tensor, mask_tensor
        
        ct_np = ct_tensor.numpy()
        mask_np = mask_tensor.numpy()
        
        # 网格扭曲参数
        num_steps = 5  # 控制点数量
        distort_limit = 0.1  # 扭曲限制
        
        # 简化版网格扭曲实现
        for c in range(ct_np.shape[0]):
            height, width = ct_np[c].shape
            
            # 创建网格
            mapx = np.zeros((height, width), dtype=np.float32)
            mapy = np.zeros((height, width), dtype=np.float32)
            
            # 计算步长
            x_step = width // (num_steps + 1)
            y_step = height // (num_steps + 1)
            
            # 随机扭曲网格点
            y_points = np.zeros((num_steps + 2, num_steps + 2), dtype=np.float32)
            x_points = np.zeros((num_steps + 2, num_steps + 2), dtype=np.float32)
            
            # 填充网格点
            for i in range(num_steps + 2):
                for j in range(num_steps + 2):
                    y_points[i, j] = i * y_step
                    x_points[i, j] = j * x_step
            
            # 随机扰动内部点，边界点保持不变
            for i in range(1, num_steps + 1):
                for j in range(1, num_steps + 1):
                    y_points[i, j] = y_points[i, j] + np.random.uniform(-distort_limit, distort_limit) * height
                    x_points[i, j] = x_points[i, j] + np.random.uniform(-distort_limit, distort_limit) * width
            
            # 创建映射网格
            for i in range(height):
                for j in range(width):
                    # 找到最近的控制点
                    y_cell = i // y_step
                    x_cell = j // x_step
                    
                    y_cell = min(y_cell, num_steps)
                    x_cell = min(x_cell, num_steps)
                    
                    # 计算位置偏移
                    dy = (i - y_points[y_cell, x_cell]) / y_step
                    dx = (j - x_points[y_cell, x_cell]) / x_step
                    
                    # 双线性插值计算新位置
                    mapy[i, j] = y_points[y_cell, x_cell] * (1 - dy) * (1 - dx) + \
                                y_points[y_cell + 1, x_cell] * dy * (1 - dx) + \
                                y_points[y_cell, x_cell + 1] * (1 - dy) * dx + \
                                y_points[y_cell + 1, x_cell + 1] * dy * dx
                                
                    mapx[i, j] = x_points[y_cell, x_cell] * (1 - dy) * (1 - dx) + \
                                x_points[y_cell + 1, x_cell] * dy * (1 - dx) + \
                                x_points[y_cell, x_cell + 1] * (1 - dy) * dx + \
                                x_points[y_cell + 1, x_cell + 1] * dy * dx
            
            # 应用变换
            ct_np[c] = cv2.remap(ct_np[c], mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            mask_np[c] = cv2.remap(mask_np[c], mapx, mapy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)
        
        return torch.from_numpy(ct_np).float(), torch.from_numpy(mask_np).float()

    def apply_augmentations(self, ct_tensor, mask_tensor):
        """应用所有数据增强，随机组合使用"""
        if not self.is_train:
            # 验证集只应用轻微的亮度对比度增强
            if np.random.random() < 0.005:  # 极低概率1%
                ct_np = ct_tensor.numpy()
                for c in range(ct_np.shape[0]):
                    brightness = np.random.uniform(0.9, 1.1)  # 亮度变化为±0.1
                    contrast = np.random.uniform(0.9, 1.1)    # 对比度变化为±0.1
                    ct_np[c] = np.clip(contrast * ct_np[c] + brightness - 1.0, 0.0, 1.0)
                ct_tensor = torch.from_numpy(ct_np).float()
            return ct_tensor, mask_tensor
        
        # 训练集应用各种增强 - 按照图中概率设置
        ct_tensor, mask_tensor = self.random_rotate_improved(ct_tensor, mask_tensor)  # 改进的旋转
        ct_tensor, mask_tensor = self.elastic_transform(ct_tensor, mask_tensor)       # 弹性变换
        ct_tensor, mask_tensor = self.random_brightness_contrast(ct_tensor, mask_tensor)  # 亮度对比度
        ct_tensor, mask_tensor = self.clahe_enhancement(ct_tensor, mask_tensor)       # CLAHE增强
        ct_tensor, mask_tensor = self.color_jitter(ct_tensor, mask_tensor)            # 颜色抖动
        ct_tensor, mask_tensor = self.random_flip(ct_tensor, mask_tensor)             # 水平翻转
        ct_tensor, mask_tensor = self.sharpen(ct_tensor, mask_tensor)                 # 锐化
        ct_tensor, mask_tensor = self.grid_distortion(ct_tensor, mask_tensor)         # 网格扭曲
        
        return ct_tensor, mask_tensor

    def _load_radiomics(self, radiomics_path):  
        """加载组学特征"""  
        try:  
            radiomics_df = pd.read_csv(radiomics_path, nrows=2, header=None)  
            if radiomics_df.empty or len(radiomics_df) < 2:  
                return torch.zeros(self.config.RADIOMICS_DIM)  
            
            feature_values = radiomics_df.iloc[1, 1:13].values  
            
            if len(feature_values) < 12:  
                padded_features = np.zeros(12, dtype=np.float32)  
                padded_features[:len(feature_values)] = feature_values.astype(np.float32)  
                feature_values = padded_features  
            elif len(feature_values) > 12:  
                feature_values = feature_values[:12].astype(np.float32)  
            else:  
                feature_values = feature_values.astype(np.float32)  
                
            return torch.from_numpy(feature_values).float()  
        except Exception as e:  
            print(f"Error loading radiomics {radiomics_path}: {str(e)}")  
            return torch.zeros(self.config.RADIOMICS_DIM)    

    def __getitem__(self, idx):  
        case_id = self.case_ids[idx]  
        try:  
            # 加载三期图像作为三通道
            phase_images = []
            phase_masks = []
            phase_radiomics = []
            
            # 获取图像根目录
            img_dir = self.config.TRAIN_IMAGE_PATH if self.is_train else self.config.VAL_IMAGE_PATH
            
            # 对每个相位进行处理
            for phase in self.config.PHASES:
                # 新的命名方式：直接用相位名称，如"A"和"A_mask"
                ct_path = os.path.join(img_dir, case_id, f"{phase}.jpg")  
                mask_path = os.path.join(img_dir, case_id, f"{phase}_mask.jpg")  
                
                # 检查路径是否存在，如果不存在尝试其他可能的扩展名
                if not os.path.exists(ct_path):
                    # 尝试其他常见扩展名
                    for ext in ['.png', '.tif', '.bmp', '.jpeg']:
                        alt_path = os.path.join(img_dir, case_id, f"{phase}{ext}")
                        if os.path.exists(alt_path):
                            ct_path = alt_path
                            break
                
                if not os.path.exists(mask_path):
                    # 尝试其他常见扩展名
                    for ext in ['.png', '.tif', '.bmp', '.jpeg']:
                        alt_path = os.path.join(img_dir, case_id, f"{phase}_mask{ext}")
                        if os.path.exists(alt_path):
                            mask_path = alt_path
                            break
                
                if os.path.exists(ct_path) and os.path.exists(mask_path):  
                    ct = self._load_image(ct_path)  
                    mask = self._load_image(mask_path)  
                    
                    # 应用数据增强
                    ct, mask = self.apply_augmentations(ct, mask)
                else:  
                    print(f"警告: 找不到图像或掩膜 - {ct_path}, {mask_path}")
                    ct = torch.zeros((1, *self.config.IMAGE_SIZE))  
                    mask = torch.zeros((1, *self.config.IMAGE_SIZE))  
                
                phase_images.append(ct)  
                phase_masks.append(mask)  
                
                # 组学特征路径保持不变
                rad_dir = self.config.TRAIN_RADIOMICS_PATH if self.is_train else self.config.VAL_RADIOMICS_PATH
                radiomics_path = os.path.join(rad_dir, phase, f"{case_id}.csv")  
                
                if os.path.exists(radiomics_path):  
                    radiomics = self._load_radiomics(radiomics_path)  
                else:  
                    radiomics = torch.zeros(self.config.RADIOMICS_DIM)  
                
                phase_radiomics.append(radiomics)  
            
            # 构建三通道图像和掩码 - 每期使用第一个通道
            three_channel_image = torch.cat([img[:1] for img in phase_images], dim=0)  # [3, H, W]
            three_channel_mask = torch.cat([mask[:1] for mask in phase_masks], dim=0)  # [3, H, W]
            
            # 组学特征连接为一个向量
            combined_radiomics = torch.cat(phase_radiomics, dim=0)  # [60]

            return {  
                'case_id': case_id,  
                'image': three_channel_image,  
                'mask': three_channel_mask,  
                'radiomics': combined_radiomics,  
                'survival_time': torch.tensor(self.label_processor.clean_values[46][idx], dtype=torch.float32),  
                'event': torch.tensor(self.label_processor.clean_values[45][idx], dtype=torch.float32)  
            }  
        except Exception as e:  
            print(f"Error processing case {case_id}: {str(e)}")  
            return {  
                'case_id': case_id,  
                'image': torch.zeros((3, *self.config.IMAGE_SIZE)),  
                'mask': torch.zeros((3, *self.config.IMAGE_SIZE)),  
                'radiomics': torch.zeros(self.config.RADIOMICS_DIM * 3),  
                'survival_time': torch.tensor(0.0),  
                'event': torch.tensor(0.0)  
            }  

    def __len__(self):  
        return len(self.case_ids)  

def get_dataloader(config, total_table_path, is_train=True):  
    """创建数据加载器"""  
    dataset = MedicalDataset(config, total_table_path, is_train)  
    return torch.utils.data.DataLoader(  
        dataset,  
        batch_size=config.BATCH_SIZE,  
        shuffle=is_train,  
        num_workers=config.NUM_WORKERS,  
        drop_last=False, 
        pin_memory=True  
    )  

def collate_fn(batch):  
    """处理batch中的None值"""  
    batch = [item for item in batch if item is not None]  
    if not batch:  
        return None  
    return {  
        key: torch.stack([item[key] for item in batch]) if key != 'case_id' else [item[key] for item in batch]
        for key in batch[0].keys()  
    }