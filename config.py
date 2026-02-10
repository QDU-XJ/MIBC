
import os  
import torch  

class Config:  
    # 基础路径
    ROOT_PATH = r'C:\Users\Administrator\Desktop\szrh'  
     
    # 数据路径
    TRAIN_TOTAL_PATH = os.path.join(ROOT_PATH, 'BY.xlsx')  
    VAL_TOTAL_PATH = os.path.join(ROOT_PATH, 'WY.xlsx')  
    TRAIN_IMAGE_PATH = os.path.join(ROOT_PATH, 'XL')  
    TRAIN_RADIOMICS_PATH = os.path.join(ROOT_PATH, 'ZXL1')  
    VAL_IMAGE_PATH = os.path.join(ROOT_PATH, 'YZ')  
    VAL_RADIOMICS_PATH = os.path.join(ROOT_PATH, 'ZYZ1')  
     
    # 训练参数
    SEED = 121211 
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  
    BATCH_SIZE = 64
    NUM_WORKERS = 2  
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 5e-7  
    EPOCHS = 57  
    EARLY_STOPPING_PATIENCE = 200  
    GRADIENT_CLIP_VALUE = 1 
    
    # 损失函数参数
    TIME_POINTS = [12, 24, 36] 
    FOCAL_ALPHA = [0.24, 0.76]  
    FOCAL_GAMMA = 3.0   
    COX_LOSS_WEIGHT = 1      
    TIME_LOSS_WEIGHT = 1       
    MILESTONE_LOSS_WEIGHT = 1
    LR_SCHEDULER = {  
        'factor': 0.8,  
        'patience': 15,  
        'min_lr': 1e-10,  
        'verbose': True  
    }  

    # 模型参数
    IMAGE_SIZE = (310, 310)     
    FEATURE_DIM = 16  # 图像和组学特征维度
    RADIOMICS_DIM = 12  # 每期组学特征维度
    FUSION_DIM = 32  # 融合特征维度
    
    # 模型结构参数
    MODEL_CONFIG = {  
        'backbone': 'resnet18',  
        'pretrained': True,  
        'input_channels': 3,  # 三期图像作为三通道输入
        'dropout_rate': 0.4,
        'use_simple_fusion': True  # 使用简化融合方式
    }  
    
    # 融合配置
    # FUSION_CONFIG = {  
    #     'projection_dim': 128,
    #     'temperature': 0.1,
    #     'dropout': 0.3,
    #     'use_cross_attention': True  # 是否使用交叉注意力
    # }  
    
    # 其他设置
    PHASES = ['A', 'D', 'V']  
    NUM_PHASES = 3  
    LOGS_DIR = os.path.join(ROOT_PATH, 'logs')  
    PLOTS_DIR = os.path.join(ROOT_PATH, 'training_plots')  
    MODELS_DIR = os.path.join(ROOT_PATH, 'saved_models')  
    BEST_MODEL_PATH = os.path.join(ROOT_PATH, 'best_model.pth')  
    METRICS = {  
        'primary': 'c_index',  
        'monitor': 'max'  
    }  

    @staticmethod  
    def create_directories():  
        """创建必要的目录"""  
        dirs = [Config.LOGS_DIR, Config.PLOTS_DIR, Config.MODELS_DIR]  
        for dir_path in dirs:  
            os.makedirs(dir_path, exist_ok=True)  
            print(f"目录已创建或已存在: {dir_path}")  

    @staticmethod  
    def check_paths():  
        """检查所有必要路径"""  
        paths = [
            Config.TRAIN_TOTAL_PATH,
            Config.VAL_TOTAL_PATH,
            Config.TRAIN_IMAGE_PATH,
            Config.TRAIN_RADIOMICS_PATH,
            Config.VAL_IMAGE_PATH,
            Config.VAL_RADIOMICS_PATH
        ]
        
        for path in paths:
            if not os.path.exists(path):
                print(f"警告: 路径不存在 {path}")
            else:
                print(f"路径存在: {path}")