import random  
import numpy as np 
import os  
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'  
from config import Config  
from dataset import get_dataloader  
from model import SimplifiedFusionModel  # 修改为新的模型名称
from loss import SimplifiedSurvivalLoss  # 修改为新的损失函数名称
import torch  

def set_seed(seed):  
    """设置所有随机数生成器的种子"""  
    random.seed(seed)  
    np.random.seed(seed)  
    torch.manual_seed(seed)  
    torch.cuda.manual_seed_all(seed)  
    # 设置CUDA的确定性模式（可能会影响性能，但提高可重现性）  
    torch.backends.cudnn.deterministic = True  
    torch.backends.cudnn.benchmark = False  
    # 对于多进程环境  
    os.environ['PYTHONHASHSEED'] = str(seed)  
    print(f"已设置全局随机种子为: {seed}")  

def main():  
    # 初始化配置  
    config = Config() 
    set_seed(config.SEED)  
    print(f"设置固定随机种子：{config.SEED}")
    config.create_directories()  # 创建必要目录  

    # 创建数据加载器  
    train_loader = get_dataloader(  
        config,  
        total_table_path=config.TRAIN_TOTAL_PATH,  # 使用训练集总表  
        is_train=True  
    )  
 
    val_loader = get_dataloader(  
        config,  
        total_table_path=config.VAL_TOTAL_PATH,    # 使用验证集总表  
        is_train=False  
    )  

    # 初始化模型  
    model = SimplifiedFusionModel(config)  # 使用新的模型名称

    # 将模型移动到指定设备  
    model = model.to(config.DEVICE)  

    # 初始化损失函数  
    criterion = SimplifiedSurvivalLoss(config, model)  # 使用新的损失函数名称

    # 开始训练
    # 如果您有Trainer类
    if 'Trainer' in globals():
        from train import Trainer
        # 创建训练器  
        trainer = Trainer(  
            model=model,  
            train_loader=train_loader,  
            val_loader=val_loader,  
            criterion=criterion,  
            config=config  
        )  
        # 开始训练  
        trainer.train()
    else:
        # 如果没有Trainer类，使用我们提供的train_model函数
        from train import train_model
        train_model(config)

if __name__ == '__main__':  
    main()