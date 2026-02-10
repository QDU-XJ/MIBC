
import os  
import time  
import logging  
import traceback  
import torch  
import numpy as np  
from tqdm import tqdm  
from lifelines.utils import concordance_index  
import matplotlib.pyplot as plt  

# 导入scikit-survival包用于时间依赖AUC计算  
try:  
    from sksurv.metrics import cumulative_dynamic_auc  
    HAS_SKSURV = True  
except ImportError:  
    HAS_SKSURV = False  
    print("警告: scikit-survival未安装，将无法计算时间依赖AUC。请使用命令安装: pip install scikit-survival")  

class Trainer:  
    def __init__(self, model, train_loader, val_loader, criterion, config):  
        self.config = config  
        self.device = config.DEVICE  
        self.model = model.to(self.device)  
        self.criterion = criterion.to(self.device)  
        self.train_loader = train_loader  
        self.val_loader = val_loader  
        self.optimizer = torch.optim.Adam(  
            self.model.parameters(),  
            lr=config.LEARNING_RATE,  
            weight_decay=config.WEIGHT_DECAY  
        )  
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(  
            self.optimizer,  
            mode='max',  
            factor=config.LR_SCHEDULER['factor'],  
            patience=config.LR_SCHEDULER['patience'],  
            min_lr=config.LR_SCHEDULER['min_lr'],  
            verbose=config.LR_SCHEDULER['verbose']  
        )  
        self.setup_logger()  
        self.plots_dir = os.path.join(config.ROOT_PATH, 'training_plots')  
        os.makedirs(self.plots_dir, exist_ok=True)  
        
        # 记录  
        self.train_losses = []  
        self.val_losses = []  
        self.train_cindexs = []  
        self.val_cindexs = []  
        
        # 时间依赖AUC记录  
        self.train_td_aucs = []  
        self.val_td_aucs = []  
        
        # 评估时间点 (预设或从配置中获取)  
        self.eval_timepoints = getattr(config, 'TIME_POINTS', [12, 24, 36])  # 默认为1年、2年、3年  
        self.logger.info(f"时间依赖AUC评估时间点: {self.eval_timepoints}月")  
        
        self.learning_rates = []  
        
        # 模型初始化标志  
        self.model_initialized = False  
        
        # 梯度检查配置  
        self.grad_check_interval = getattr(config, 'GRAD_CHECK_INTERVAL', 10)  # 每10个批次检查一次梯度  
        
        # 特征分析配置  
        self.feature_analysis_interval = getattr(config, 'FEATURE_ANALYSIS_INTERVAL', 20)  # 每20个批次分析一次特征  
        
        # 特征分析结果保存目录  
        self.feature_analysis_dir = os.path.join(config.ROOT_PATH, 'feature_analysis')  
        os.makedirs(self.feature_analysis_dir, exist_ok=True)  
    
    # 修改后的特征分析函数 - 适配SimplifiedFusionModel
    def analyze_features(self, outputs, phase="训练", batch_idx=None, sample_idx=0):
        """分析模型特征的量级和分布情况"""
        try:
            if 'fused_features' not in outputs:
                return
                
            batch_info = f"批次 {batch_idx}" if batch_idx is not None else ""
            self.logger.info(f"\n===== {phase}阶段{batch_info} 特征分析 =====")
            
            # 分析融合特征
            fused_features = outputs['fused_features']
            
            # 输出特征量级统计信息
            self.logger.info(f"融合特征: 均值={fused_features.mean().item():.4f}, 标准差={fused_features.std().item():.4f}, "
                              f"最大值={fused_features.max().item():.4f}, 最小值={fused_features.min().item():.4f}")
            
            # 保存样本特征用于后续分析
            if batch_idx is not None and batch_idx % 100 == 0:  # 每100个批次保存一次样本特征
                if sample_idx < fused_features.size(0):
                    sample_features = fused_features[sample_idx].cpu().numpy()
                    
                    # 使用numpy保存特征
                    feature_file = os.path.join(
                        self.feature_analysis_dir,   
                        f"{phase}_batch{batch_idx}_sample{sample_idx}.npz"
                    )
                    np.savez(
                        feature_file,
                        fused_features=sample_features
                    )
                    self.logger.info(f"样本特征已保存到 {feature_file}")
        except Exception as e:
            self.logger.error(f"特征分析错误: {str(e)}")
    
    # 修改后的梯度检查函数
    def check_gradients(self, batch_idx):  
        """检查模型各层梯度的大小和流动情况"""  
        if batch_idx % self.grad_check_interval != 0:  
            return  
            
        self.logger.info(f"Batch {batch_idx}: 检查梯度流...")  
        
        # 检查各层梯度  
        for name, param in self.model.named_parameters():  
            if param.requires_grad and param.grad is not None:  
                grad_norm = param.grad.norm().item()  
                grad_mean = param.grad.abs().mean().item()  
                grad_max = param.grad.abs().max().item()  
                
                # 输出有问题的梯度或特别关注的层  
                if grad_norm > 10 or grad_norm < 1e-6 or torch.isnan(param.grad).any():  
                    self.logger.warning(f"梯度问题: {name} - norm={grad_norm:.6f}, mean={grad_mean:.6f}, max={grad_max:.6f}")  
                
                # 重点关注特定层的梯度
                if 'cross_attention' in name or 'radiomics_processor' in name:  
                    self.logger.info(f"关键层梯度: {name} - norm={grad_norm:.6f}, mean={grad_mean:.6f}, max={grad_max:.6f}")  
    
    # 修改后的模型初始化函数 - 适配SimplifiedFusionModel
    def initialize_model(self):
        """初始化模型"""
        if self.model_initialized:
            self.logger.info("模型已初始化，跳过")
            return
            
        self.logger.info("初始化模型...")
        
        # 直接确保模型在正确的设备上
        self.model = self.model.to(self.device)
        
        # 标记模型已初始化
        self.model_initialized = True
        self.logger.info("模型初始化完成")

    # 修改后的训练步骤 - 适配SimplifiedFusionModel和SimplifiedSurvivalLoss
    def train_step(self, batch_data, survival_data, batch_idx, accumulation_steps=1):  
        self.model.train()  
        outputs = self.model(batch_data)  
        combined_data = {**batch_data, **survival_data}  
        loss, loss_dict = self.criterion(outputs, combined_data)  
        
        # 特征分析 - 每隔一定批次执行一次
        if batch_idx % self.feature_analysis_interval == 0:
            self.analyze_features(outputs, phase="训练", batch_idx=batch_idx)
        
        # 将损失除以累积步数  
        loss = loss / accumulation_steps  
        loss.backward()  
        
        # 添加梯度裁剪来解决梯度爆炸问题  
        if self.config.GRADIENT_CLIP_VALUE > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.GRADIENT_CLIP_VALUE)
        
        avg_risk = outputs['risk'].mean().item()  
        self.logger.info(f"Debug (Training): 当前平均风险值为 {avg_risk:.4f}")  
        # 累积指定步数后才更新  
        if (batch_idx + 1) % accumulation_steps == 0 or batch_idx == len(self.train_loader) - 1:  
            self.optimizer.step()  
            self.optimizer.zero_grad()  
    
        return loss_dict   

    def setup_logger(self):  
        self.logger = logging.getLogger('training')  
        self.logger.setLevel(logging.INFO)  
        if self.logger.handlers:  
            self.logger.handlers.clear()  
        log_dir = os.path.join(self.config.ROOT_PATH, 'logs')  
        os.makedirs(log_dir, exist_ok=True)  
        log_file = os.path.join(log_dir, f'training_{time.strftime("%Y%m%d_%H%M%S")}.log')  
        file_handler = logging.FileHandler(log_file)  
        file_handler.setLevel(logging.INFO)  
        console_handler = logging.StreamHandler()  
        console_handler.setLevel(logging.INFO)  
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')  
        file_handler.setFormatter(formatter)  
        console_handler.setFormatter(formatter)  
        self.logger.addHandler(file_handler)  
        self.logger.addHandler(console_handler)  

    def update_training_plots(self, epoch):  
        # 清除任何现有图表  
        plt.close('all')  
        
        # 创建新图表  
        fig = plt.figure(figsize=(20, 5))  
        epochs = range(1, epoch + 2)  

        # 第一个子图 - 损失  
        ax1 = fig.add_subplot(131)  
        ax1.plot(epochs, self.train_losses, 'b-', label='Train')  
        ax1.plot(epochs, self.val_losses, 'r-', label='Validation')  
        ax1.set_title('Loss')  
        ax1.set_xlabel('Epoch')  
        ax1.set_ylabel('Loss')  
        ax1.legend()  
        ax1.grid(True)  

        # 第二个子图 - C-index  
        ax2 = fig.add_subplot(132)  
        ax2.plot(epochs, self.train_cindexs, 'b-', label='Train')  
        ax2.plot(epochs, self.val_cindexs, 'r-', label='Validation')  
        ax2.set_title('C-index')  
        ax2.set_xlabel('Epoch')  
        ax2.set_ylabel('C-index')  
        ax2.legend()  
        ax2.grid(True)  
        
        # 第三个子图 - AUC  
        ax3 = fig.add_subplot(133)  
        ax3.plot(epochs, self.train_td_aucs, 'b-', label='Train')  
        ax3.plot(epochs, self.val_td_aucs, 'r-', label='Validation')  
        ax3.set_title('Time-Dependent AUC')  
        ax3.set_xlabel('Epoch')  
        ax3.set_ylabel('AUC')  
        ax3.legend()  
        ax3.grid(True)  
        
        # 调整布局  
        fig.tight_layout()  
        
        # 先保存图表（在显示和关闭之前）  
        plot_path = os.path.join(self.plots_dir, 'current_training_plot.png')  
        fig.savefig(plot_path, dpi=100, bbox_inches='tight')  
        self.logger.info(f"图表已保存到: {plot_path}")  

        # 显示图表（非阻塞方式）  
        plt.show(block=False)  
        plt.pause(0.5)  # 显示一会儿  
        
        # 最后关闭图表（保存后）  
        plt.close(fig)        
             
    def evaluate_predictions(self, risk_values, survival_times, events, batch_data=None):  
        try:  
            risk_values = risk_values.view(-1).cpu().numpy()  
            survival_times = survival_times.view(-1).cpu().numpy()  
            events = events.view(-1).cpu().numpy()  
            
            # 计算C-index  
            c_index = concordance_index(survival_times, -risk_values, events)  
            metrics = {'c_index': c_index}  
            
            # 计算时间依赖AUC  
            if HAS_SKSURV:  
                try:  
                    # 转换为scikit-survival需要的格式  
                    y_structured = np.zeros(len(survival_times), dtype=[('event', bool), ('time', float)])  
                    y_structured['event'] = events.astype(bool)  
                    y_structured['time'] = survival_times  
                    
                    # 使用预设的时间点（如1年、2年、3年）  
                    eval_times = np.array(self.eval_timepoints)  
                    
                    # 确保评估时间点不大于最大观察时间  
                    max_time = np.max(survival_times)  
                    eval_times = eval_times[eval_times <= max_time]  
                    
                    # 如果没有有效的评估时间点，则生成基于数据的时间点  
                    if len(eval_times) == 0:  
                        self.logger.warning("预设时间点超出最大观察时间，将使用数据分位数")  
                        # 使用事件时间的分位数  
                        event_times = survival_times[events > 0]  
                        if len(event_times) >= 3:  
                            eval_times = np.percentile(event_times, [25, 50, 75])  
                        else:  
                            # 如果事件样本太少，使用均匀分布的时间点  
                            eval_times = np.linspace(max_time * 0.25, max_time * 0.75, 3)  
                    
                    # 确保时间点是升序排列的正值  
                    eval_times = np.sort(eval_times)  
                    eval_times = eval_times[eval_times > 0]  
                    
                    if len(eval_times) > 0:  
                        # 计算时间依赖AUC  
                        time_auc, mean_auc = cumulative_dynamic_auc(  
                            y_structured, y_structured, risk_values, eval_times  
                        )  
                        
                        # 存储结果  
                        metrics['time_auc'] = time_auc.tolist()  
                        metrics['eval_times'] = eval_times.tolist()  
                        metrics['mean_auc'] = float(mean_auc)  
                        
                        # 记录每个时间点的AUC  
                        time_auc_info = ", ".join([f"{t:.1f}月:{a:.4f}" for t, a in zip(eval_times, time_auc)])  
                        self.logger.info(f"时间依赖AUC: {time_auc_info}, 平均值: {mean_auc:.4f}")  
                    else:  
                        raise ValueError("没有有效的评估时间点")  
                except Exception as e:  
                    self.logger.warning(f"时间依赖AUC计算失败: {str(e)}")  
                    metrics['mean_auc'] = 0.0  
            else:  
                self.logger.warning("scikit-survival未安装，无法计算时间依赖AUC")  
                metrics['mean_auc'] = 0.0  
                
        except Exception as e:  
            self.logger.error(f"评估指标计算出错: {str(e)}")  
            self.logger.error(traceback.format_exc())  
            metrics = {'c_index': 0.0, 'mean_auc': 0.0}  
        
        return metrics  

    def train_epoch(self):  
        self.model.train()  
        total_loss = 0  
        all_risks = []  
        all_times = []  
        all_events = []  
        batch_count = 0  
        
        # 添加总体指标累加器  
        total_c_index = 0  
        total_td_auc = 0  
        
        # 确保在训练周期开始时清空梯度（梯度累积将在train_step中管理）  
        self.optimizer.zero_grad()  
        
        # 使用enumerate获取批次索引  
        for batch_idx, batch in enumerate(tqdm(self.train_loader, desc='Training')):  
            try:  
                batch_count += 1  
                batch_data = {  
                    'image': batch['image'].to(self.device),  
                    'mask': batch['mask'].to(self.device),  
                    'radiomics': batch['radiomics'].to(self.device)  
                }  
                survival_data = {  
                    'survival_time': batch['survival_time'].to(self.device),  
                    'event': batch['event'].to(self.device)  
                }  
                
                # 传递batch_idx给train_step并添加错误处理  
                try:  
                    loss_dict = self.train_step(batch_data, survival_data, batch_idx)  
                    if loss_dict is None:  
                        self.logger.warning(f"批次 {batch_idx} 的loss_dict为None，使用默认值")  
                        loss_dict = {'total_loss': 1.0}  # 使用默认损失字典  
                except Exception as e:  
                    self.logger.error(f"批次 {batch_idx} 的train_step出错: {str(e)}")  
                    import traceback  
                    self.logger.error(traceback.format_exc())  
                    # 创建一个默认的损失字典  
                    loss_dict = {'total_loss': 1.0}  
                
                # 在loss.backward()之后、optimizer.step()之前进行梯度检查  
                self.check_gradients(batch_idx)  
                
                # 确保batch_loss是有效值  
                batch_loss = loss_dict.get('total_loss', 1.0)  
                
                # 累加total_loss  
                total_loss += batch_loss  
                
                # 获取当前批次的预测结果  
                try:  
                    outputs = self.model(batch_data)  
                    batch_risks = outputs['risk'].detach()  
                    batch_times = survival_data['survival_time'].detach()  
                    batch_events = survival_data['event'].detach()  
                    
                    # 计算当前批次的指标  
                    batch_metrics = self.evaluate_predictions(  
                        batch_risks, batch_times, batch_events  
                    )  
                    
                    # 累加指标值用于计算平均值  
                    total_c_index += batch_metrics['c_index']  
                    total_td_auc += batch_metrics.get('mean_auc', 0)  
                    
                    # 输出当前批次的指标  
                    self.logger.info(  
                        f"Batch {batch_count}: Loss={batch_loss:.4f}, "  
                        f"C-index={batch_metrics['c_index']:.4f}, "  
                        f"时间依赖AUC={batch_metrics.get('mean_auc', 0):.4f}"  
                    )  
                    
                    # 继续收集所有数据用于epoch级别评估  
                    all_risks.append(batch_risks)  
                    all_times.append(batch_times)  
                    all_events.append(batch_events)  
                except Exception as e:  
                    self.logger.error(f"批次 {batch_idx} 评估指标计算出错: {str(e)}")  
                    # 继续处理下一批次  
                    continue  
                
            except RuntimeError as e:  
                if "out of memory" in str(e):  
                    torch.cuda.empty_cache()  
                    self.logger.warning("GPU内存不足，跳过当前batch")  
                    continue  
                else:  
                    self.logger.error(f"训练过程中出现RuntimeError: {str(e)}")  
                    import traceback  
                    self.logger.error(traceback.format_exc())  
                    # 如果是严重错误，可能需要停止训练  
                    # raise e  # 取消此注释以传播错误  
                    continue  # 或者继续处理下一批次  
                        
        # 确保最后一个梯度累积周期能够更新（如果train_step中没有处理）  
        if hasattr(self, 'last_batch_update') and not self.last_batch_update:  
            self.optimizer.step()  
            self.optimizer.zero_grad()  
                
        # 检查是否有收集到的样本  
        if batch_count == 0:  
            self.logger.warning("训练周期中没有成功处理任何批次！")  
            return 1.0, {'c_index': 0.0, 'mean_auc': 0.0}  
                
        # 计算平均值  
        avg_loss = total_loss / batch_count  # 使用成功的批次数而非加载器长度  
        avg_batch_c_index = total_c_index / batch_count  
        avg_batch_td_auc = total_td_auc / batch_count    
               
        # 输出批次平均指标  
        self.logger.info(  
            f"训练批次平均指标 - Loss: {avg_loss:.4f}, "  
            f"C-index: {avg_batch_c_index:.4f}, "  
            f"时间依赖AUC: {avg_batch_td_auc:.4f}"  
        )  
        
        # 检查是否有足够的数据进行整体评估  
        if not all_risks:  
            self.logger.warning("没有收集到足够的预测值进行整体评估")  
            metrics = {'c_index': avg_batch_c_index, 'mean_auc': avg_batch_td_auc}  
        else:  
            try:  
                # 计算整个epoch的总体指标  
                risks_cat = torch.cat(all_risks)  
                times_cat = torch.cat(all_times)  
                events_cat = torch.cat(all_events)  

                metrics = self.evaluate_predictions(risks_cat, times_cat, events_cat)  
                   
                # 输出总体指标  
                log_message = f"训练总体指标 - C-index: {metrics['c_index']:.4f}, 时间依赖AUC: {metrics['mean_auc']:.4f}"  
                self.logger.info(log_message)  
                
                # 如果有时间依赖AUC的详细信息，也输出  
                if 'eval_times' in metrics and 'time_auc' in metrics:  
                    times = metrics['eval_times']  
                    aucs = metrics['time_auc']  
                    time_info = ", ".join([f"{t:.1f}月: {a:.4f}" for t, a in zip(times, aucs)])  
                    self.logger.info(f"不同时间点的AUC: {time_info}")  
            except Exception as e:  
                self.logger.error(f"计算整体评估指标时出错: {str(e)}")  
                metrics = {'c_index': avg_batch_c_index, 'mean_auc': avg_batch_td_auc}  
               
        return avg_loss, metrics   
     
    def validate(self):  
        self.model.eval()  
        total_loss = 0  
        all_risks = []  
        all_times = []  
        all_events = []  
        batch_count = 0  
           
        # 添加总体指标累加器  
        total_c_index = 0  
        total_td_auc = 0  
           
        with torch.no_grad():  
            for batch_idx, batch in enumerate(tqdm(self.val_loader, desc='Validating')):  
                try:  
                    batch_count += 1  
                    batch_data = {  
                        'image': batch['image'].to(self.device),  
                        'mask': batch['mask'].to(self.device),  
                        'radiomics': batch['radiomics'].to(self.device)  
                    }  
                    survival_data = {  
                        'survival_time': batch['survival_time'].to(self.device),  
                        'event': batch['event'].to(self.device)  
                    }  
                    
                    outputs = self.model(batch_data)  
                    
                    # 特征分析 - 只对第一个验证批次执行
                    if batch_idx == 0:
                        self.analyze_features(outputs, phase="验证", batch_idx=batch_idx)
                    
                    # 适配SimplifiedSurvivalLoss：合并survival_data到batch_data  
                    combined_data = {**batch_data, **survival_data}  
                    loss, loss_dict = self.criterion(outputs, combined_data)  
                    batch_loss = loss_dict['total_loss']  

                    # 使用总损失  
                    total_loss += batch_loss  
                    
                    # 计算当前批次的指标  
                    batch_metrics = self.evaluate_predictions(  
                        outputs['risk'].detach(),   
                        survival_data['survival_time'].detach(),  
                        survival_data['event'].detach()  
                    )  
                    
                    # 累加指标值用于计算平均值  
                    total_c_index += batch_metrics['c_index']  
                    total_td_auc += batch_metrics.get('mean_auc', 0)  
                    
                    # 输出当前批次的指标  
                    self.logger.info(  
                        f"验证批次 {batch_count}: Loss={batch_loss:.4f}, "  
                        f"C-index={batch_metrics['c_index']:.4f}, "  
                        f"时间依赖AUC={batch_metrics.get('mean_auc', 0):.4f}"  
                    )  
                    
                    all_risks.append(outputs['risk'].detach())  
                    all_times.append(survival_data['survival_time'].detach())  
                    all_events.append(survival_data['event'].detach())  

                except RuntimeError as e:  
                    if "out of memory" in str(e):  
                        torch.cuda.empty_cache()  
                        self.logger.warning("GPU内存不足，跳过当前batch")  
                        continue  
                    else:  
                        raise e  

        # 计算平均值  
        avg_loss = total_loss / batch_count  
        avg_batch_c_index = total_c_index / batch_count  
        avg_batch_td_auc = total_td_auc / batch_count  
           
        # 输出批次平均指标  
        self.logger.info(  
            f"验证批次平均指标 - Loss: {avg_loss:.4f}, "  
            f"C-index: {avg_batch_c_index:.4f}, "  
            f"时间依赖AUC: {avg_batch_td_auc:.4f}"  
        )  
           
        # 计算整个验证集的总体指标  
        risks_cat = torch.cat(all_risks)  
        times_cat = torch.cat(all_times)  
        events_cat = torch.cat(all_events)  
                    
        metrics = self.evaluate_predictions(risks_cat, times_cat, events_cat)  
           
        # 输出总体指标  
        log_message = f"验证总体指标 - Loss: {avg_loss:.4f}, C-index: {metrics['c_index']:.4f}, 时间依赖AUC: {metrics['mean_auc']:.4f}"  
        self.logger.info(log_message)  
            
        # 如果有时间依赖AUC的详细信息，也输出  
        if 'eval_times' in metrics and 'time_auc' in metrics:  
            times = metrics['eval_times']  
            aucs = metrics['time_auc']  
            time_info = ", ".join([f"{t:.1f}月: {a:.4f}" for t, a in zip(times, aucs)])  
            self.logger.info(f"不同时间点的AUC: {time_info}")  

        return avg_loss, metrics          

    def train(self):  
        # 在训练前初始化模型
        self.logger.info("初始化模型...")  
        self.initialize_model()  
           
        # 修改初始化逻辑，使用组合指标作为保存标准  
        best_combined_score = 0  # 初始化最佳组合得分  
        best_val_metrics = {'c_index': 0, 'mean_auc': 0}  
        best_epoch = 0  
        patience_counter = 0  
        last_model_state = None  # 用于存储最后一次训练的模型状态  
        self.logger.info("开始训练...")  
        self.logger.info(f"配置信息: {vars(self.config)}")  
        
        try:  
            for epoch in range(self.config.EPOCHS):  
                epoch_start_time = time.time()  
                train_loss, train_metrics = self.train_epoch()  
                val_loss, val_metrics = self.validate()  
                current_lr = self.optimizer.param_groups[0]['lr']  
                self.learning_rates.append(current_lr)  
                    
                # 使用学习率调度器 - 还是使用c_index作为调度依据  
                self.scheduler.step(val_metrics['c_index'])  
                    
                # 记录指标  
                self.train_losses.append(train_loss)  
                self.val_losses.append(val_loss)  
                self.train_cindexs.append(train_metrics['c_index'])  
                self.val_cindexs.append(val_metrics['c_index'])  
                self.train_td_aucs.append(train_metrics['mean_auc'])  
                self.val_td_aucs.append(val_metrics['mean_auc'])  
                
                # 保存最新的模型状态  
                last_model_state = {  
                    'epoch': epoch,  
                    'model_state_dict': self.model.state_dict(),  
                    'optimizer_state_dict': self.optimizer.state_dict(),  
                    'scheduler_state_dict': self.scheduler.state_dict(),  
                    'val_metrics': val_metrics,  
                    'train_losses': self.train_losses,  
                    'val_losses': self.val_losses,  
                    'train_cindexs': self.train_cindexs,  
                    'val_cindexs': self.val_cindexs,  
                    'train_td_aucs': self.train_td_aucs,  
                    'val_td_aucs': self.val_td_aucs,  
                    'learning_rates': self.learning_rates  
                }  
                    
                # 更新训练图表  
                self.update_training_plots(epoch)  
                    
                # 输出当前训练状态  
                self.logger.info(  
                    f'\nEpoch {epoch+1}/{self.config.EPOCHS} - '  
                    f'Time: {time.time() - epoch_start_time:.2f}s\n'  
                    f'Training: Loss: {train_loss:.4f}, '  
                    f'C-index: {train_metrics["c_index"]:.4f}, '  
                    f'时间依赖AUC: {train_metrics["mean_auc"]:.4f}\n'  
                    f'Validation: Loss: {val_loss:.4f}, '  
                    f'C-index: {val_metrics["c_index"]:.4f}, '  
                    f'时间依赖AUC: {val_metrics["mean_auc"]:.4f}\n'  
                    f'Learning Rate: {current_lr}'  
                )  
                    
                # 计算组合得分：0.5*C-index + 0.5*AUC  
                current_combined_score = 0.5 * val_metrics['c_index'] + 0.5 * val_metrics['mean_auc']  
                    
                # 保存最佳模型(使用组合指标)  
                if current_combined_score > best_combined_score:  
                    best_combined_score = current_combined_score  
                    best_val_metrics = val_metrics  
                    best_epoch = epoch  
                    patience_counter = 0  
                        
                    # 创建检查点  
                    checkpoint = {  
                        'epoch': epoch,  
                        'model_state_dict': self.model.state_dict(),  
                        'optimizer_state_dict': self.optimizer.state_dict(),  
                        'scheduler_state_dict': self.scheduler.state_dict(),  
                        'best_val_metrics': best_val_metrics,  
                        'best_combined_score': best_combined_score,  
                        'train_losses': self.train_losses,  
                        'val_losses': self.val_losses,  
                        'train_cindexs': self.train_cindexs,  
                        'val_cindexs': self.val_cindexs,  
                        'train_td_aucs': self.train_td_aucs,  
                        'val_td_aucs': self.val_td_aucs,  
                        'learning_rates': self.learning_rates  
                    }  
                        
                    # 修改保存路径到saved_models文件夹  
                    save_path = os.path.join(  
                        self.config.MODELS_DIR,  # 使用MODELS_DIR而不是ROOT_PATH  
                        f'best_model_combined_{best_combined_score:.3f}_cindex_{val_metrics["c_index"]:.3f}_auc_{val_metrics["mean_auc"]:.3f}.pth'  
                    )  
                        
                    # 同时保存一个固定名称的版本，方便加载  
                    fixed_path = os.path.join(  
                        self.config.MODELS_DIR,  # 使用MODELS_DIR而不是ROOT_PATH  
                        'best_model.pth'  
                    )  
                        
                    torch.save(checkpoint, save_path)  
                    torch.save(checkpoint, fixed_path)  
                        
                    self.logger.info(  
                        f'保存新的最佳模型 (组合得分: {best_combined_score:.4f}, '  
                        f'C-index: {val_metrics["c_index"]:.4f}, '  
                        f'时间依赖AUC: {val_metrics["mean_auc"]:.4f})'  
                    )  
                else:  
                    patience_counter += 1  
                        
                if patience_counter >= self.config.EARLY_STOPPING_PATIENCE:  
                    self.logger.info(f'Early stopping triggered after epoch {epoch+1}')  
                    break  
                        
                self.logger.info('-' * 80)  
        
        except KeyboardInterrupt:  
            self.logger.info("\n训练被用户手动停止")  
                    
        except Exception as e:  
            self.logger.error(f"训练过程出错: {str(e)}")  
            self.logger.error(traceback.format_exc())  
            raise  
            
        finally:  
            # 现有总结代码...  
            self.logger.info('\n' + '=' * 50)  
            self.logger.info('训练完成总结:')  
            
            # 保存最后一次训练的模型  
            if last_model_state is not None:  
                last_epoch = last_model_state['epoch']  
                last_val_metrics = last_model_state['val_metrics']  
                
                # 创建保存路径  
                last_model_path = os.path.join(  
                    self.config.MODELS_DIR,  
                    f'last_model_epoch_{last_epoch+1}_cindex_{last_val_metrics["c_index"]:.3f}_auc_{last_val_metrics.get("mean_auc", 0):.3f}.pth'  
                )  
                
                # 同时保存一个固定名称的版本  
                fixed_last_path = os.path.join(  
                    self.config.MODELS_DIR,  
                    'last_model.pth'  
                )  
                
                # 保存模型  
                torch.save(last_model_state, last_model_path)  
                torch.save(last_model_state, fixed_last_path)  
                
                self.logger.info(f'已保存最后一次训练的模型 (Epoch {last_epoch+1}):')  
                self.logger.info(f'  保存路径: {last_model_path}')  
                self.logger.info(f'  C-index: {last_val_metrics["c_index"]:.4f}')  
                self.logger.info(f'  时间依赖AUC: {last_val_metrics.get("mean_auc", 0):.4f}')  
            else:  
                self.logger.warning("无法保存最后一次训练的模型，未找到有效的模型状态")  
                
            # 原有的最佳模型总结代码  
            self.logger.info(f'最佳验证指标 (Epoch {best_epoch+1}):')  
            self.logger.info(f'  组合得分: {best_combined_score:.4f}')  
            self.logger.info(f'  C-index: {best_val_metrics["c_index"]:.4f}')  
            self.logger.info(f'  时间依赖AUC: {best_val_metrics.get("mean_auc", 0):.4f}')  
                
            # 输出各时间点AUC  
            if 'eval_times' in best_val_metrics and 'time_auc' in best_val_metrics:  
                eval_times = best_val_metrics['eval_times']  
                time_aucs = best_val_metrics['time_auc']  
                for t, auc in zip(eval_times, time_aucs):  
                    self.logger.info(f'  {t:.1f}月 AUC: {auc:.4f}')  
                        
            self.logger.info(f'总训练轮数: {len(self.train_losses)}')  
            self.logger.info('=' * 50)  
            self.save_final_plots()  
           
        return best_val_metrics  

    def save_final_plots(self):  
        plt.figure(figsize=(20, 5))  
        epochs = range(1, len(self.train_losses) + 1)  
            
        plt.subplot(131)  
        plt.plot(epochs, self.train_losses, 'b-', label='Train')  
        plt.plot(epochs, self.val_losses, 'r-', label='Validation')  
        plt.title('Loss')  
        plt.xlabel('Epoch')  
        plt.ylabel('Loss')  
        plt.legend()  
        plt.grid(True)  
            
        plt.subplot(132)  
        plt.plot(epochs, self.train_cindexs, 'b-', label='Train')  
        plt.plot(epochs, self.val_cindexs, 'r-', label='Validation')  
        plt.title('C-index')  
        plt.xlabel('Epoch')  
        plt.ylabel('C-index')  
        plt.legend()  
        plt.grid(True)  
            
        plt.subplot(133)  
        plt.plot(epochs, self.train_td_aucs, 'b-', label='Train')  
        plt.plot(epochs, self.val_td_aucs, 'r-', label='Validation')  
        plt.title('Time-Dependent AUC')  # 使用时间依赖AUC标题  
        plt.xlabel('Epoch')  
        plt.ylabel('AUC')  
        plt.legend()  
        plt.grid(True)  
            
        plt.tight_layout()  
        plt.show(block=False)  
        plt.pause(1)  # 稍长一点的暂停，确保最终图表显示  
            
        # 删除中间过程图片，仅保留最终图片  
        current_plot_path = os.path.join(self.plots_dir, 'current_training_plot.png')  
        if os.path.exists(current_plot_path):  
            try:  
                os.remove(current_plot_path)  
            except Exception as e:  
                self.logger.warning(f"无法删除中间图片: {str(e)}")  
            
        final_plot_path = os.path.join(self.plots_dir, 'final_training_plots.png')  
        plt.savefig(final_plot_path)  
        plt.close()  
        self.logger.info(f'最终训练曲线已保存至: {final_plot_path}')


# 为了兼容新的训练API，添加train_model函数
def train_model(config):
    """训练模型的主函数，使用Trainer类"""
    from config import Config
    from dataset import get_dataloader
    from model import SimplifiedFusionModel
    from loss import SimplifiedSurvivalLoss
    
    # 创建数据加载器
    train_loader = get_dataloader(config, config.TRAIN_TOTAL_PATH, is_train=True)
    val_loader = get_dataloader(config, config.VAL_TOTAL_PATH, is_train=False)
    
    # 创建模型
    model = SimplifiedFusionModel(config).to(config.DEVICE)
    print(model)
    
    # 创建损失函数
    criterion = SimplifiedSurvivalLoss(config, model)
    
    # 创建训练器
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        config=config
    )
    
    # 开始训练
    best_metrics = trainer.train()
    
    return best_metrics