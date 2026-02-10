
import torch  
import torch.nn as nn  
import torch.nn.functional as F  
import numpy as np  

class DeepSurvLoss(nn.Module):  
    """整合了Focal Loss思想的生存分析损失函数"""  
    def __init__(self, alpha=[0.2, 0.8], gamma=2):  
        super().__init__()  
        self.alpha = alpha  # [非复发权重, 复发权重]  
        self.gamma = gamma  # 聚焦参数  
        print(f"DeepSurvLoss初始化: alpha={alpha}, gamma={gamma}")  
    
    def forward(self, P_risk, T, E):  
        # 输入检查  
        if torch.isnan(P_risk).any():  
            print("警告: 检测到NaN输入")  
            P_risk = torch.nan_to_num(P_risk, nan=0.0)  
        
        # 生成对比矩阵: Ti < Tj  
        M_risk = T.unsqueeze(dim=0) >= T.unsqueeze(dim=1)  # Tj >= Ti    # (B, B)  
        M_risk.fill_diagonal_(1)  
        
        # 调用内部方法计算损失  
        try:  
            loss_risk = self._compute_loss(P_risk, T, E, M_risk, mode='risk')  
            return loss_risk  
        except Exception as e:  
            print(f"计算Cox损失出错: {str(e)}")  
            # 返回替代损失  
            return torch.tensor(1.0, device=P_risk.device)   
        
    def _compute_loss(self, P, T, E, M, mode="risk"):  
        # 数值稳定性处理  
        P = torch.clamp(P, -10.0, 10.0)  # 避免极端风险值  
        P_exp = torch.exp(P)  # (B,)  
    
        # 创建风险矩阵  
        P_exp_B = torch.stack([P_exp for _ in range(P.shape[0])], dim=0)  # (B, B)  
    
        # 有效事件标记计算  
        if mode == 'risk':  
            E_valid = E.float() * (M.sum(dim=1) > 0).float()  
        elif mode == 'surv':  
            E_valid = (M.sum(dim=1) > 0).float()  
        else:  
            raise NotImplementedError  
    
        if E_valid.sum() == 0:  
            print("警告: 没有有效样本，返回零损失")  
            return torch.tensor(0.0, device=P.device)  
    
        # 基础生存风险计算  
        P_exp_sum = (P_exp_B * M.float()).sum(dim=1) + 1e-5  
    
        # 计算P_tmp  
        P_tmp = P_exp / P_exp_sum  
    
        if (P_tmp > 1.0).any():  
            gt1_count = (P_tmp > 1.0).sum().item()  
            print(f"严重错误: P_tmp中有{gt1_count}个值大于1")  
    
        # 确保数值稳定  
        P_tmp = torch.clamp(P_tmp, 1e-8, 1.0)  
        log_P_tmp = torch.log(P_tmp)  
    
        # Focal Loss思想1: 类别权重  
        event_weights = torch.ones_like(E)  
        event_weights[E > 0] = self.alpha[1]  # 复发样本权重  
        event_weights[E == 0] = self.alpha[0]  # 非复发样本权重  
    
        # Focal Loss思想2: 聚焦难分样本  
        pt = P_tmp.detach().clone()  # 分离计算图以避免二次梯度  
        focal_weights = torch.pow(1 - pt, self.gamma)  # 准确率低的样本权重高  
    
        # 组合权重: 类别权重 × 聚焦权重  
        combined_weights = event_weights * focal_weights * E_valid  
        weight_sum = torch.sum(combined_weights)  
    
        if weight_sum < 1e-10:  
            print("警告: 权重和接近零，使用替代值")  
            return torch.tensor(0.0, device=P.device)  
    
        # 计算加权损失  
        weighted_terms = log_P_tmp * combined_weights  
        loss = -torch.sum(weighted_terms) / weight_sum  
    
        # 最后的NaN/Inf检查  
        if torch.isnan(loss) or torch.isinf(loss):  
            print("错误: 损失为NaN或Inf，使用替代值")  
            return torch.tensor(1.0, device=P.device)  
    
        # 负损失检查  
        if loss < 0:  
            print("严重错误: 损失为负值，这不应该发生！")  
            # 返回修正的损失  
            print("返回替代正损失值")  
            return torch.tensor(1.0, device=P.device)  
            
        return loss    

class SimplifiedSurvivalLoss(nn.Module):
    """简化的生存分析损失，不包含注意力损失"""
    def __init__(self, config, model=None):
        super().__init__()
        # 权重系数
        self.cox_weight = getattr(config, 'COX_LOSS_WEIGHT', 1.0)
        self.time_weight = getattr(config, 'TIME_LOSS_WEIGHT', 0.2)
        self.milestone_weight = getattr(config, 'MILESTONE_LOSS_WEIGHT', 0.5)
        
        # 使用现有组件
        alpha = getattr(config, 'FOCAL_ALPHA', [0.2, 0.8])
        gamma = getattr(config, 'FOCAL_GAMMA', 2.0)
        self.surv_criterion = DeepSurvLoss(alpha=alpha, gamma=gamma)
        
        # 模型引用(用于正则化)
        self.model = model
        self.l2_lambda = 1e-4
        
        print(f"初始化简化生存分析损失: Cox权重={self.cox_weight}, 时间权重={self.time_weight}, 里程碑权重={self.milestone_weight}")
        
    def forward(self, model_output, batch_data):
        """多任务损失计算 - 不包含注意力损失"""
        # 创建安全默认返回值
        device = batch_data['event'].device
        default_loss = torch.tensor(1.0, device=device)
        default_dict = {'total_loss': 1.0}
        
        try:
            losses = {}
            
            # 1. Cox风险排序损失
            risk = model_output['risk'].squeeze()
            T = batch_data['survival_time']
            E = batch_data['event']
            
            try:
                cox_loss = self.surv_criterion(risk, T, E)
                losses['cox_loss'] = cox_loss
            except Exception as e:
                print(f"Cox损失计算异常: {str(e)}")
                losses['cox_loss'] = torch.tensor(1.0, device=device)
            
            # 2. 生存时间预测损失
            pred_time = model_output['survival_time'].squeeze()
            event_mask = E > 0
            
            if event_mask.sum() > 0:
                try:
                    time_loss = F.smooth_l1_loss(pred_time[event_mask], T[event_mask])
                    losses['time_loss'] = time_loss
                except Exception as e:
                    print(f"时间损失计算异常: {str(e)}")
                    losses['time_loss'] = torch.tensor(0.0, device=device)
            else:
                losses['time_loss'] = torch.tensor(0.0, device=device)
            
            # 3. 里程碑时间点损失
            milestone_times = model_output['milestone_times']
            milestone_probs = model_output['milestone_probs']
            
            milestone_loss = torch.tensor(0.0, device=device)
            valid_milestones = 0
            
            for i, t in enumerate(milestone_times):
                # 创建标签
                labels = torch.zeros_like(E, dtype=torch.float32)
                early_events = (T <= t) & (E > 0)
                labels[early_events] = 1.0
                
                # 样本有效性
                observed_at_t = (T >= t)
                valid_samples = early_events | observed_at_t
                valid_count = valid_samples.sum().item()
                pos_count = early_events.sum().item()
                
                if valid_count > 0 and pos_count > 0 and pos_count < valid_count:
                    try:
                        # 使用二元交叉熵损失
                        mile_prob = milestone_probs[:, i]
                        mile_label = labels
                        
                        bce_loss = F.binary_cross_entropy(
                            mile_prob[valid_samples],
                            labels[valid_samples],
                            reduction='mean'
                        )
                        
                        milestone_loss += bce_loss
                        valid_milestones += 1
                    except Exception as e:
                        print(f"里程碑损失计算异常: {str(e)}")
            
            if valid_milestones > 0:
                milestone_loss = milestone_loss / valid_milestones
                losses['milestone_loss'] = milestone_loss
            else:
                losses['milestone_loss'] = torch.tensor(0.0, device=device)
            
            # 4. L2正则化
            l2_loss = 0
            if self.model is not None:
                for param in self.model.parameters():
                    if param.requires_grad:
                        l2_loss += torch.norm(param, 2)
            losses['l2_loss'] = l2_loss * self.l2_lambda
            
            # 合并所有损失
            cox_term = self.cox_weight * losses.get('cox_loss', torch.tensor(0.0, device=device))
            time_term = self.time_weight * losses.get('time_loss', torch.tensor(0.0, device=device))
            milestone_term = self.milestone_weight * losses.get('milestone_loss', torch.tensor(0.0, device=device))
            l2_term = losses.get('l2_loss', torch.tensor(0.0, device=device))
            
            # 合并所有损失
            total_loss = cox_term + time_term + milestone_term + l2_term
            
            # 返回损失和损失组件
            loss_dict = {k: v.item() if isinstance(v, torch.Tensor) else v for k, v in losses.items()}
            loss_dict['total_loss'] = total_loss.item()
            
            return total_loss, loss_dict
        
        except Exception as e:
            # 捕获所有未处理的异常
            print(f"多任务损失计算中出现未捕获的异常: {str(e)}")
            import traceback
            traceback.print_exc()
            # 返回安全值
            return default_loss, default_dict