import torch  
import torch.nn as nn  
import torch.nn.functional as F  
import math  
from torchvision import models  
from torchvision.models.resnet import BasicBlock  
import numpy as np  
from config import Config

class MultiTaskSurvivalLayer(nn.Module):  
    """多任务生存分析层，同时预测风险、生存时间和关键时间点事件概率"""  
    def __init__(self, input_dim, milestone_times=[12.0, 24.0, 36.0], max_risk=3.0):  
        super().__init__()  
        self.milestone_times = milestone_times  # 关键时间点(月)  
        self.max_risk = max_risk  # 最大风险上限，默认为3.0  
        
        # 风险预测分支 - 不包含激活函数  
        self.risk_branch = nn.Sequential(  
            nn.Linear(input_dim, 64),  # 增加中间层宽度  
            nn.ReLU(),  
            nn.Dropout(0.07),
            nn.Linear(64, 1)  # 输出标量，不加激活函数  
        )  
        
        # 生存时间预测分支  
        self.time_branch = nn.Sequential(  
            nn.Linear(input_dim, 64),  
            nn.ReLU(),
            nn.Dropout(0.07),
            nn.Linear(64, 1),  
            nn.Softplus()  # 确保预测时间为正  
        )  
        
        # 关键时间点生存概率预测分支  
        self.milestone_branch = nn.Sequential(  
            nn.Linear(input_dim, 64),  
            nn.ReLU(),  
            nn.Dropout(0.07),
            nn.Linear(64, len(milestone_times))  # 预测1年、2年、3年事件概率  
        )  
        
        # 初始化参数  
        self._init_weights()  
        
    def _init_weights(self):  
        """初始化权重，使输出风险在合理范围内开始训练"""  
        # 对最后一层的偏置进行特殊初始化，使sigmoid输出接近0.5  
        for m in self.modules():  
            if isinstance(m, nn.Linear):  
                nn.init.xavier_normal_(m.weight, gain=0.02)  
                if m.bias is not None:  
                    nn.init.constant_(m.bias, 0)  
                    
        # 特别处理风险分支的最后一层  
        # 找到风险分支的最后一个线性层  
        for i, m in enumerate(self.risk_branch):  
            if isinstance(m, nn.Linear) and i == len(self.risk_branch) - 1:  
                # 将最后一层的偏置初始化为稍微负一点的值，使初始风险较小  
                nn.init.constant_(m.bias, -1.0)  
        
    def forward(self, x):  
        # 风险预测 - 使用scaled sigmoid激活  
        raw_risk = self.risk_branch(x)  
        
        # 使用sigmoid将输出限制在[0,1]范围，然后缩放到[0,max_risk]  
        # 这防止了极端大的风险值  
        risk = self.max_risk * torch.sigmoid(raw_risk)  
        
        # 数值稳定性处理：确保风险值有一个最小下限  
        risk = risk + 0.001  # 确保最小风险不为零  
        
        # 对数风险计算（用于某些Cox损失实现）  
        log_risk = torch.log(risk)  
        
        # 生存时间预测(月)  
        survival_time = self.time_branch(x)  
        # 限制预测时间在合理范围内（1-120个月）  
        survival_time = torch.clamp(survival_time, min=1.0, max=120.0)  
        
        # 关键时间点复发概率  
        milestone_logits = self.milestone_branch(x)  
        # 使用sigmoid得到各时间点的复发概率  
        milestone_probs = torch.sigmoid(milestone_logits)  
        
        # 根据复发概率计算生存概率  
        survival_probs = 1.0 - milestone_probs  
        
        # 确保单调性：S(t1) >= S(t2) >= S(t3)...  
        # 使用cummin操作实现单调递减约束  
        sorted_indices = torch.argsort(torch.tensor(self.milestone_times))  
        sorted_probs = survival_probs[:, sorted_indices]  
        monotonic_probs, _ = torch.cummin(sorted_probs, dim=1)  
        survival_probs[:, sorted_indices] = monotonic_probs  
        
        return {  
            'risk': risk,                           # Cox风险分数  
            'log_risk': log_risk,                   # 对数风险分数  
            'survival_time': survival_time,         # 预测生存时间(月)  
            'milestone_probs': milestone_probs,     # 各时间点复发概率  
            'milestone_times': self.milestone_times,# 关键时间点  
            'survival_probs': survival_probs        # 各时间点生存概率  
        }    

class ElementWiseAddRadiomicsProcessor(nn.Module):
    """简化的组学特征处理器 - 添加Dropout"""
    def __init__(self, config):
        super().__init__()
        self.per_phase_dim = config.RADIOMICS_DIM
        self.output_dim = config.FEATURE_DIM
        
        # 添加dropout率
        self.dropout_rate = 0
        
        # 映射网络 - 添加Dropout
        self.projection = nn.Sequential(
            nn.Linear(self.per_phase_dim, self.output_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate)  # 添加dropout
        )
    
    def forward(self, x):
        batch_size = x.shape[0]
        
        # 重塑为[B, 3, per_phase_dim]以便操作
        x = x.view(batch_size, 3, self.per_phase_dim)
        
        # 元素级相加合并三期特征
        combined = torch.sum(x, dim=1)  # [B, per_phase_dim]
        
        # 映射网络（含dropout）
        output = self.projection(combined)
        
        return output

class SimpleCrossAttention(nn.Module):
    """简化的交叉注意力机制 - 移除线性映射层以减轻过拟合"""
    def __init__(self, config):
        super().__init__()
        self.img_dim = config.FEATURE_DIM
        self.rad_dim = config.FEATURE_DIM
        self.fusion_dim = config.FEATURE_DIM  # 注意：这里使用FEATURE_DIM而不是FUSION_DIM
        
        # 添加dropout率
        self.dropout_rate = 0
        
        # 特征投影
        self.img_proj = nn.Linear(self.img_dim, self.fusion_dim)
        self.rad_proj = nn.Linear(self.rad_dim, self.fusion_dim)
        
        # 添加投影后的dropout
        self.proj_dropout = nn.Dropout(self.dropout_rate)
        
        # 注意力权重计算
        self.img_attn = nn.Linear(self.fusion_dim, 1)
        self.rad_attn = nn.Linear(self.fusion_dim, 1)
        
        # 注意：不再使用融合映射层
    
    def forward(self, img_feat, rad_feat):
        # 特征投影
        img_proj = self.img_proj(img_feat)
        rad_proj = self.rad_proj(rad_feat)
        
        # 应用投影后的dropout
        img_proj = self.proj_dropout(img_proj)
        rad_proj = self.proj_dropout(rad_proj)
        
        # 计算注意力权重
        img_weight = torch.sigmoid(self.img_attn(img_proj))
        rad_weight = torch.sigmoid(self.rad_attn(rad_proj))
        
        # 加权特征
        img_weighted = img_proj * rad_weight
        rad_weighted = rad_proj * img_weight
        
        # 简单拼接特征，不使用映射层
        fused = torch.cat([img_weighted, rad_weighted], dim=1)
        
        return fused

class ResNetFeatureExtractor(nn.Module):  
    """优化后的ResNet特征提取器 - 添加Dropout"""
    def __init__(self, config):  
        super().__init__()  
        
        backbone_name = config.MODEL_CONFIG['backbone']  
        pretrained = config.MODEL_CONFIG['pretrained']  
        input_channels = config.MODEL_CONFIG['input_channels']  
        self.feature_dim = config.FEATURE_DIM  
        
        # 添加dropout率
        self.dropout_rate = 0 # CNN特征提取器使用较小的dropout率
        
        # 加载基础模型
        if backbone_name == 'resnet18':  
            if pretrained:  
                base_model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)  
            else:  
                base_model = models.resnet18(weights=None)  
        elif backbone_name == 'resnet34':  
            if pretrained:  
                base_model = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)  
            else:  
                base_model = models.resnet34(weights=None)  
        elif backbone_name == 'resnet50':  
            if pretrained:  
                base_model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)   
            else:  
                base_model = models.resnet50(weights=None)  
        else:  
            raise ValueError(f"Unsupported backbone: {backbone_name}")   
        
        # 提取层
        self.conv1 = nn.Conv2d(input_channels, 64, kernel_size=7, stride=1, padding=3, bias=False)  
        if pretrained:  
            orig_weights = base_model.conv1.weight  
            if input_channels <= 3:  
                self.conv1.weight.data[:, :input_channels] = orig_weights[:, :input_channels]  
            else:  
                self.conv1.weight.data[:, :3] = orig_weights  
                for i in range(3, input_channels):  
                    self.conv1.weight.data[:, i] = orig_weights[:, i % 3]  
                
        self.bn1 = base_model.bn1  
        self.relu = base_model.relu  
        self.maxpool = base_model.maxpool  
        self.layer1 = base_model.layer1  
        self.layer2 = base_model.layer2  
        self.layer3 = base_model.layer3  
            
        # 确定输入通道数  
        if backbone_name in ['resnet18', 'resnet34']:  
            in_channels = 256  # Layer3输出通道  
        else:  
            in_channels = 1024  # Layer3输出通道  
            
        # 简化的Layer4 - 只使用一个Block
        self.layer4 = self._create_simplified_layer4(  
            in_channels=in_channels,  
            out_channels=self.feature_dim,
            backbone_name=backbone_name  
        )  
        
        # 注意力缩放系数 
        self.attention_scale = nn.Parameter(torch.tensor(1.0))
        
        # 添加特征dropout层
        self.feature_dropout = nn.Dropout(self.dropout_rate)
        
        # 显式冻结除layer4外的所有层
        self._freeze_all_except_layer4()
    
    def _freeze_all_except_layer4(self):
        """明确冻结除layer4外的所有层参数"""
        # 冻结conv1
        for param in self.conv1.parameters():
            param.requires_grad = False
            
        # 冻结bn1
        for param in self.bn1.parameters():
            param.requires_grad = False
            
        # 冻结layer1
        for param in self.layer1.parameters():
            param.requires_grad = False
            
        # 冻结layer2
        for param in self.layer2.parameters():
            param.requires_grad = False
            
        # 冻结layer3
        for param in self.layer3.parameters():
            param.requires_grad = False
            
        # 确保layer4是可训练的
        for param in self.layer4.parameters():
            param.requires_grad = True
            
        # 确保注意力缩放系数可训练
        self.attention_scale.requires_grad = True
        
        print(f"模型参数总数: {sum(p.numel() for p in self.parameters())}")
        print(f"可训练参数数: {sum(p.numel() for p in self.parameters() if p.requires_grad)}")
    
    def _create_simplified_layer4(self, in_channels, out_channels, backbone_name):  
        """创建简化的Layer4，只使用一个Block减少参数"""  
        if backbone_name in ['resnet18', 'resnet34']:  
            # 使用BasicBlock但只用一个  
            downsample = nn.Sequential(  
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=2, bias=False),  
                nn.BatchNorm2d(out_channels)  
            )  
            
            # 只创建一个块
            return BasicBlock(  
                inplanes=in_channels,  
                planes=out_channels,  
                stride=2,  
                downsample=downsample  
            )
        else:  
            # 对于ResNet50+，使用简化的Bottleneck  
            from torchvision.models.resnet import Bottleneck  
            
            downsample = nn.Sequential(  
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=2, bias=False),  
                nn.BatchNorm2d(out_channels)  
            )  
            
            # 只使用一个Bottleneck
            return Bottleneck(  
                inplanes=in_channels,  
                planes=out_channels // 4,  
                stride=2,  
                downsample=downsample,  
                groups=1,  
                base_width=64,  
                dilation=1,  
                norm_layer=nn.BatchNorm2d  
            )

    def forward(self, x, mask):  
        # 确保掩膜只有一个通道  
        if mask.size(1) > 1:  
            mask = mask.mean(dim=1, keepdim=True)  
        
        # 第一层卷积和批归一化  
        x = self.conv1(x)  
        x = self.bn1(x)  
        x = self.relu(x)  
        
        # 简化掩膜注意力应用 - 只在关键层后应用
        # 早期层不应用
        x = self.maxpool(x)  
        
        # Layer 1  
        x = self.layer1(x)  
        
        # Layer 2  
        x = self.layer2(x)  
        # 在中间层应用一次掩膜注意力
        curr_mask = F.interpolate(mask, size=x.shape[2:], mode='nearest')  
        x = x * (1.0 + curr_mask * self.attention_scale)  
        
        # Layer 3  
        x = self.layer3(x)  
        
        # 修改后的Layer4
        x = self.layer4(x)  
        # 只在最后一层再次应用掩膜注意力
        curr_mask = F.interpolate(mask, size=x.shape[2:], mode='nearest')  
        x = x * (1.0 + curr_mask * self.attention_scale)  
        
        # 全局平均池化  
        features = F.adaptive_avg_pool2d(x, (1, 1))  
        features = features.squeeze(-1).squeeze(-1)  # [B, feature_dim]  
        
        # 应用特征dropout
        features = self.feature_dropout(features)
        
        return features

class SimplifiedFusionModel(nn.Module):
    """简化的融合模型 - 移除额外映射层以减轻过拟合"""
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # 添加dropout率
        self.dropout_rate = 0
        
        # 图像特征提取器 - 处理三通道输入
        self.feature_extractor = ResNetFeatureExtractor(config)
        
        # 组学特征处理 - 元素相加后映射
        self.radiomics_processor = ElementWiseAddRadiomicsProcessor(config)
        
        # 交叉注意力融合 - 注意：不再使用融合映射层
        self.cross_attention = SimpleCrossAttention(config)
        
        # 添加融合后的dropout
        self.fusion_dropout = nn.Dropout(self.dropout_rate)
        
        # 生存分析层 - 注意：输入维度现在是融合维度的2倍
        self.survival_layer = MultiTaskSurvivalLayer(
            input_dim=config.FEATURE_DIM * 2,  # 由于移除了映射层，输入维度翻倍
            milestone_times=config.TIME_POINTS
        )
        
        # 初始化
        self._init_weights()
        self.ready = True
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, batch_data):
        # 1. 提取图像特征
        image_features = self.feature_extractor(
            batch_data['image'],  # [B, 3, H, W]
            batch_data['mask']    # [B, 3, H, W]
        )
        
        # 2. 处理组学特征 - 元素相加后映射
        radiomics_features = self.radiomics_processor(
            batch_data['radiomics']  # [B, 60]
        )
        
        # 训练时对特征应用额外的dropout
        if self.training:
            image_features = F.dropout(image_features, p=0.1, training=True)
            radiomics_features = F.dropout(radiomics_features, p=0.1, training=True)
        
        # 3. 交叉注意力融合 - 直接返回拼接结果，不经过额外映射
        fused_features = self.cross_attention(
            image_features,
            radiomics_features
        )
        
        # 应用融合后的dropout
        fused_features = self.fusion_dropout(fused_features)
        
        # 4. 生存分析预测
        survival_output = self.survival_layer(fused_features)
        
        return {
            'risk': survival_output['risk'],
            'log_risk': survival_output['log_risk'],
            'survival_time': survival_output['survival_time'],
            'milestone_probs': survival_output['milestone_probs'],
            'milestone_times': survival_output['milestone_times'],
            'survival_probs': survival_output['survival_probs'],
            'fused_features': fused_features
        }