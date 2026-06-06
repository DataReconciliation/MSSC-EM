import os
import torch
import torch.nn as nn
import numpy as np
from transformers import BertModel, AlbertModel, DistilBertModel, RobertaModel, XLNetModel


model_ckpts = {
    'bert': 'bert-base-uncased',
    'albert': 'albert-base-v2',
    'roberta': 'roberta-base',
    'xlnet': 'xlnet-base-cased',
    'distilbert': 'distilbert-base-uncased'
}


class LMNet(nn.Module):
    def __init__(self,
                 finetuning=True,
                 lm='bert',
                 data_path=None,
                 use_literal_gnn=True,
                 use_digital_gnn=True,
                 use_structure_gnn=True,
                 use_name_gnn=True,
                 bert_path=None):
        super().__init__()

        self.path = data_path

        self.use_literal_gnn = use_literal_gnn
        self.use_digital_gnn = use_digital_gnn
        self.use_structure_gnn = use_structure_gnn
        self.use_name_gnn = use_name_gnn

        self.Literal_embeddingA = None
        self.Literal_embeddingB = None
        self.Digital_embeddingA = None
        self.Digital_embeddingB = None
        self.Structure_embeddingA = None
        self.Structure_embeddingB = None
        self.Name_embeddingA = None
        self.Name_embeddingB = None

        self.load_gnn_embedding()

        # load the model or model checkpoint
        if bert_path is None:
            if lm == 'bert':
                self.bert = BertModel.from_pretrained(model_ckpts[lm])
            elif lm == 'distilbert':
                self.bert = DistilBertModel.from_pretrained(model_ckpts[lm])
            elif lm == 'albert':
                self.bert = AlbertModel.from_pretrained(model_ckpts[lm])
            elif lm == 'xlnet':
                self.bert = XLNetModel.from_pretrained(model_ckpts[lm])
            elif lm == 'roberta':
                self.bert = RobertaModel.from_pretrained(model_ckpts[lm])

        else:
            output_model_file = bert_path
            model_state_dict = torch.load(output_model_file,
                                          map_location=lambda storage, loc: storage)
            if lm == 'bert':
                self.bert = BertModel.from_pretrained(model_ckpts[lm],
                                                      state_dict=model_state_dict)
            elif lm == 'distilbert':
                self.bert = DistilBertModel.from_pretrained(model_ckpts[lm],
                                                            state_dict=model_state_dict)
            elif lm == 'albert':
                self.bert = AlbertModel.from_pretrained(model_ckpts[lm],
                                                        state_dict=model_state_dict)
            elif lm == 'xlnet':
                self.bert = XLNetModel.from_pretrained(model_ckpts[lm],
                                                       state_dict=model_state_dict)
            elif lm == 'roberta':
                self.bert = RobertaModel.from_pretrained(model_ckpts[lm],
                                                         state_dict=model_state_dict)

        self.finetuning = finetuning
        self.module_dict = nn.ModuleDict({})
        
        # 标记嵌入是否已加载到GPU
        self._gnn_embeddings_on_gpu = False

        hidden_size = 768
        hidden_dropout_prob = 0.1

        vocab_size = 2

        self.module_dict['classification_dropout'] = nn.Dropout(hidden_dropout_prob)

        if self.use_literal_gnn or self.use_digital_gnn or self.use_structure_gnn or self.use_name_gnn:
            self.module_dict['classification_fc1'] = nn.Linear(hidden_size + 128 * 2, vocab_size)
        else:
            self.module_dict['classification_fc1'] = nn.Linear(hidden_size, vocab_size)
    
    def _move_gnn_embeddings_to_device(self, device):
        """将GNN嵌入移动到指定设备"""
        if self._gnn_embeddings_on_gpu:
            return
            
        if self.use_literal_gnn:
            self.Literal_embeddingA = self.Literal_embeddingA.to(device)
            self.Literal_embeddingB = self.Literal_embeddingB.to(device)
        if self.use_digital_gnn:
            self.Digital_embeddingA = self.Digital_embeddingA.to(device)
            self.Digital_embeddingB = self.Digital_embeddingB.to(device)
        if self.use_structure_gnn:
            self.Structure_embeddingA = self.Structure_embeddingA.to(device)
            self.Structure_embeddingB = self.Structure_embeddingB.to(device)
        if self.use_name_gnn:
            self.Name_embeddingA = self.Name_embeddingA.to(device)
            self.Name_embeddingB = self.Name_embeddingB.to(device)
        
        self._gnn_embeddings_on_gpu = True

    def load_gnn_embedding(self):
        # 加载GNN嵌入到CPU，使用half精度以节省内存
        # 稍后会在模型移动到GPU时一起移动
        if self.use_literal_gnn:
            pathA = os.path.join(self.path, 'Literal_embeddingA.npy')
            pathB = os.path.join(self.path, 'Literal_embeddingB.npy')
            self.Literal_embeddingA = torch.tensor(np.load(pathA), requires_grad=False, dtype=torch.float16)
            self.Literal_embeddingB = torch.tensor(np.load(pathB), requires_grad=False, dtype=torch.float16)

        if self.use_digital_gnn:
            pathA = os.path.join(self.path, 'Digital_embeddingA.npy')
            pathB = os.path.join(self.path, 'Digital_embeddingB.npy')
            self.Digital_embeddingA = torch.tensor(np.load(pathA), requires_grad=False, dtype=torch.float16)
            self.Digital_embeddingB = torch.tensor(np.load(pathB), requires_grad=False, dtype=torch.float16)

        if self.use_structure_gnn:
            pathA = os.path.join(self.path, 'Structure_embeddingA.npy')
            pathB = os.path.join(self.path, 'Structure_embeddingB.npy')
            self.Structure_embeddingA = torch.tensor(np.load(pathA), requires_grad=False, dtype=torch.float16)
            self.Structure_embeddingB = torch.tensor(np.load(pathB), requires_grad=False, dtype=torch.float16)

        if self.use_name_gnn:
            pathA = os.path.join(self.path, 'Name_embeddingA.npy')
            pathB = os.path.join(self.path, 'Name_embeddingB.npy')
            self.Name_embeddingA = torch.tensor(np.load(pathA), requires_grad=False, dtype=torch.float16)
            self.Name_embeddingB = torch.tensor(np.load(pathB), requires_grad=False, dtype=torch.float16)

    def encode(self, x, batch_size=256):
        """优化的编码方法，使用设备参数和批量处理"""
        dropout = self.module_dict['classification_dropout']
        self.bert.eval()
        # 优化：根据输入张量的设备确定输出设备
        device = x.device if isinstance(x, torch.Tensor) else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        embedding = torch.zeros(x.size(0), 768, device=device)
        left = 0
        with torch.no_grad():
            while left < x.size(0):
                right = min(left + batch_size, x.size(0))
                batch_x = x[left: right] if isinstance(x, torch.Tensor) else torch.tensor(x[left: right], device=device)
                output = self.bert(batch_x)
                pooler_output, _ = torch.max(output[0], dim=1)
                embedding[left: right] = dropout(pooler_output).cpu() if device.type == 'cpu' else dropout(pooler_output)
                left += batch_size
        return embedding

    def forward(self, x, sample, sentencesA=None, sentencesB=None):
        """Forward function of the models for classification."""

        dropout = self.module_dict['classification_dropout']
        fc1 = self.module_dict['classification_fc1']

        # Sentence features
        if self.training and self.finetuning:
            self.bert.train()
            output = self.bert(x)
            cls = output[0][:, 0, :]
            pairs = dropout(cls)
            # 优化：同时处理A和B，减少等待时间
            outputA = self.bert(sentencesA)
            pairA = dropout(outputA[0][:, 0, :])
            outputB = self.bert(sentencesB)
            pairB = dropout(outputB[0][:, 0, :])

            pooled_output = pairs
        else:
            self.bert.eval()
            with torch.no_grad():
                output = self.bert(x)
                cls = output[0][:, 0, :]
                pairs = dropout(cls)

                pooled_output = pairs

        # Graph features - 优化：使用更高效的索引方式，减少GPU传输
        device = x.device
        batch_size = sample.size(0)
        
        # 确保GNN嵌入在正确的设备上
        self._move_gnn_embeddings_to_device(device)
        
        # 使用half精度，且直接从GPU的嵌入中索引
        embeddingA = torch.zeros(batch_size, 128, dtype=torch.float16, device=device, requires_grad=False)
        embeddingB = torch.zeros(batch_size, 128, dtype=torch.float16, device=device, requires_grad=False)
        
        # 优化：将sample移到GPU（如果还没有），并使用更高效的索引
        sample_gpu = sample.to(device)
        
        if self.use_literal_gnn:
            embeddingA += self.Literal_embeddingA[sample_gpu[:, 0]]
            embeddingB += self.Literal_embeddingB[sample_gpu[:, 1]]
        if self.use_digital_gnn:
            embeddingA += self.Digital_embeddingA[sample_gpu[:, 0]]
            embeddingB += self.Digital_embeddingB[sample_gpu[:, 1]]
        if self.use_structure_gnn:
            embeddingA += self.Structure_embeddingA[sample_gpu[:, 0]]
            embeddingB += self.Structure_embeddingB[sample_gpu[:, 1]]
        if self.use_name_gnn:
            embeddingA += self.Name_embeddingA[sample_gpu[:, 0]]
            embeddingB += self.Name_embeddingB[sample_gpu[:, 1]]

        if self.use_literal_gnn or self.use_digital_gnn or self.use_structure_gnn or self.use_name_gnn:
            abs_embedding = torch.abs(embeddingA - embeddingB)
            dot_embedding = embeddingA * embeddingB
            # 确保pooled_output和嵌入在同一个设备上，并使用float32进行计算
            pooled_output = torch.cat((pooled_output, abs_embedding.float(), dot_embedding.float()), dim=1)

        logits = fc1(pooled_output)

        y_hat = logits.argmax(-1)

        if self.training and self.finetuning:
            return logits, y_hat, pairA, pairB
        else:
            return logits, y_hat
