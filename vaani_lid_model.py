import librosa, json
import torch
import torch.nn as nn
from transformers import WhisperFeatureExtractor, WhisperPreTrainedModel, WhisperModel, WhisperConfig
from transformers import PreTrainedModel, PretrainedConfig
from torch.nn import CrossEntropyLoss
import torch.nn.functional as F
from pytorch_metric_learning.losses import SupConLoss
from typing import Optional, Tuple, Any, Dict, List, Union
try:
    from transformers.modeling_outputs import ModelOutput
except ImportError:  # older transformers layouts
    from transformers.file_utils import ModelOutput
from dataclasses import dataclass




class ArcFaceLoss(nn.Module):
    def __init__(self, num_classes, embedding_dim, margin=0.05, scale=2.0):
        super(ArcFaceLoss, self).__init__()
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        self.margin = margin   # additive angular margin
        self.scale = scale     # feature scale

        # learnable class weights
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings, labels):
        """
        embeddings: [B, D] float tensor
        labels: [B] long tensor (class indices)
        """

        # L2 normalize embeddings and weights
        embeddings = F.normalize(embeddings, p=2, dim=1)      # [B, D]
        W = F.normalize(self.weight, p=2, dim=1)              # [C, D]

        # Cosine similarity between features and class weights
        cos_theta = torch.matmul(embeddings, W.t())           # [B, C]

        # Clamp to prevent numeric errors
        cos_theta = cos_theta.clamp(-1.0, 1.0)

        # theta = arccos(cosθ)
        theta = torch.acos(cos_theta)

        # Add margin to the correct class
        target_logit = torch.cos(theta + self.margin)         # [B, C]

        # Create one-hot encoding
        one_hot = torch.zeros_like(cos_theta)
        one_hot.scatter_(1, labels.view(-1, 1), 1.0)

        # Apply ArcFace modification only on target classes
        output = cos_theta * (1 - one_hot) + target_logit * one_hot

        # Scale logits
        output = self.scale * output

        # Standard CE loss
        loss = F.cross_entropy(output, labels)
        return loss, output


class HierarchicalSoftmax(nn.Module):
    def __init__(self, embedding_dim, hierarchy, language_to_id):
        super().__init__()
        self.num_classes = len(language_to_id)
        self.hierarchy = hierarchy
        self.classifiers = nn.ModuleDict()
        self.class_paths = self.build_class_paths(language_to_id, hierarchy)        
        for node, children in hierarchy.items():
            # Each node predicts its children
            self.classifiers[node] = nn.Linear(embedding_dim, len(children))
    
    def build_class_paths(self, language_to_id, hierarchy, root="root"):
        paths = {}

        def dfs(node, path):
            if node not in hierarchy:  # leaf
                class_id = language_to_id[node]
                paths[class_id] = path.copy()
                return
            for idx, child in enumerate(hierarchy[node]):
                dfs(child, path + [(node, idx)])

        dfs(root, [])
        return paths
    
    def hierarchical_logits(self, embeddings):
        """
        Compute [B, num_classes] log-probabilities.
        For each class, sum log-probs along its path in the tree.
        """
        B = embeddings.size(0)
        logits = torch.zeros(B, self.num_classes, device=embeddings.device)

        # cache node logits for efficiency
        node_cache = {}
        for node, clf in self.classifiers.items():
            node_cache[node] = torch.log_softmax(clf(embeddings), dim=-1)  # [B, num_children]

        # compute per-class log-probs
        for class_id, path in self.class_paths.items():
            # path = [(node, child_idx), (node, child_idx), ...]
            log_prob = torch.zeros(B, device=embeddings.device)
            for node, child_idx in path:
                log_prob = log_prob + node_cache[node][:, child_idx]
            logits[:, class_id] = log_prob

        return logits

    def forward(self, embeddings, targets=None):
        """
        embeddings: [B, D]
        targets: list of target labels (strings)
        """
        batch_size = embeddings.size(0)
        log_probs = torch.zeros(batch_size, device=embeddings.device)

        if targets is None:
            raise ValueError("Need targets for training")

        for i, target in enumerate(targets):
            node = "root"
            while node in self.hierarchy:
                children = self.hierarchy[node]
                logits = self.classifiers[node](embeddings[i:i+1])  # [1, num_children]
                probs = F.log_softmax(logits, dim=-1)

                # choose which child the target belongs to
                if target in children:
                    idx = children.index(target)
                else:
                    # recursively search
                    idx = next(j for j, child in enumerate(children) if target in self._get_all_leaves(child))

                log_probs[i] += probs[0, idx]
                node = children[idx]  # go deeper

        loss = -log_probs.mean()

        # logits = self.hierarchical_logits(embeddings)
        return loss

    def _get_all_leaves(self, node):
        """Recursive helper to collect leaf classes under a node"""
        if node not in self.hierarchy:
            return [node]
        leaves = []
        for child in self.hierarchy[node]:
            leaves.extend(self._get_all_leaves(child))
        return leaves


@dataclass
class SequenceClassifierOutput(ModelOutput):
    logits: torch.FloatTensor = None


@dataclass
class EncoderOutput(ModelOutput):
    encoder_hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    merged_hidden_states: Optional[Tuple[torch.FloatTensor]] = None


class WhisperEncoder(WhisperPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.pooling_mode = "mean" #config.pooling_mode
        self.config = config

        self.model = WhisperModel(config)
        pass

    def freeze_encoder(self):
        self.model.encoder._freeze_parameters()

    def merged_strategy(self, hidden_states, mode="mean"):
        if mode == "mean":
            outputs = torch.mean(hidden_states, dim=1)
        elif mode == "sum":
            outputs = torch.sum(hidden_states, dim=1)
        elif mode == "max":
            outputs = torch.max(hidden_states, dim=1)[0]
        else:
            raise Exception(
                "The pooling method hasn't been defined! Your pooling mode must be one of these ['mean', 'sum', 'max']")

        return outputs

    def forward(
            self,
            input_features,
            decoder_input_ids,
            attention_mask=None,
            output_attentions=None,
            output_hidden_states=None,
            return_dict=None,
            labels=None,
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        outputs = self.model(
            input_features,
            decoder_input_ids=decoder_input_ids,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        encoder_hidden_states = outputs.encoder_last_hidden_state
        merged_hidden_states = self.merged_strategy(encoder_hidden_states, mode=self.pooling_mode)

        return EncoderOutput(encoder_hidden_states=encoder_hidden_states,
                                    merged_hidden_states=merged_hidden_states)
    


class SelfAttentionPooling(nn.Module):
    def __init__(self, input_dim):
        super(SelfAttentionPooling, self).__init__()
        self.attention = nn.Linear(input_dim, 1)

    def forward(self, x, mask=None):
        """
        x: Tensor of shape [B, T, D] — encoder output
        mask: Optional binary mask of shape [B, T] — 1 for valid timesteps, 0 for padding
        """
        # Compute attention weights
        attn_weights = self.attention(x).squeeze(-1)  # [B, T]

        if mask is not None:
            attn_weights[mask == 0] = float('-inf')  # mask out padded positions

        attn_weights = F.softmax(attn_weights, dim=-1)  # [B, T]

        # Weighted sum of features
        pooled = torch.sum(x * attn_weights.unsqueeze(-1), dim=1)  # [B, D]

        return pooled


class ANNConfig(PretrainedConfig):
    model_type = "whisper-lid"

    def __init__(
        self,
        whisper_model="openai/whisper-large-v3-turbo",
        input_size=1280,
        hidden_size=512,
        num_labels=42,
        loss_type="ceLoss",
        id_to_language=None,
        lang_hierarchy=None,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.whisper_model = whisper_model
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_labels = num_labels


class LangClassificationHead(PreTrainedModel):
    config_class = ANNConfig

    def __init__(self, config: ANNConfig):
        super().__init__(config)
        # print(config)
        self.encoder = WhisperEncoder(WhisperConfig.from_pretrained(config.whisper_model))

        self.pool = SelfAttentionPooling(config.input_size)

        self.dense = nn.Linear(config.input_size, config.hidden_size)
        self.dropout = nn.Dropout(0.2)
        self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

        self.ce_loss = CrossEntropyLoss()

        self.post_init()

    def forward(self, input_features, labels=None):
        enc_out = self.encoder(
            input_features=input_features,
            decoder_input_ids=torch.ones(
                (input_features.size(0), 2),
                device=input_features.device,
                dtype=torch.long
            ) * self.encoder.config.decoder_start_token_id
        )

        pooled = self.pool(enc_out.encoder_hidden_states)
        x = torch.relu(self.dense(pooled))
        x = self.dropout(x)

        logits = self.out_proj(x)

        loss = None
        if labels is not None:
            loss = self.ce_loss(logits, labels)

        # return {"loss": loss, "logits": logits} if loss is not None else {"logits": logits}
        return SequenceClassifierOutput(logits=logits)


__all__ = [
    "LangClassificationHead",
    "ANNConfig"
]