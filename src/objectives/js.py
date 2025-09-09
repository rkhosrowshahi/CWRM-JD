import torch
import torch.nn as nn
import torch.nn.functional as F
import copy

class JSDivergenceLoss(nn.Module):
    def __init__(self, old_model=None, num_classes=None, temperature: float = 1.0, alpha: float = 1.0, eps: float = 1e-8, device="cuda"):
        """
        Jensen-Shannon Divergence loss for continual learning distillation.
        
        Args:
            old_model: frozen reference model (teacher)
            num_classes: number of classes
            temperature: softmax temperature
            alpha: weight for distillation loss
            eps: numerical stability constant
            device: device to keep old model on
        """
        super().__init__()
        self.old_model = old_model.to(device).eval() if old_model else None
        if self.old_model:
            for param in self.old_model.parameters():
                param.requires_grad = False
        self.num_classes = num_classes
        self.T = temperature
        self.alpha = alpha
        self.eps = eps
        self.device = device
        self.old_classes = None


    def set_old_model(self, old_model, old_classes):
        self.old_model = copy.deepcopy(old_model).to(self.device).eval()
        for param in self.old_model.parameters():
            param.requires_grad = False  # freeze teacher
        self.old_classes = torch.tensor(old_classes, device=self.device)
    def forward(self, inputs, new_logits, targets, batch_size):
        """
        Compute JS divergence between old model and new model logits.
        
        Args:
            new_logits: logits from current (student) model, shape (B, C)
            inputs: input batch (to feed into old model)
            batch_size: batch size
        
        Returns:
            JS divergence loss
        """
        if self.old_model is None:
            return None

        if inputs.size(0) != batch_size:
            inputs = inputs[:batch_size]

        mask_samples = torch.isin(targets, self.old_classes)

        inputs = inputs[mask_samples]
        new_logits = new_logits[mask_samples]

        with torch.no_grad():
            # if isinstance(inputs, list):
            #     inputs = torch.cat([inputs[0], inputs[1], inputs[2]], dim=0)
            #     inputs, targets = inputs.to(self.device), targets.to(self.device)
                
            #     _, __, old_logits, ___ = self.old_model(inputs)
            #     old_logits, _, __ = torch.split(old_logits, [batch_size, batch_size, batch_size], dim=0)
                
            # else:
            old_logits = self.old_model(inputs, return_logits=True)

        # Temperature scaling
        p = F.softmax(old_logits / self.T, dim=1)
        q = F.softmax(new_logits / self.T, dim=1)
        m = 0.5 * (p + q)

        # KL divergences
        kl_pm = torch.sum(p * torch.log((p + self.eps) / (m + self.eps)), dim=1)
        kl_qm = torch.sum(q * torch.log((q + self.eps) / (m + self.eps)), dim=1)
        js_div = 0.5 * (kl_pm + kl_qm)
        js_loss = torch.mean(js_div)
        js_loss = (self.T**2) * js_loss

        return js_loss
